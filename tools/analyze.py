#!/usr/bin/env python3
"""Understand a reference video: what is SAID (speech, with times), what is WRITTEN on screen, what is SHOWN (an AI description of a few frames, optional), and all of it in English.
Started by the workflow "Analyze a reference video" with only a job id and a one-time token. The report goes to PAW (it is shown in the dashboard) and, as a .md file, to the team's
Google Drive. Nothing is stored in this (public) repository.

  python tools/analyze.py --job <id> --token <token> --paw https://your-paw-address

Every step is wrapped: if one fails (no speech, nothing readable, no translation) the report says so and the others still count. The slow, model-backed parts live in `Steps`;
tests hand in small fakes, so everything around the models is checked without downloading any.
"""
import argparse, math, os, re, shutil, subprocess, sys, tempfile, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pawlib import post, progress, download, upload_file, sh
import language                       # its helpers only (script_of, ocr, the language tables); its heavy imports happen inside its own main()

W = os.environ.get('JOB_DIR', 'job')
MAX_SECONDS = 300                     # a reference video is looked at for at most the first five minutes
MAX_FRAMES = 12
MIN_EVERY = 6.0
MAX_TRANSLATE = 120                   # lines translated at most (each takes a second or two on the free CPU)
FRAME_DIR = 'ComfyUI/input'           # where ComfyUI looks for the pictures it is asked to describe


# ---------- small pure helpers ----------
def short(e, n=200):
    return re.sub(r'\s+', ' ', str(e)).strip()[:n]


def frame_every(seconds, max_frames=MAX_FRAMES, minimum=MIN_EVERY):
    """One frame about every this many seconds: at least `minimum`, and never more than `max_frames` frames."""
    return float(max(minimum, math.ceil(float(seconds or 0) / max_frames)))


def letters(text):
    """Letters AND the vowel signs that go with them (a Gujarati or Hindi word is mostly signs on letters, and str.isalpha() says no to a sign)."""
    return sum(1 for c in text if unicodedata.category(c)[0] in 'LM')


def clean_screen_text(text):
    """What OCR read on a frame, without the noise: lines of fewer than three letters or mostly symbols are dropped, spaces are tidied, repeated lines kept once."""
    out, seen = [], set()
    for line in (text or '').splitlines():
        line = re.sub(r'\s+', ' ', line).strip(' |~_-—–.,;:\'"`^*#=+<>/\\')
        body = line.replace(' ', '')
        base = sum(1 for c in line if unicodedata.category(c)[0] == 'L')                  # real letters: a line of lone vowel signs is noise
        if not body or base < 2 or letters(line) < 3 or letters(line) / len(body) < 0.6 or line in seen:
            continue
        seen.add(line); out.append(line)
    return '\n'.join(out)


def new_screen_text(frames):
    """[(seconds, text)] with a frame left out when what it shows is what the last kept frame showed (a caption stays on screen for several frames)."""
    out = []
    for t, text in frames:
        text = clean_screen_text(text)
        if not text:
            continue
        if out and (text.casefold() == out[-1][1].casefold() or text.casefold() in out[-1][1].casefold()):
            continue
        out.append((t, text))
    return out


def probe_seconds(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', path], capture_output=True, text=True)
    try:
        return round(float(r.stdout.strip()), 1)
    except ValueError:
        return 0.0


def take_frames(video, every, max_frames, dest):
    """Pictures from the video, one about every `every` seconds (scaled to 768 px wide): [(seconds, path)]."""
    os.makedirs(dest, exist_ok=True)
    for f in os.listdir(dest):
        if f.startswith('uf_'): os.remove(os.path.join(dest, f))
    sh(['ffmpeg', '-v', 'error', '-y', '-i', video, '-vf', f'fps=1/{every:g},scale=768:-2', '-frames:v', str(max_frames), os.path.join(dest, 'uf_%02d.jpg')])
    return [(round(i * every, 1), os.path.join(dest, f)) for i, f in enumerate(sorted(x for x in os.listdir(dest) if x.startswith('uf_')))]


# ---------- the models (real) ----------
class Steps:
    """The slow, model-backed parts. These are the same pieces that ran on GitHub in tools/language.py and tools/understand.py."""

    def hear(self, video, lang, model, tmp):
        """-> (language code, [(start, end, text)]) with Whisper."""
        from transcribe import load_audio, split_words
        from faster_whisper import WhisperModel
        wav = os.path.join(tmp, 'a.wav'); sh(['ffmpeg', '-v', 'error', '-y', '-i', video, '-t', str(MAX_SECONDS), '-vn', '-ac', '1', '-ar', '16000', wav])
        segs, info = WhisperModel(model, device='cpu', compute_type='int8').transcribe(load_audio(wav), language=None if lang in (None, '', 'auto') else lang, vad_filter=True, beam_size=5, condition_on_previous_text=False, word_timestamps=True)
        words = [(w.start, w.end, w.word) for s in segs for w in (s.words or [])]
        return info.language, [(s, e, t.replace('�', '')) for s, e, t in split_words(words)]

    def read(self, frame, langs, tmp):
        return language.ocr(frame, langs, tmp)

    def translator(self):
        """-> a function (text, source language code in NLLB's naming) -> English, with NLLB-200 (about 200 languages)."""
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        tok = AutoTokenizer.from_pretrained(language.NLLB); mdl = AutoModelForSeq2SeqLM.from_pretrained(language.NLLB)
        def translate(text, src, tgt='eng_Latn'):
            tok.src_lang = src
            inp = tok(text, return_tensors='pt', truncation=True, max_length=200)
            out = mdl.generate(**inp, forced_bos_token_id=tok.convert_tokens_to_ids(tgt), max_new_tokens=200, num_beams=4)
            return tok.batch_decode(out, skip_special_tokens=True)[0]
        return translate

    def describe(self, frames):
        """-> one English description per frame, from Florence-2 running inside ComfyUI (which the workflow started)."""
        import understand
        out = []
        os.makedirs(FRAME_DIR, exist_ok=True)
        for i, f in enumerate(frames):
            name = f'uf_{i + 1:02d}.jpg'
            if os.path.abspath(f) != os.path.abspath(os.path.join(FRAME_DIR, name)): shutil.copy(f, os.path.join(FRAME_DIR, name))
            out.append(understand.describe(name)[0])
        return out


# ---------- the analysis ----------
def analyze(video, opts, steps, say, work):
    """The report (a dict: said, written, shown, notes, ...) of one video. `opts`: {lang, whisper, ocr, describe}."""
    notes, tmp = [], tempfile.mkdtemp(dir=work)
    seconds = probe_seconds(video)
    if seconds > MAX_SECONDS: notes.append(f'Only the first {MAX_SECONDS // 60} minutes of this {seconds / 60:.0f}-minute video were looked at.')
    seen = min(seconds or MAX_SECONDS, MAX_SECONDS); every = frame_every(seen)

    lang, lines = None, []                                                                       # 1. what is said
    try:
        lang, lines = steps.hear(video, opts.get('lang'), opts.get('whisper') or 'large-v3', tmp)
        say(f'Speech read: {len(lines)} lines ({lang or "language not detected"})')
    except Exception as e:
        notes.append(f'The speech step failed: {short(e)}'); say(notes[-1])

    frames, written_raw = [], []                                                                 # 2. what is written on screen
    try:
        frames = take_frames(video, every, MAX_FRAMES, os.path.join(work, 'frames'))
    except Exception as e:
        notes.append(f'Could not take pictures from the video: {short(e)}'); say(notes[-1])
    for t, f in frames:
        try: written_raw.append((t, steps.read(f, opts.get('ocr') or 'eng', tmp)))
        except Exception as e:
            notes.append(f'The reading step failed: {short(e)}'); say(notes[-1]); break
    written = new_screen_text(written_raw)
    if frames: say(f'Text found on {len(written)} of {len(frames)} pictures')

    shown = []                                                                                   # 3. what is shown (only when asked: it is slow and may invent details)
    if opts.get('describe') and frames:
        try:
            shown = [{'t': t, 'text': d.strip()} for (t, _), d in zip(frames, steps.describe([f for _, f in frames])) if d and d.strip()]
            say(f'Pictures described: {len(shown)}')
        except Exception as e:
            notes.append(f'The picture description failed: {short(e)}'); say(notes[-1])

    translate = None                                                                             # 4. everything that is not English, in English (the model is loaded only if there is something to translate)
    foreign = lambda t: language.script_of(t) not in (None, 'eng_Latn')
    if (lines and lang not in (None, 'en')) or any(foreign(t) for _, t in written) or any(foreign(t) for _, _, t in lines):
        try: translate = steps.translator()
        except Exception as e:
            notes.append(f'Translation is not available: {short(e)}'); say(notes[-1])
    budget = [MAX_TRANSLATE]

    def english(text, src):
        if not translate or not text.strip() or src in (None, 'eng_Latn') or budget[0] <= 0: return ''
        budget[0] -= 1
        try: return translate(text.replace('\n', ' '), src)
        except Exception as e:
            notes.append(f'A line could not be translated: {short(e, 80)}') if not any(n.startswith('A line could not') for n in notes) else None
            return ''
    hint = language.WHISPER_TO_NLLB.get(lang or '')
    # the translation budget goes to what is written on screen first (short and valuable), then to the speech
    written_items = [{'t': t, 'text': x, **({'english': en} if (en := english(x, language.script_of(x))) else {})} for t, x in written]
    said = [{'t': round(s, 1), 'text': t, **({'english': en} if (en := english(t, hint or language.script_of(t))) else {})} for s, e, t in lines if t.strip()]
    if translate: say('Translated to English')
    return build_report(os.path.basename(video), seconds, lang, said, written_items, shown, notes, every)


def build_report(video, seconds, lang, said, written, shown, notes, every):
    return {'version': 1, 'video': video, 'seconds': seconds or None, 'language': lang, 'every': every, 'said': said, 'written': written, 'shown': shown, 'notes': notes}


def clock(sec):
    t = max(0, round(sec))
    return f'{t // 60}:{t % 60:02d}'


def to_markdown(r):
    """The report as a readable file for Google Drive."""
    names = {'gu': 'Gujarati', 'hi': 'Hindi', 'en': 'English', 'mr': 'Marathi', 'bn': 'Bengali', 'ta': 'Tamil', 'te': 'Telugu', 'kn': 'Kannada', 'ml': 'Malayalam', 'pa': 'Punjabi', 'ur': 'Urdu'}
    md = [f"# Analysis: {r['video']}", f"Spoken language: {names.get(r['language'], r['language'] or 'not detected')}" + (f" · length {clock(r['seconds'])}" if r.get('seconds') else ''), '']
    md += [f'> {n}' for n in r['notes']] + ([''] if r['notes'] else [])
    for title, key in (('Said', 'said'), ('Written on screen', 'written'), ('Shown (an AI description of a few pictures: it may invent details, check it against the video)', 'shown')):
        if not r[key]: continue
        md.append(f'## {title}')
        for x in r[key]:
            md.append(f"**{clock(x['t'])}**  {x['text']}")
            if x.get('english'): md.append(f"  → {x['english']}")
        md.append('')
    return '\n'.join(md)


# ---------- the run (the PAW protocol) ----------
def main(steps=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--job', required=True); ap.add_argument('--token', required=True); ap.add_argument('--paw', required=True)
    a = ap.parse_args()
    steps = steps or Steps()
    shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
    say = lambda msg: progress(a.paw, a.job, a.token, msg)
    try:
        c = post(a.paw, '/api/labs/runner/claim', {'job_id': a.job, 'token': a.token})
        job, u = c['job'], c.get('understand') or {}
        say(f"Job claimed (analyze, {job.get('language') or 'auto'})")
        download(job['ref_video_url'], f'{W}/ref')
        say('Video downloaded')
        report = analyze(f'{W}/ref', {'lang': job.get('language'), 'whisper': u.get('whisper'), 'ocr': u.get('ocr'), 'describe': bool(u.get('describe'))}, steps, say, W)
        report['video'] = (job.get('title') or report['video'])[:160]                  # the downloaded file has no name worth showing: the job's title is the label
        if not (report['said'] or report['written'] or report['shown']):
            raise RuntimeError(report['notes'][0] if report['notes'] else 'Nothing could be heard, read or seen in this video.')
        files = []
        try:                                                      # the Drive copy is a bonus: the report is already safe in the dashboard
            open(f'{W}/analysis.md', 'w', encoding='utf-8').write(to_markdown(report))
            files = [{'id': upload_file(a.paw, a.job, a.token, f'{W}/analysis.md', 'analysis.md', 'text/markdown'), 'name': 'analysis.md'}]
        except Exception as e:
            report['notes'].append(f'The report could not be saved to Drive: {short(e, 120)}')
        post(a.paw, '/api/labs/runner/finish', {'job_id': a.job, 'token': a.token, 'ok': True, 'report': report, 'files': files})
        print('Done.')
    except Exception as e:
        msg = short(e, 280)
        print('FAILED:', msg, file=sys.stderr)
        try: post(a.paw, '/api/labs/runner/finish', {'job_id': a.job, 'token': a.token, 'ok': False, 'error': msg})
        except Exception as e2: print('Could not report the failure:', e2, file=sys.stderr)
        sys.exit(1)
    finally:
        shutil.rmtree(W, ignore_errors=True)


if __name__ == '__main__':
    main()
