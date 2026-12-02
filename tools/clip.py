#!/usr/bin/env python3
"""Cut short 9:16 clips from a long video or trailer, with burned-in subtitles. Started by the workflow "Cut clips from a PAW job" in two steps, so a person checks the cuts before anything is rendered:

  --mode propose   video -> ffmpeg (length, shot changes) + Whisper (speech with times)
                         -> candidate clips that start and end on sentence boundaries (never mid-sentence)
                         -> Qwen picks the best ones BY NUMBER and writes a title, a hook and a reason for each (it never invents times)
                         -> the proposal goes back to PAW, where the team edits and approves it. Nothing is rendered.
  --mode render    the cuts the team approved (from PAW) -> Whisper reads only those parts for the subtitles
                         -> ffmpeg cuts each to 9:16 (blurred background, the whole frame visible), subtitles burned in, loudness levelled
                         -> every clip (and optionally its .srt) goes to Google Drive through PAW.
                   Without approved cuts (an older PAW, or --local) it does both steps in one go.

A job can ask for TRAILERS instead of clips (--output trailers), or for BOTH (--output both: one run understands the video once and proposes clips and trailer versions together): the "director" step then builds several versions (a mystery teaser, the full story, an emotional cut, a fast hype cut, a question hook),
each an ordered list of moments joined into one 9:16 video with a title on the first seconds, subtitles and, if chosen, one of our own music beds. Qwen directs by numbers (it cannot invent a time);
a plain rule directs any version it cannot.

If the model is unavailable or answers badly, a plain scoring rule picks instead, so a run always finishes.
Local try-out without PAW:  python tools/clip.py --source clip.mp4 --local out_clips [--lines-json lines.json] [--no-llm] [--cuts-json cuts.json] [--output trailers --versions 5]
"""
import argparse, json, os, re, shutil, subprocess, sys, urllib.request, urllib.error
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import subs
from pawlib import progress

W = os.environ.get('JOB_DIR', 'job')
REPO, FILE = os.environ.get('DRAFT_MODEL_REPO', 'Qwen/Qwen3-8B-GGUF'), os.environ.get('DRAFT_MODEL_FILE', 'Qwen3-8B-Q4_K_M.gguf')


def sh(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode: raise RuntimeError(f"{os.path.basename(cmd[0])} failed: {(r.stderr or r.stdout)[-300:]}")
    return r


# ---------- choosing clips (pure functions) ----------
def candidates(lines, cuts, dur, mn, mx, limit=24):
    """Windows that start at a sentence start (after a pause) and end at a sentence end, between mn and mx seconds. Each: {id, start, end, text, score}."""
    out = []
    for i, (s, e, t) in enumerate(lines):
        if i and s - lines[i - 1][1] < 0.35 and i % 3: continue            # prefer starts after a pause
        j, text = i, []
        while j < len(lines) and lines[j][1] - s <= mx:
            text.append(lines[j][2]); j += 1
            if lines[j - 1][1] - s >= mn: break
        if not text or lines[j - 1][1] - s < mn: continue
        a, b = s, lines[j - 1][1]
        for c in cuts:                                                    # sit on a shot change when one is very close
            if abs(c - a) <= 0.5: a = c
            if abs(c - b) <= 0.5: b = c
        body = ' '.join(text); words = len(body.split())
        score = words / max(1.0, b - a) + (1.5 if '?' in text[0] or '!' in text[0] else 0) + min(2.0, sum(ch.isdigit() for ch in body) / 6) + (0.5 if i == 0 else 0)
        out.append({'start': max(0.0, a - 0.15), 'end': min(dur, b + 0.25), 'text': body, 'score': round(score, 3)})
    out.sort(key=lambda c: -c['score'])
    keep = []
    for c in out:
        if all(overlap(c, k) <= 0.2 for k in keep): keep.append(c)
        if len(keep) >= limit: break
    keep.sort(key=lambda c: c['start'])
    for n, c in enumerate(keep, 1): c['id'] = n
    return keep


def overlap(a, b):
    o = min(a['end'], b['end']) - max(a['start'], b['start'])
    return max(0.0, o) / max(0.1, min(a['end'] - a['start'], b['end'] - b['start']))


def choose(cands, count, picks=None):
    """The picked candidates, best first: the model's numbers when they are valid, then the highest-scoring unused ones, never overlapping more than 20%."""
    by = {c['id']: c for c in cands}; chosen = []
    for p in (picks or []):
        c = by.get(p.get('id') if isinstance(p, dict) else p)
        if c and all(overlap(c, k) <= 0.2 for k in chosen) and c not in chosen:
            chosen.append({**c, 'title': (p.get('title') if isinstance(p, dict) else '') or '', 'hook': (p.get('hook') if isinstance(p, dict) else '') or '', 'why': (p.get('why') if isinstance(p, dict) else '') or ''})
        if len(chosen) >= count: return chosen
    for c in sorted(cands, key=lambda x: -x['score']):
        if len(chosen) >= count: break
        if all(overlap(c, k) <= 0.2 for k in chosen) and c['id'] not in [x['id'] for x in chosen]: chosen.append({**c, 'title': '', 'hook': c['text'][:60], 'why': 'Picked by a plain scoring rule (the model was not used).'})
    return chosen


def ask_model(cands, count, lang):
    """Qwen picks by number. Raises if the model is not available (the caller then falls back)."""
    from huggingface_hub import hf_hub_download
    from llama_cpp import Llama
    free_whisper()
    llm = Llama(model_path=hf_hub_download(REPO, FILE), n_ctx=6144, n_threads=os.cpu_count() or 4, verbose=False)
    listing = '\n'.join(f"[{c['id']}] ({c['end'] - c['start']:.0f}s) {c['text'][:380]}" for c in cands)
    system = ('You are a short-form video editor. From numbered candidate clips of a long video, pick the best ones to post as Instagram Reels: '
              'the strongest hook in the first line, a complete thought, something people would share. Choose different parts of the video. '
              'Reply with JSON only: {"picks":[{"id":1,"title":"short file-safe title in English","hook":"the first line viewers hear","why":"one short sentence in English: why this moment works"}]}. Best first.')
    schema = {'type': 'object', 'required': ['picks'], 'properties': {'picks': {'type': 'array', 'items': {'type': 'object', 'required': ['id', 'title', 'hook', 'why'],
              'properties': {'id': {'type': 'integer'}, 'title': {'type': 'string'}, 'hook': {'type': 'string'}, 'why': {'type': 'string'}}}}}}
    out = llm.create_chat_completion(messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': f'Language of the video: {lang}. Pick the {count} best.\n\n{listing} /no_think'}],
                                     response_format={'type': 'json_object', 'schema': schema}, max_tokens=1200, temperature=0.3)
    return json.loads(out['choices'][0]['message']['content'])['picks']


# ---------- work ----------
def post(paw, path, body, timeout=120):
    req = urllib.request.Request(paw.rstrip('/') + path, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'}, method='POST')
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r: return json.load(r).get('data')
    except urllib.error.HTTPError as e:
        try: msg = json.load(e).get('error', {}).get('message')
        except Exception: msg = None
        raise RuntimeError(msg or f'PAW answered {e.code} for {path}')


def drive_id(url):
    m = re.search(r'/d/([A-Za-z0-9_-]+)', url or '') or re.search(r'[?&]id=([A-Za-z0-9_-]+)', url or '')
    return m.group(1) if m else None


def download(url, dest):
    i = drive_id(url)
    sh(['curl', '-fsSL', '--max-time', '1500', '-o', dest, f'https://drive.google.com/uc?export=download&confirm=t&id={i}' if i else url])
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', dest], capture_output=True, text=True)
    if r.returncode or not r.stdout.strip(): raise RuntimeError('The link did not give a readable video. Is it shared as "anyone with the link"?')
    return float(r.stdout.strip())


_WHISPER = {}


def free_whisper():
    """Let go of the speech model before the language model loads: both together needed ~13 GB on a 16 GB runner."""
    import gc
    _WHISPER.clear(); gc.collect()


def speech_pieces(audio, sr=16000, target=25.0, reach=7.0):
    """(start, end) seconds of pieces about `target` long, each ending at the quietest 0.2 s of its last `reach` seconds."""
    import numpy as np
    total = len(audio) / sr
    if total <= target + reach: return [(0.0, total)]
    out = []; a = 0.0
    while total - a > target + reach:
        lo, hi = int((a + target - reach) * sr), int((a + target) * sr); w = int(0.2 * sr)
        seg = np.abs(audio[lo:hi + w]); step = w // 4
        best = min(range(0, max(1, len(seg) - w), step), key=lambda i: float(seg[i:i + w].mean()))
        b = (lo + best + w // 2) / sr; out.append((a, b)); a = b
    out.append((a, total)); return out


def read_speech(wav, lang, model, offset=0.0):
    """Speech lines (start, end, text) of a 16 kHz wav, shifted by `offset` seconds so times are those of the whole video."""
    sys.path.insert(0, HERE)
    from transcribe import load_audio, split_words
    from faster_whisper import WhisperModel
    if model not in _WHISPER: _WHISPER[model] = WhisperModel(model, device='cpu', compute_type='int8')
    audio = load_audio(wav); words = []; info = None
    # Whisper skips whole sentences on long audio (seen on real Gujarati), so it reads short pieces, each cut at a quiet moment.
    for a, b in speech_pieces(audio):
        segs, info = _WHISPER[model].transcribe(audio[int(a * 16000):int(b * 16000)], language=None if lang == 'auto' else lang, vad_filter=True, beam_size=5, condition_on_previous_text=False, word_timestamps=True)
        words += [(w.start + a + offset, w.end + a + offset, w.word) for s in segs for w in (s.words or [])]
    lang_out = info.language if info else (lang if lang != 'auto' else 'en')
    return [(s, e, t.replace('�', '')) for s, e, t in split_words(words, max_chars=90)], lang_out


def transcribe(src, lang, model):
    wav = f'{W}/a.wav'; sh(['ffmpeg', '-v', 'error', '-y', '-i', src, '-vn', '-ac', '1', '-ar', '16000', wav])
    return read_speech(wav, lang, model)


def transcribe_window(src, a, b, lang, model, pad=1.0):
    """Only the speech of one approved cut (a little either side), for its subtitles: far quicker than reading the whole video again."""
    s0 = max(0.0, a - pad); wav = f'{W}/w.wav'
    sh(['ffmpeg', '-v', 'error', '-y', '-ss', f'{s0:.2f}', '-to', f'{b + pad:.2f}', '-i', src, '-vn', '-ac', '1', '-ar', '16000', wav])
    return read_speech(wav, lang, model, offset=s0)[0]


def shot_changes(src):
    r = subprocess.run(['ffmpeg', '-i', src, '-vf', "select='gt(scene,0.3)',showinfo", '-an', '-f', 'null', '-'], capture_output=True, text=True)
    return [float(x) for x in re.findall(r'pts_time:([0-9.]+)', r.stderr)]


def render(src, a, b, lines, style, out, fontsdir, norm=True):
    """9:16, blurred background with the whole frame in front, subtitles burned in (or none), loudness levelled (norm=False: only short fades, for a piece that is joined into a trailer)."""
    sub = ''
    if style != 'off' and lines:
        open(f'{W}/sub.ass', 'w', encoding='utf-8').write(subs.ass(subs.clip_lines(lines, a, b), style='box' if style == 'box' else 'classic'))
        sub = f",subtitles={W}/sub.ass" + (f":fontsdir={fontsdir}" if fontsdir else '')
    vf = f"split[a][b];[a]scale=-2:1920,crop=1080:1920,boxblur=24:2[bg];[b]scale=1080:-2[fg];[bg][fg]overlay=0:(H-h)/2,setsar=1{sub}"
    af = 'afade=t=in:d=0.1,loudnorm=I=-14:TP=-1.5' if norm else f'afade=t=in:d=0.08,afade=t=out:st={max(0.0, b - a - 0.08):.2f}:d=0.08'
    sh(['ffmpeg', '-y', '-ss', f'{a:.2f}', '-to', f'{b:.2f}', '-i', src, '-filter_complex', vf, '-af', af,
        '-c:v', 'libx264', '-crf', '20', '-preset', 'fast', '-c:a', 'aac', '-ar', '44100', '-ac', '2', '-b:a', '160k', '-movflags', '+faststart', out])


# ---------- trailers: the director (pure functions + one model call) ----------
ANGLES = [
    ('Mystery teaser', 'Open on the strongest question or surprise, show a few glimpses, never give the answer away.', 15, 'mystery'),
    ('The full story', 'Tell it in order: the setting, the build-up, the big moment.', 45, 'story'),
    ('Emotional', 'The most heartfelt, human lines. Slow and warm.', 30, 'emotional'),
    ('Fast hype', 'Short punchy moments with a quick rhythm and the most surprising facts.', 20, 'hype'),
    ('Question hook', 'Start by asking the viewer a question, answer it step by step, end with an invitation to follow.', 30, 'question'),
    ('Facts and numbers', 'The numbers, dates and facts that make people say wow.', 25, 'facts'),
]


def seconds(m): return m['end'] - m['start']


def fill(order, target, cap=1.25):
    """Moments in the order given, until the target length is reached (never beyond target x cap, but always at least two when there are two)."""
    out, total = [], 0.0
    for m in order:
        if out and total >= target: break
        if out and total + seconds(m) > target * cap: continue
        out.append(m); total += seconds(m)
    return out


def rule_version(kind, moments, target):
    """A version made by a plain rule, for when the model cannot: which moments, in what order."""
    by_score = sorted(moments, key=lambda m: -m['score'])
    if kind == 'mystery':
        q = [m for m in by_score if '?' in m['text']] or by_score
        hook = q[0]; rest = fill([m for m in by_score if m is not hook], max(1.0, target - seconds(hook)))
        return [hook] + sorted(rest, key=lambda m: m['start'])
    if kind == 'story': return sorted(fill(by_score, target, 1.4), key=lambda m: m['start'])
    if kind == 'emotional': return sorted(fill(sorted(moments, key=lambda m: -seconds(m)), target), key=lambda m: m['start'])
    if kind == 'hype': return fill(sorted(moments, key=lambda m: -(m['score'] / max(1.0, seconds(m)))), target)
    if kind == 'question':
        q = sorted([m for m in moments if '?' in m['text']], key=lambda m: m['start'])[:1]
        rest = fill([m for m in by_score if m not in q], max(1.0, target - sum(seconds(m) for m in q)))
        return q + sorted(rest, key=lambda m: m['start'])
    if kind == 'facts': return sorted(fill(sorted(moments, key=lambda m: -sum(ch.isdigit() for ch in m['text'])), target), key=lambda m: m['start'])
    return sorted(fill(by_score, target), key=lambda m: m['start'])


def version_of(angle, moms, extra=None):
    name, why, target, kind = angle
    extra = extra or {}
    return {'name': name, 'angle': why, 'title': (extra.get('title') or name)[:60], 'hook': (extra.get('hook') or (moms[0]['text'][:70] if moms else ''))[:120],
            'steps': [{'start': round(m['start'], 2), 'end': round(m['end'], 2), 'text': m['text']} for m in moms]}


def direct_choose(moments, count, picks=None):
    """The versions, one per angle: the model's moment numbers when they are valid (known, no repeats, at least two, trimmed to about the target length), otherwise a plain rule. Never invents a time."""
    by, out = {m['id']: m for m in moments}, []
    for i, angle in enumerate(ANGLES[:max(1, min(count, len(ANGLES)))]):
        target, p, chosen = angle[2], (picks[i] if picks and i < len(picks) and isinstance(picks[i], dict) else {}), []
        for n in (p.get('moments') or []):
            m = by.get(n if isinstance(n, int) else None)
            if m and m not in chosen: chosen.append(m)
        total = 0.0; kept = []
        for m in chosen:
            if kept and total + seconds(m) > target * 1.35: break
            kept.append(m); total += seconds(m)
        if len(kept) < 2: kept, p = rule_version(angle[3], moments, target), {}
        out.append(version_of(angle, kept, p))
    return out


def ask_director(moments, count, lang):
    """Qwen directs the versions by number. Raises if the model is unavailable (the caller then falls back to the rules)."""
    from huggingface_hub import hf_hub_download
    from llama_cpp import Llama
    free_whisper()
    llm = Llama(model_path=hf_hub_download(REPO, FILE), n_ctx=8192, n_threads=os.cpu_count() or 4, verbose=False)
    use = sorted(sorted(moments, key=lambda m: -m['score'])[:40], key=lambda m: m['start'])
    listing = '\n'.join(f"[{m['id']}] ({seconds(m):.0f}s) {m['text'][:170]}" for m in use)
    angles = '\n'.join(f"{i + 1}. {a[0]} (about {a[2]} seconds): {a[1]}" for i, a in enumerate(ANGLES[:count]))
    system = ('You are a trailer editor for short vertical videos. From numbered moments of a long video, build the trailer versions asked for. Each version is an ordered list of moment numbers: '
              'the first moment must be a strong hook, then build, then a payoff; a moment may be used in several versions but never twice in one. Use the video\'s own order only when the angle says to tell the story in order. '
              'Reply with JSON only: {"versions":[{"title":"short title in English","hook":"the first line viewers see","moments":[3,7,1]}]} with one entry per angle, in the same order.')
    schema = {'type': 'object', 'required': ['versions'], 'properties': {'versions': {'type': 'array', 'items': {'type': 'object', 'required': ['title', 'hook', 'moments'],
              'properties': {'title': {'type': 'string'}, 'hook': {'type': 'string'}, 'moments': {'type': 'array', 'items': {'type': 'integer'}}}}}}}
    out = llm.create_chat_completion(messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': f'Language of the video: {lang}.\n\nAngles:\n{angles}\n\nMoments:\n{listing} /no_think'}],
                                     response_format={'type': 'json_object', 'schema': schema}, max_tokens=1600, temperature=0.4)
    return json.loads(out['choices'][0]['message']['content'])['versions']


def trailer_moments(lines, cuts, dur):
    """Short moments that start and end on a sentence, for the director to choose from."""
    return candidates(lines, cuts, dur, 3, 14, limit=60)


def title_ass(text, path, secs=2.8):
    """The first line of a trailer, large at the top for its first seconds."""
    safe = re.sub(r'[{}\\]', '', ' '.join(text.split()))
    open(path, 'w', encoding='utf-8').write(
        '[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\nWrapStyle: 0\n\n[V4+ Styles]\n'
        'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n'
        f'Style: Title,{subs.family(safe)},70,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,5,2,8,60,60,260,1\n\n'
        '[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n'
        f'Dialogue: 0,0:00:00.00,0:00:{secs:05.2f},Title,,0,0,0,,{safe}\n')


def director(moms, cfg, lang, no_llm, P):
    picks = None
    if not no_llm:
        try: picks = ask_director(moms, cfg['versions'], lang); P('Qwen directed the trailer versions')
        except Exception as e: P(f'Model not used ({str(e)[:100]}); directing by rules')
    return direct_choose(moms, cfg['versions'], picks)


MUSIC_GAIN = {'low': 0.10, 'medium': 0.18, 'high': 0.30}


def render_trailer(src, v, cfg, out, fontsdir, whisper, windows, P, full=None):
    """One trailer version: every moment cut to 9:16 and joined in order, the first line on top for the first seconds, subtitles of what is said, and a music bed under the original sound."""
    steps = v['steps']; pieces, mapped, t = [], [], 0.0
    for k, st in enumerate(steps):
        a, b = float(st['start']), float(st['end'])
        seg = f"{W}/seg_{v['id']}_{k}.mp4"; render(src, a, b, [], 'off', seg, fontsdir, norm=False); pieces.append(seg)
        if cfg['style'] != 'off' or cfg['srt']:
            if full is not None: wl = full
            else:
                if (a, b) not in windows: windows[(a, b)] = transcribe_window(src, a, b, cfg['lang'], whisper)
                wl = windows[(a, b)]
            mapped += [(s + t, e + t, x) for s, e, x in subs.clip_lines(wl, a, b)]
        t += b - a
    lst = f"{W}/list_{v['id']}.txt"; open(lst, 'w').write(''.join(f"file '{os.path.abspath(p)}'\n" for p in pieces))
    joined = f"{W}/joined_{v['id']}.mp4"; sh(['ffmpeg', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', joined])
    vf, ins = [], ['-i', joined]
    fd = (f':fontsdir={fontsdir}' if fontsdir else '')
    if cfg['style'] != 'off' and mapped:
        open(f"{W}/tsub_{v['id']}.ass", 'w', encoding='utf-8').write(subs.ass(mapped, style='box' if cfg['style'] == 'box' else 'classic')); vf.append(f"subtitles={W}/tsub_{v['id']}.ass{fd}")
    first = (v.get('hook') or v.get('title') or '').strip()
    if first: title_ass(first, f"{W}/ttitle_{v['id']}.ass"); vf.append(f"subtitles={W}/ttitle_{v['id']}.ass{fd}")
    af = '[0:a]loudnorm=I=-14:TP=-1.5[a]'
    if cfg.get('music') and cfg['music'] != 'off':
        try:
            import sounds
            bed = f"{W}/bed_{v['id']}.wav"; sounds.write_wav(bed, sounds.make_bed(cfg['music'], t + 1.0)); ins += ['-i', bed]
            af = f"[1:a]volume={MUSIC_GAIN.get(cfg.get('level'), 0.18)},afade=t=out:st={max(0.0, t - 2.0):.2f}:d=2[m];[0:a][m]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-14:TP=-1.5[a]"
        except Exception as e: P(f'Music not added ({str(e)[:80]})')
    fc = (f"[0:v]{','.join(vf)}[v];" if vf else '[0:v]null[v];') + af
    sh(['ffmpeg', '-y', *ins, '-filter_complex', fc, '-map', '[v]', '-map', '[a]', '-c:v', 'libx264', '-crf', '20', '-preset', 'fast', '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', out])
    return mapped


def propose(lines, src, dur, cfg, lang, no_llm, P):
    """Understand the video: the best moments as cuts (start, end, title, hook, why, text). Qwen chooses; a scoring rule fills in when it cannot."""
    cands = candidates(lines, shot_changes(src), dur, cfg['mn'], cfg['mx'])
    if not cands: raise RuntimeError(f"No part of the video fits clips of {cfg['mn']}-{cfg['mx']} seconds that start and end on a sentence.")
    picks = None
    if not no_llm:
        try: picks = ask_model(cands, cfg['count'], lang); P('Qwen chose the cuts')
        except Exception as e: P(f'Model not used ({str(e)[:100]}); picking by score')
    return choose(cands, cfg['count'], picks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--job'); ap.add_argument('--token'); ap.add_argument('--paw'); ap.add_argument('--mode', default='render', choices=['propose', 'render'])
    ap.add_argument('--source'); ap.add_argument('--local', help='folder: write the clips here instead of sending them to PAW')
    ap.add_argument('--lines-json'); ap.add_argument('--cuts-json', help='local: render these cuts [{start,end,title}] instead of choosing')
    ap.add_argument('--no-llm', action='store_true'); ap.add_argument('--count', type=int, default=5); ap.add_argument('--min', type=int, default=20); ap.add_argument('--max', type=int, default=45)
    ap.add_argument('--style', default='classic'); ap.add_argument('--srt', action='store_true'); ap.add_argument('--lang', default='auto'); ap.add_argument('--whisper', default=os.environ.get('WHISPER_MODEL', 'large-v3'))
    ap.add_argument('--fontsdir', default=os.environ.get('FONTS_DIR', ''))
    ap.add_argument('--output', default='clips', choices=['clips', 'trailers', 'both']); ap.add_argument('--versions', type=int, default=5); ap.add_argument('--music', default='off'); ap.add_argument('--level', default='medium'); ap.add_argument('--trailers-json', help='local: render these versions [{id,name,title,hook,steps:[{start,end}]}] instead of directing')
    a = ap.parse_args()
    shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
    files, title, approved, approved_tr, approved_lines = [], 'clip', [], [], None
    try:
        if a.local:
            src, cfg = a.source, dict(count=a.count, mn=a.min, mx=a.max, style=a.style, srt=a.srt, lang=a.lang, output=a.output, versions=a.versions, music=a.music, level=a.level); os.makedirs(a.local, exist_ok=True)
            dur = float(sh(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', src]).stdout)
            if a.cuts_json: approved = json.load(open(a.cuts_json, encoding='utf-8'))
            if a.trailers_json: approved_tr = json.load(open(a.trailers_json, encoding='utf-8'))
        else:
            c = post(a.paw, '/api/labs/runner/claim', {'job_id': a.job, 'token': a.token}); job = c['job']; o = job.get('options') or {}
            title = job.get('title') or 'clip'; approved = c.get('cuts') or []; approved_tr = c.get('trailers') or []
            if o.get('whisper') in ('large-v3', 'medium'): a.whisper = o['whisper']          # the speech model the team chose for this job
            if isinstance(c.get('lines'), list): approved_lines = [(float(x[0]), float(x[1]), str(x[2])) for x in c['lines'] if len(x) >= 3]          # the subtitle words as the team corrected them
            cfg = dict(count=o.get('clipCount', 5), mn=o.get('clipMin', 20), mx=o.get('clipMax', 45), style=o.get('subtitles', 'classic'), srt=bool(o.get('srt')), lang=job.get('language') or 'auto', output=o.get('output', 'clips'), versions=o.get('versions', 5), music=o.get('music', 'off'), level=o.get('musicLevel') if o.get('musicLevel') in MUSIC_GAIN else 'medium')
            src = f'{W}/source.mp4'; dur = download(job['ref_video_url'], src)
        P = (lambda m: progress(a.paw, a.job, a.token, m)) if not a.local else (lambda m: print(m, flush=True))
        kind = cfg['output']; want_clips, want_trailers, both = kind in ('clips', 'both'), kind in ('trailers', 'both'), kind == 'both'
        proposing = a.mode == 'propose' and not a.local

        def understand_clips(lines, lang):
            return propose(lines, src, dur, cfg, lang, a.no_llm, P)

        def understand_trailers(lines, lang):
            mom = trailer_moments(lines, shot_changes(src), dur)
            if len(mom) < 3: raise RuntimeError('The video is too short, or has too little speech, to build trailer versions from.')
            return mom, director(mom, cfg, lang, a.no_llm, P)

        if proposing:
            P(f"Finding the cuts: video downloaded ({dur:.0f}s), reading the speech")
            lines, lang = transcribe(src, cfg['lang'], a.whisper)
            P(f'Speech read: {len(lines)} lines ({lang})')
            if not lines: raise RuntimeError('No speech was found in the video, so there is nothing to build clips around.')
            body, problems = {'job_id': a.job, 'token': a.token, 'duration': dur, 'lang': lang, 'lines': [[round(s, 2), round(e, 2), t] for s, e, t in lines]}, []
            if want_clips:
                try:
                    chosen = understand_clips(lines, lang)
                    body['cuts'] = [{'start': round(c['start'], 2), 'end': round(c['end'], 2), 'title': c.get('title', ''), 'hook': c.get('hook', ''), 'why': c.get('why', ''), 'text': c['text']} for c in chosen]
                except RuntimeError as e:
                    if not both: raise
                    problems.append(str(e)); P(f'No clips: {str(e)[:120]}')
            if want_trailers:
                try:
                    mom, versions = understand_trailers(lines, lang)
                    body['moments'] = [{'start': m['start'], 'end': m['end'], 'text': m['text']} for m in mom]; body['versions'] = versions
                except RuntimeError as e:
                    if not both: raise
                    problems.append(str(e)); P(f'No trailers: {str(e)[:120]}')
            if not body.get('cuts') and not body.get('versions'): raise RuntimeError(problems[0] if problems else 'Nothing could be proposed from this video.')
            post(a.paw, '/api/labs/runner/cuts', body)
            print(f"Done: {len(body.get('cuts', []))} cuts and {len(body.get('versions', []))} trailer versions handed in for checking."); return

        lines, windows, vs, chosen = None, {}, [], []
        if not approved and not approved_tr:          # nothing approved (an older PAW, or a local try-out): understand and render in one go
            if a.lines_json: lines, lang = [tuple(x) for x in json.load(open(a.lines_json, encoding='utf-8'))], cfg['lang']
            else: lines, lang = transcribe(src, cfg['lang'], a.whisper)
            P(f'Speech read: {len(lines)} lines ({lang})')
            if not lines: raise RuntimeError('No speech was found in the video, so there is nothing to build clips around.')
            if want_clips: chosen = understand_clips(lines, lang)
            if want_trailers: vs = [{**v, 'id': i + 1} for i, v in enumerate(understand_trailers(lines, lang)[1])]
        else:                                          # the team's choices, exactly
            if approved_lines is not None: lines = approved_lines          # corrected subtitle words: used instead of reading each cut again
            chosen = [{'start': float(x['start']), 'end': float(x['end']), 'title': x.get('title') or '', 'hook': x.get('hook') or '', 'text': ''} for x in approved]
            vs = approved_tr
            P(f'Video downloaded: {dur:.0f}s. Rendering ' + ' and '.join(x for x in [f'the {len(chosen)} approved clips' if chosen else '', f'the {len(vs)} approved trailer versions' if vs else ''] if x))
        for v in vs:
            name = f"{'trailer_' if both else ''}{int(v.get('id', 1)):02d}_{re.sub(r'[^A-Za-z0-9]+', '_', v.get('name') or v.get('title') or title)[:40].strip('_') or 'trailer'}"
            out = (os.path.join(a.local, name + '.mp4') if a.local else f'{W}/{name}.mp4')
            mapped = render_trailer(src, v, cfg, out, a.fontsdir, a.whisper, windows, P, full=lines)
            files.append((out, name + '.mp4', 'video/mp4'))
            if cfg['srt']:
                sp = out[:-4] + '.srt'; open(sp, 'w', encoding='utf-8').write(subs.srt(mapped)); files.append((sp, name + '.srt', 'application/x-subrip'))
            P(f"Trailer {v.get('id', '')} made: {v.get('name') or v.get('title') or ''} ({sum(float(st['end']) - float(st['start']) for st in v['steps']):.0f}s)")
        for n, c in enumerate(chosen, 1):
            name = f"{'clip_' if both else ''}{n:02d}_{re.sub(r'[^A-Za-z0-9]+', '_', c['title'] or title)[:40].strip('_') or 'clip'}"
            out = (os.path.join(a.local, name + '.mp4') if a.local else f'{W}/{name}.mp4')
            if lines is not None: cl = lines
            elif a.lines_json: cl = [tuple(x) for x in json.load(open(a.lines_json, encoding='utf-8'))]
            elif cfg['style'] == 'off' and not cfg['srt']: cl = []
            else: cl = transcribe_window(src, c['start'], c['end'], cfg['lang'], a.whisper)
            render(src, c['start'], c['end'], cl, cfg['style'], out, a.fontsdir)
            files.append((out, name + '.mp4', 'video/mp4'))
            if cfg['srt']:
                sp = out[:-4] + '.srt'; open(sp, 'w', encoding='utf-8').write(subs.srt(subs.clip_lines(cl, c['start'], c['end']))); files.append((sp, name + '.srt', 'application/x-subrip'))
            P(f"Clip {n} of {len(chosen)} made ({c['start']:.0f}-{c['end']:.0f}s)")
        if a.local: print('Done (local).'); return
        sent = []
        for path, name, mime in files:
            up = post(a.paw, '/api/labs/runner/upload', {'job_id': a.job, 'token': a.token, 'size': os.path.getsize(path), 'name': name, 'mime': mime})
            req = urllib.request.Request(up['uploadUrl'], data=open(path, 'rb').read(), headers={'Content-Type': mime}, method='PUT')
            with urllib.request.urlopen(req, timeout=900) as r: fid = json.load(r).get('id')
            if not fid: raise RuntimeError('Google Drive did not return a file.')
            sent.append({'id': fid, 'name': name})
        post(a.paw, '/api/labs/runner/finish', {'job_id': a.job, 'token': a.token, 'ok': True, 'files': sent})
        print(f'Done: {len(sent)} files saved to Drive.')
    except Exception as e:
        msg = str(e)[:280]; print('FAILED:', msg, file=sys.stderr)
        if not a.local:
            try: post(a.paw, '/api/labs/runner/finish', {'job_id': a.job, 'token': a.token, 'ok': False, 'error': msg})
            except Exception as e2: print('Could not report the failure:', e2, file=sys.stderr)
        sys.exit(1)
    finally:
        if not a.local: shutil.rmtree(W, ignore_errors=True)


if __name__ == '__main__':
    main()
