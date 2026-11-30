#!/usr/bin/env python3
"""Understand a video in any language: what is SAID (Whisper), what is WRITTEN on screen (Tesseract OCR), what is SHOWN (the English frame descriptions
from understand.py), and all of it translated to English (NLLB-200, which knows about 200 languages, Gujarati and Hindi included).

Writes out/understanding-<name>.md and .json: one block per few seconds of the video. Every step is wrapped so one failing step is reported, not fatal.

  python tools/language.py video-ref/clip.mp4 --name clip --every 6 [--lang auto|gu|hi|en|...] [--model large-v3]
"""
import argparse, glob, json, os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = [('guj_Gujr', 0x0A80, 0x0AFF), ('hin_Deva', 0x0900, 0x097F), ('ben_Beng', 0x0980, 0x09FF), ('pan_Guru', 0x0A00, 0x0A7F), ('tam_Taml', 0x0B80, 0x0BFF),
           ('tel_Telu', 0x0C00, 0x0C7F), ('kan_Knda', 0x0C80, 0x0CFF), ('mal_Mlym', 0x0D00, 0x0D7F), ('urd_Arab', 0x0600, 0x06FF)]
WHISPER_TO_NLLB = {'gu': 'guj_Gujr', 'hi': 'hin_Deva', 'en': 'eng_Latn', 'mr': 'mar_Deva', 'bn': 'ben_Beng', 'ta': 'tam_Taml', 'te': 'tel_Telu', 'kn': 'kan_Knda', 'ml': 'mal_Mlym', 'pa': 'pan_Guru', 'ur': 'urd_Arab'}
NLLB = 'facebook/nllb-200-distilled-600M'


def script_of(text):
    """The language family of a piece of text by its letters: an NLLB code, 'eng_Latn' for Latin letters, or None."""
    counts = {code: sum(1 for ch in text if lo <= ord(ch) <= hi) for code, lo, hi in SCRIPTS}
    best = max(counts, key=counts.get)
    if counts[best] >= 2: return best
    return 'eng_Latn' if sum(ch.isascii() and ch.isalpha() for ch in text) >= 3 else None


def assign(lines, every, n):
    """lines: [(start, end, text)] -> a list of n blocks (one per `every` seconds) holding the lines that START in that window."""
    blocks = [[] for _ in range(n)]
    for s, e, t in lines:
        i = min(n - 1, max(0, int(s // every)))
        blocks[i].append(t)
    return blocks


def ocr(path, langs, tmp):
    """Read the text on a frame. Two tries (as is, and with only the bright text kept: white captions over footage) and the one tesseract is more sure of wins."""
    from PIL import Image
    best = ('', 0.0)
    im = Image.open(path).convert('L')
    big = im.resize((im.width * 3 // 2, im.height * 3 // 2))
    variants = [('plain', big), ('bright', big.point(lambda p: 0 if p > 205 else 255))]
    for name, img in variants:
        f = os.path.join(tmp, f'ocr_{name}.png'); img.save(f)
        r = subprocess.run(['tesseract', f, 'stdout', '-l', langs, '--psm', '6', 'tsv'], capture_output=True, text=True)
        if r.returncode: raise RuntimeError('tesseract: ' + (r.stderr or '')[-200:])
        lines, confs = {}, []
        for row in r.stdout.splitlines()[1:]:
            c = row.split('\t')
            if len(c) < 12 or not c[11].strip(): continue
            try: conf = float(c[10])
            except ValueError: continue
            if conf < 45: continue
            lines.setdefault((c[2], c[3], c[4]), []).append(c[11].strip()); confs.append(conf)
        text = '\n'.join(' '.join(w) for w in lines.values()).strip()
        score = sum(confs) / max(1, len(confs)) * min(len(text), 80) if text else 0
        if score > best[1]: best = (text, score)
    return best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video'); ap.add_argument('--name', required=True); ap.add_argument('--every', type=float, default=6.0)
    ap.add_argument('--lang', default='auto'); ap.add_argument('--model', default=os.environ.get('WHISPER_MODEL', 'large-v3'))
    ap.add_argument('--ocr', default='guj+hin+eng'); ap.add_argument('--frames', default='ComfyUI/input'); ap.add_argument('--out', default='out')
    a = ap.parse_args()
    notes, tmp = [], tempfile.mkdtemp()
    unders = os.path.join(a.out, f'understand-{a.name}.json')
    shots = json.load(open(unders))['frames'] if os.path.exists(unders) else []
    frames = sorted(glob.glob(os.path.join(a.frames, 'uf_*.jpg')))
    n = max(len(frames), len(shots), 1)

    # 1. what is said
    lines, spoken_lang = [], None
    try:
        sys.path.insert(0, HERE)
        from transcribe import load_audio, split_words
        from faster_whisper import WhisperModel
        wav = os.path.join(tmp, 'a.wav')
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', a.video, '-vn', '-ac', '1', '-ar', '16000', wav], check=True)
        model = WhisperModel(a.model, device='cpu', compute_type='int8')
        segs, info = model.transcribe(load_audio(wav), language=None if a.lang == 'auto' else a.lang, vad_filter=True, beam_size=5, condition_on_previous_text=False, word_timestamps=True)
        words = [(w.start, w.end, w.word) for s in segs for w in (s.words or [])]
        lines = [(s, e, t.replace('�', '')) for s, e, t in split_words(words)]
        spoken_lang = info.language
        print(f'Whisper: language {info.language} ({info.language_probability:.0%}), {len(lines)} lines', flush=True)
    except Exception as e:
        notes.append(f'Speech step failed: {e}'); print(notes[-1], flush=True)

    # 2. what is written on screen
    onscreen = []
    for f in frames[:n]:
        try: onscreen.append(ocr(f, a.ocr, tmp))
        except Exception as e:
            onscreen.append(''); 
            if not any(x.startswith('Reading step') for x in notes): notes.append(f'Reading step failed: {e}'); print(notes[-1], flush=True)
    onscreen += [''] * (n - len(onscreen))
    print(f'OCR: text found on {sum(1 for t in onscreen if t)} of {n} frames', flush=True)

    # 3. translate everything that is not English
    spoken = assign(lines, a.every, n)
    translate = None
    try:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        tok = AutoTokenizer.from_pretrained(NLLB); mdl = AutoModelForSeq2SeqLM.from_pretrained(NLLB)
        def translate(text, src, tgt='eng_Latn'):
            tok.src_lang = src
            inp = tok(text, return_tensors='pt', truncation=True, max_length=200)
            out = mdl.generate(**inp, forced_bos_token_id=tok.convert_tokens_to_ids(tgt), max_new_tokens=200, num_beams=4)
            return tok.batch_decode(out, skip_special_tokens=True)[0]
    except Exception as e:
        notes.append(f'Translation step failed: {e}'); print(notes[-1], flush=True)

    def tr(text, hint=None):
        src = hint or script_of(text)
        if not text.strip() or not translate or src in (None, 'eng_Latn'): return ''
        try: return translate(text.replace('\n', ' '), src)
        except Exception as e: return f'(could not translate: {e})'

    hint = WHISPER_TO_NLLB.get(spoken_lang or '')
    blocks = []
    for i in range(n):
        say = ' '.join(spoken[i]); read = onscreen[i]
        blocks.append({'at_seconds': round(i * a.every, 1), 'shown': (shots[i]['description'] if i < len(shots) else ''),
                       'on_screen': read, 'on_screen_english': tr(read), 'spoken': say, 'spoken_english': tr(say, hint)})
        print(f"block {i + 1}/{n} done", flush=True)

    os.makedirs(a.out, exist_ok=True)
    json.dump({'video': os.path.basename(a.video), 'spoken_language': spoken_lang, 'notes': notes, 'blocks': blocks}, open(os.path.join(a.out, f'understanding-{a.name}.json'), 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    md = [f'# Understanding: {os.path.basename(a.video)}', f'Spoken language: {spoken_lang or "not detected"}', ''] + [f'> {x}' for x in notes] + ([''] if notes else [])
    for b in blocks:
        md += [f"## {b['at_seconds']}s", f"**Shown:** {b['shown']}"] if b['shown'] else [f"## {b['at_seconds']}s"]
        if b['on_screen']: md += [f"**On screen:** {b['on_screen']}", f"  → {b['on_screen_english']}" if b['on_screen_english'] else '']
        if b['spoken']: md += [f"**Spoken:** {b['spoken']}", f"  → {b['spoken_english']}" if b['spoken_english'] else '']
        md.append('')
    open(os.path.join(a.out, f'understanding-{a.name}.md'), 'w', encoding='utf-8').write('\n'.join(md))
    print('Done.')


if __name__ == '__main__':
    main()
