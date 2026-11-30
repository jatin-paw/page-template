#!/usr/bin/env python3
"""Cut short 9:16 clips from a long video or trailer, with burned-in subtitles. Started by the workflow "Cut clips from a PAW job".

  video -> ffmpeg (length, shot changes) + Whisper (speech with times)
        -> candidate clips that start and end on sentence boundaries (never mid-sentence)
        -> Qwen picks the best ones BY NUMBER and writes a title and hook for each (it never invents times)
        -> ffmpeg cuts each pick to 9:16 (blurred background, the whole frame visible), subtitles burned in, loudness levelled
        -> every clip (and optionally its .srt) goes to Google Drive through PAW.

If the model is unavailable or answers badly, a plain scoring rule picks instead, so a run always finishes.
Local try-out without PAW:  python tools/clip.py --source clip.mp4 --local out_clips [--lines-json lines.json] [--no-llm]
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
            chosen.append({**c, 'title': (p.get('title') if isinstance(p, dict) else '') or '', 'hook': (p.get('hook') if isinstance(p, dict) else '') or ''})
        if len(chosen) >= count: return chosen
    for c in sorted(cands, key=lambda x: -x['score']):
        if len(chosen) >= count: break
        if all(overlap(c, k) <= 0.2 for k in chosen) and c['id'] not in [x['id'] for x in chosen]: chosen.append({**c, 'title': '', 'hook': c['text'][:60]})
    return chosen


def ask_model(cands, count, lang):
    """Qwen picks by number. Raises if the model is not available (the caller then falls back)."""
    from huggingface_hub import hf_hub_download
    from llama_cpp import Llama
    llm = Llama(model_path=hf_hub_download(REPO, FILE), n_ctx=6144, n_threads=os.cpu_count() or 4, verbose=False)
    listing = '\n'.join(f"[{c['id']}] ({c['end'] - c['start']:.0f}s) {c['text'][:380]}" for c in cands)
    system = ('You are a short-form video editor. From numbered candidate clips of a long video, pick the best ones to post as Instagram Reels: '
              'the strongest hook in the first line, a complete thought, something people would share. Choose different parts of the video. '
              'Reply with JSON only: {"picks":[{"id":1,"title":"short file-safe title in English","hook":"the first line viewers hear"}]}. Best first.')
    schema = {'type': 'object', 'required': ['picks'], 'properties': {'picks': {'type': 'array', 'items': {'type': 'object', 'required': ['id', 'title', 'hook'],
              'properties': {'id': {'type': 'integer'}, 'title': {'type': 'string'}, 'hook': {'type': 'string'}}}}}}
    out = llm.create_chat_completion(messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': f'Language of the video: {lang}. Pick the {count} best.\n\n{listing} /no_think'}],
                                     response_format={'type': 'json_object', 'schema': schema}, max_tokens=700, temperature=0.3)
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


def transcribe(src, lang, model):
    sys.path.insert(0, HERE)
    from transcribe import load_audio, split_words
    from faster_whisper import WhisperModel
    wav = f'{W}/a.wav'; sh(['ffmpeg', '-v', 'error', '-y', '-i', src, '-vn', '-ac', '1', '-ar', '16000', wav])
    segs, info = WhisperModel(model, device='cpu', compute_type='int8').transcribe(load_audio(wav), language=None if lang == 'auto' else lang, vad_filter=True, beam_size=5, condition_on_previous_text=False, word_timestamps=True)
    words = [(w.start, w.end, w.word) for s in segs for w in (s.words or [])]
    return [(s, e, t.replace('�', '')) for s, e, t in split_words(words, max_chars=90)], info.language


def shot_changes(src):
    r = subprocess.run(['ffmpeg', '-i', src, '-vf', "select='gt(scene,0.3)',showinfo", '-an', '-f', 'null', '-'], capture_output=True, text=True)
    return [float(x) for x in re.findall(r'pts_time:([0-9.]+)', r.stderr)]


def render(src, a, b, lines, style, out, fontsdir):
    """9:16, blurred background with the whole frame in front, subtitles burned in (or none), loudness levelled."""
    sub = ''
    if style != 'off' and lines:
        open(f'{W}/sub.ass', 'w', encoding='utf-8').write(subs.ass(subs.clip_lines(lines, a, b), style='box' if style == 'box' else 'classic'))
        sub = f",subtitles={W}/sub.ass" + (f":fontsdir={fontsdir}" if fontsdir else '')
    vf = f"split[a][b];[a]scale=-2:1920,crop=1080:1920,boxblur=24:2[bg];[b]scale=1080:-2[fg];[bg][fg]overlay=0:(H-h)/2,setsar=1{sub}"
    sh(['ffmpeg', '-y', '-ss', f'{a:.2f}', '-to', f'{b:.2f}', '-i', src, '-filter_complex', vf, '-af', 'afade=t=in:d=0.1,loudnorm=I=-14:TP=-1.5',
        '-c:v', 'libx264', '-crf', '20', '-preset', 'fast', '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', out])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--job'); ap.add_argument('--token'); ap.add_argument('--paw')
    ap.add_argument('--source'); ap.add_argument('--local', help='folder: write the clips here instead of sending them to PAW')
    ap.add_argument('--lines-json'); ap.add_argument('--no-llm', action='store_true'); ap.add_argument('--count', type=int, default=5); ap.add_argument('--min', type=int, default=20); ap.add_argument('--max', type=int, default=45)
    ap.add_argument('--style', default='classic'); ap.add_argument('--srt', action='store_true'); ap.add_argument('--lang', default='auto'); ap.add_argument('--whisper', default=os.environ.get('WHISPER_MODEL', 'large-v3'))
    ap.add_argument('--fontsdir', default=os.environ.get('FONTS_DIR', ''))
    a = ap.parse_args()
    shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
    files, title = [], 'clip'
    try:
        if a.local:
            src, cfg = a.source, dict(count=a.count, mn=a.min, mx=a.max, style=a.style, srt=a.srt, lang=a.lang); os.makedirs(a.local, exist_ok=True)
            dur = float(sh(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', src]).stdout)
        else:
            c = post(a.paw, '/api/labs/runner/claim', {'job_id': a.job, 'token': a.token}); job = c['job']; o = job.get('options') or {}
            title = job.get('title') or 'clip'
            cfg = dict(count=o.get('clipCount', 5), mn=o.get('clipMin', 20), mx=o.get('clipMax', 45), style=o.get('subtitles', 'classic'), srt=bool(o.get('srt')), lang=job.get('language') or 'auto')
            src = f'{W}/source.mp4'; dur = download(job['ref_video_url'], src)
        P = (lambda m: progress(a.paw, a.job, a.token, m)) if not a.local else (lambda m: print(m, flush=True))
        P(f"Video downloaded: {dur:.0f}s. Cutting {cfg['count']} clips of {cfg['mn']}-{cfg['mx']}s")
        if a.lines_json: lines, lang = [tuple(x) for x in json.load(open(a.lines_json, encoding='utf-8'))], cfg['lang']
        else: lines, lang = transcribe(src, cfg['lang'], a.whisper)
        P(f'Speech read: {len(lines)} lines ({lang})')
        if not lines: raise RuntimeError('No speech was found in the video, so there is nothing to build clips around.')
        cands = candidates(lines, shot_changes(src), dur, cfg['mn'], cfg['mx'])
        if not cands: raise RuntimeError(f"No part of the video fits clips of {cfg['mn']}-{cfg['mx']} seconds that start and end on a sentence.")
        picks = None
        if not a.no_llm:
            try: picks = ask_model(cands, cfg['count'], lang); P('Qwen chose the clips')
            except Exception as e: P(f'Model not used ({str(e)[:100]}); picking by score')
        chosen = choose(cands, cfg['count'], picks)
        for n, c in enumerate(chosen, 1):
            name = f"{n:02d}_{re.sub(r'[^A-Za-z0-9]+', '_', c['title'] or title)[:40].strip('_') or 'clip'}"
            out = (os.path.join(a.local, name + '.mp4') if a.local else f'{W}/{name}.mp4')
            render(src, c['start'], c['end'], lines, cfg['style'], out, a.fontsdir)
            files.append((out, name + '.mp4', 'video/mp4'))
            if cfg['srt']:
                sp = out[:-4] + '.srt'; open(sp, 'w', encoding='utf-8').write(subs.srt(subs.clip_lines(lines, c['start'], c['end']))); files.append((sp, name + '.srt', 'application/x-subrip'))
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
