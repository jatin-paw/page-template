#!/usr/bin/env python3
"""Make one video for a PAW Content Labs job, and put it in Google Drive. Started by the workflow "Make a video from a PAW job".

Nothing about the video is stored in this (public) repository: the script, pictures, logo and voice-over are fetched from PAW with the one-time token this run
was started with, kept only on the runner, and the finished video goes straight to Drive through PAW. The text of the script is never printed.

  python tools/job.py --job <id> --token <token> --paw https://your-paw-address
"""
import argparse, base64, glob, json, os, re, shutil, subprocess, sys, urllib.request, urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from speak import sentences
import subs     # the same sentence splitting the voice uses, so card boundaries line up
W = os.environ.get('JOB_DIR', 'job')
VOICES = {'gu': 'gu-IN-DhwaniNeural', 'hi': 'hi-IN-SwaraNeural', 'en': 'en-IN-NeerjaNeural'}


def post(paw, path, body, timeout=120):
    req = urllib.request.Request(paw.rstrip('/') + path, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'}, method='POST')
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r).get('data')
    except urllib.error.HTTPError as e:
        try: msg = json.load(e).get('error', {}).get('message')
        except Exception: msg = None
        raise RuntimeError(msg or f'PAW answered {e.code} for {path}')


def sh(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        raise RuntimeError(f"{os.path.basename(cmd[0])} failed: {(r.stderr or r.stdout)[-400:]}")
    return r


def language_of(job):
    lang = job.get('language') or 'auto'
    if lang != 'auto': return lang
    t = job.get('script') or ''
    if re.search('[઀-૿]', t): return 'gu'
    if re.search('[ऀ-ॿ]', t): return 'hi'
    return 'en'


def fill(text, v):
    ep = f"{int(v['episode']):02d}" if v.get('episode') else ''
    m = {'city': v.get('city') or '', 'series': v.get('series') or '', 'episode': ep, 'handle': v.get('handle') or '', 'page': v.get('page') or ''}
    return re.sub(r'\{(city|series|episode|handle|page)\}', lambda x: m[x.group(1)], text or '')


def compose(script, fmt, v):
    """The spoken script in the series format: the HOOK (first sentences), then the INTRO card text, the story, and the FOLLOW card text.
    Returns (script text, [kind of each sentence], card texts). Paragraph breaks are kept so the pauses stay natural."""
    sents = sentences(script)
    nh = max(0, min(int(fmt.get('hookSentences', 0) or 0), len(sents)))
    def para(items):                      # sentences back into paragraphs (a long pause ends one)
        out, cur = [], []
        for t, pause in items:
            cur.append(t)
            if pause >= 0.6: out.append(' '.join(cur)); cur = []
        return out + ([' '.join(cur)] if cur else [])
    parts, kinds, cards = [], [], {}
    def add(text, kind):
        sn = sentences(text)
        parts.append(text); kinds.extend([kind] * len(sn))
    if nh: add(' '.join(t for t, _ in sents[:nh]), 'hook')
    intro = fill((fmt.get('intro') or {}).get('text', ''), v) if (fmt.get('intro') or {}).get('on') else ''
    if intro.strip():
        cards['intro'] = intro
        add(' '.join(intro.split('\n')), 'intro')
    for p in para(sents[nh:]): add(p, 'story')
    outro = fill((fmt.get('outro') or {}).get('text', ''), v) if (fmt.get('outro') or {}).get('on') else ''
    if outro.strip():
        cards['outro'] = outro
        add(' '.join(outro.split('\n')), 'outro')
    return '\n\n'.join(parts), kinds, cards


def drive_id(url):
    m = re.search(r'/d/([A-Za-z0-9_-]+)', url or '') or re.search(r'[?&]id=([A-Za-z0-9_-]+)', url or '')
    return m.group(1) if m else None


def download(url, dest):
    """A Google Drive share link ("anyone with the link") or a direct https link to a file."""
    i = drive_id(url)
    target = f'https://drive.google.com/uc?export=download&confirm=t&id={i}' if i else url
    sh(['curl', '-fsSL', '--max-time', '600', '-o', dest, target])
    if os.path.getsize(dest) < 1000: raise RuntimeError('The link did not give a file. Is it shared as "anyone with the link"?')
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', dest], capture_output=True, text=True)
    if r.returncode: raise RuntimeError('The link did not give a readable audio or video file. Is it shared as "anyone with the link"?')


def from_folder(url):
    """The pictures of a Google Drive folder shared as "anyone with the link", in file-name order, shrunk to 1080 px and numbered into refs/."""
    raw = f'{W}/folder'; shutil.rmtree(raw, ignore_errors=True)
    r = subprocess.run(['gdown', '--folder', url, '-O', raw, '--remaining-ok', '--quiet'], capture_output=True, text=True, timeout=900)
    files = sorted(f for ext in ('jpg', 'jpeg', 'png', 'webp') for f in glob.glob(f'{raw}/**/*.{ext}', recursive=True) + glob.glob(f'{raw}/**/*.{ext.upper()}', recursive=True))
    if not files:
        raise RuntimeError('Could not read any pictures from the Drive folder. Share it as "anyone with the link" and check it holds JPG, PNG or WebP files.')
    n = 0
    for f in sorted(set(files), key=lambda x: os.path.basename(x).lower())[:30]:
        n += 1
        sh(['ffmpeg', '-v', 'error', '-y', '-i', f, '-vf', 'scale=1080:1080:force_original_aspect_ratio=decrease', '-frames:v', '1', f'{W}/refs/{n:02d}.jpg'])
    shutil.rmtree(raw, ignore_errors=True)
    return n


def data_url_to_file(u, dest):
    m = re.match(r'data:image/(jpeg|png|webp);base64,(.+)$', u or '')
    if not m: return False
    open(dest, 'wb').write(base64.b64decode(m.group(2))); return True


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--job', required=True); ap.add_argument('--token', required=True); ap.add_argument('--paw', required=True)
    a = ap.parse_args()
    shutil.rmtree(W, ignore_errors=True); os.makedirs(f'{W}/refs'); os.makedirs(f'{W}/out')
    try:
        c = post(a.paw, '/api/labs/runner/claim', {'job_id': a.job, 'token': a.token})
        job, page, env = c['job'], c['page'], c['environment']
        pal = env.get('palette', {}); fmt = env.get('format') or {}; lang = language_of(job); opts = job.get('options') or {}
        print(f"Job claimed: kind={job['kind']}, language={lang}, images={len(job.get('ref_images') or [])}")

        # pictures: the team's own images, in order (and a logo)
        n = 0
        for i, u in enumerate(job.get('ref_images') or []):
            if data_url_to_file(u, f'{W}/refs/{i + 1:02d}.jpg'): n += 1
        logo = f'{W}/logo.png' if data_url_to_file(page.get('logo') or '', f'{W}/logo.png') else None
        if n == 0 and job.get('images_folder_url'):
            n = from_folder(job['images_folder_url'])
            print(f'Pictures from the Drive folder: {n}.')
        if n == 0 and job.get('ref_video_url'):
            download(job['ref_video_url'], f'{W}/refvideo.mp4')
            sh(['ffmpeg', '-v', 'error', '-y', '-i', f'{W}/refvideo.mp4', '-vf', 'fps=1/6,scale=1080:-2', '-frames:v', '8', f'{W}/refs/%02d.jpg']); n = len(glob.glob(f'{W}/refs/*.jpg'))
            print(f'No reference images given: used {n} frames of the reference video.')
        if n == 0: raise RuntimeError('This job has no pictures. Add reference images (or a reference video link) so the video has something to show.')

        # the voice: the team's own recording (Whisper reads it), or the script spoken
        name = 'job'
        if job['kind'] == 'voiceover':
            download(job['voiceover_url'], f'{W}/voice_in')
            sh([sys.executable, f'{HERE}/transcribe.py', f'{W}/voice_in', '--lang', lang if lang in ('hi', 'gu', 'en') else 'auto', '--out', f'{W}/out'])
            os.rename(f'{W}/out/voice_in.json', f'{W}/out/job.json'); voice_file = f'{W}/voice_in'
        else:
            script = (job.get('script') or '').strip()
            if len(script) < 20: raise RuntimeError('The job has no approved script.')
            voice = job.get('voice') or VOICES.get(lang, VOICES['en'])
            vals = {'city': page.get('city'), 'series': page.get('series_name'), 'episode': job.get('episode'), 'handle': page.get('follow_handle'), 'page': page.get('name')}
            text, kinds, cards = compose(script, fmt, vals)
            open(f'{W}/script.txt', 'w', encoding='utf-8').write(f'#voice: {voice}\n{text}\n')
            sh([sys.executable, f'{HERE}/speak.py', f'{W}/script.txt', '--engine', job.get('engine') or 'edge', '--out', f'{W}/out'])
            m = json.load(open(f'{W}/out/script.json'))
            for sent, kd in zip(m['sentences'], kinds): sent['kind'] = kd       # which sentences belong to the intro / follow card
            json.dump(m, open(f'{W}/out/job.json', 'w', encoding='utf-8'), ensure_ascii=False)
            json.dump(cards, open(f'{W}/cards.json', 'w', encoding='utf-8'), ensure_ascii=False)
            voice_file = f'{W}/out/script.wav'
        print('Voice ready.')

        cmd = [sys.executable, f'{HERE}/render.py', '--voice', voice_file, '--manifest', f'{W}/out/job.json', '--images', f'{W}/refs', '--out', f'{W}/out/video.mp4', '--size', job.get('size') or '1080x1920',
               '--accent', pal.get('accent', ''), '--panel', pal.get('panel', ''), '--text', pal.get('text', ''), '--highlight', pal.get('highlight', ''),
               '--card', pal.get('card', ''), '--card-text', pal.get('cardText', ''), '--cap-size', (fmt.get('caption') or {}).get('size', 'medium')]
        if os.path.exists(f'{W}/cards.json'): cmd += ['--cards', f'{W}/cards.json']
        if opts.get('subtitles') == 'off': cmd += ['--captions', 'off']
        if (fmt.get('badge') or {}).get('on'):
            badge = fill(fmt['badge'].get('text', ''), {'episode': job.get('episode')})
            if badge.strip() and '{' not in badge and job.get('episode'): cmd += ['--badge', badge]
        if logo: cmd += ['--logo', logo]
        else: cmd += ['--brand', page.get('name', '')]
        sh(cmd)
        size = os.path.getsize(f'{W}/out/video.mp4'); print(f'Video made ({size / 1e6:.1f} MB). Uploading to Drive.')

        outputs = [(f'{W}/out/video.mp4', 'video.mp4', 'video/mp4')]
        if opts.get('srt'):                                   # the subtitles also as a file (.srt), timed like the video
            open(f'{W}/out/video.srt', 'w', encoding='utf-8').write(subs.srt(subs.lines_from_manifest(json.load(open(f'{W}/out/job.json', encoding='utf-8')))))
            outputs.append((f'{W}/out/video.srt', 'subtitles.srt', 'application/x-subrip'))
        sent = []
        for path, name, mime in outputs:
            up = post(a.paw, '/api/labs/runner/upload', {'job_id': a.job, 'token': a.token, 'size': os.path.getsize(path), 'name': name, 'mime': mime})
            req = urllib.request.Request(up['uploadUrl'], data=open(path, 'rb').read(), headers={'Content-Type': mime}, method='PUT')
            with urllib.request.urlopen(req, timeout=600) as r: fid = json.load(r).get('id')
            if not fid: raise RuntimeError('Google Drive did not return the file.')
            sent.append({'id': fid, 'name': name})
        post(a.paw, '/api/labs/runner/finish', {'job_id': a.job, 'token': a.token, 'ok': True, 'files': sent})
        print('Done: saved to Drive.')
    except Exception as e:
        msg = str(e)[:280]
        print('FAILED:', msg, file=sys.stderr)
        try: post(a.paw, '/api/labs/runner/finish', {'job_id': a.job, 'token': a.token, 'ok': False, 'error': msg})
        except Exception as e2: print('Could not report the failure:', e2, file=sys.stderr)
        sys.exit(1)
    finally:
        shutil.rmtree(W, ignore_errors=True)       # nothing about the video stays on the runner


if __name__ == '__main__':
    main()
