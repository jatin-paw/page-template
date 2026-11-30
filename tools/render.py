#!/usr/bin/env python3
"""Make the video: reference images moving gently (slow zoom), the voice underneath, captions on every sentence.
Nothing is invented: only the images the team supplied are shown, in order.

  python tools/render.py --voice out/x.wav --manifest out/x.json --images refs/ --out out/x.mp4 [--size 1080x1920]
Needs ffmpeg and the DejaVu fonts (both on GitHub's ubuntu runners). Standard library only."""
import argparse, glob, json, os, subprocess, tempfile, textwrap

FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
# Gujarati and Devanagari (Hindi) need fonts that have those letters; the workflow installs fonts-noto-core.
SCRIPTS = [('Gujarati', 0x0A80, 0x0AFF), ('Devanagari', 0x0900, 0x097F)]


def font_for(text):
    for name, lo, hi in SCRIPTS:
        if any(lo <= ord(c) <= hi for c in text):
            for f in glob.glob(f'/usr/share/fonts/**/NotoSans{name}-Bold.ttf', recursive=True) + glob.glob(f'/usr/share/fonts/**/NotoSans{name}[[]*.ttf', recursive=True):
                return f
            raise SystemExit(f'Captions contain {name} text but no Noto Sans {name} font is installed (apt install fonts-noto-core).')
    return FONT
FPS = 30


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit('ffmpeg failed:\n' + r.stderr[-1500:])


def clip(image, text, seconds, w, h, zoom_in, tmp, i, brand):
    frames = max(1, round(seconds * FPS))
    lines = textwrap.wrap(text, 26 if w < h else 46)
    caps = []
    for k, line in enumerate(lines):                    # one drawtext per line: a newline inside shaped Indic text can print as an empty box
        f = os.path.join(tmp, f'cap{i}_{k}.txt'); open(f, 'w', encoding='utf-8').write(line); caps.append(f)
    fs = h * 0.034; lh = fs * 1.4; top = h - h * 0.30 + (h * 0.30 - len(lines) * lh) / 2
    z = f"min(1.0+0.12*on/{frames},1.12)" if zoom_in else f"max(1.12-0.12*on/{frames},1.0)"
    big = f'{w * 2}:{h * 2}'
    vf = (f"scale={big}:force_original_aspect_ratio=increase,crop={big},"
          f"zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={w}x{h}:fps={FPS},"
          f"drawbox=x=0:y=ih-ih*0.30:w=iw:h=ih*0.30:color=black@0.55:t=fill,"
          f"drawbox=x=iw*0.06:y=ih-ih*0.30:w=iw*0.012:h=ih*0.30:color=0xC81E3C:t=fill")
    for k, f in enumerate(caps):
        vf += (f",drawtext=fontfile={font_for(text)}:text_shaping=1:textfile={f}:fontcolor=white:fontsize={fs:.1f}:x=w*0.10:y={top + k * lh:.1f}")
    if brand:
        vf += f",drawtext=fontfile={FONT}:text='{brand}':fontcolor=0xFFFFFF@0.85:fontsize=h*0.022:x=w*0.06:y=h*0.04"
    out = os.path.join(tmp, f'c{i}.mp4')
    run(['ffmpeg', '-y', '-loop', '1', '-i', image, '-vf', vf, '-t', f'{seconds:.3f}', '-r', str(FPS), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'veryfast', out])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--voice', required=True); ap.add_argument('--manifest', required=True); ap.add_argument('--images', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--size', default='1080x1920'); ap.add_argument('--brand', default='')
    a = ap.parse_args()
    w, h = (int(x) for x in a.size.split('x'))
    m = json.load(open(a.manifest))
    imgs = sorted(f for ext in ('jpg', 'jpeg', 'png', 'webp') for f in glob.glob(os.path.join(a.images, f'*.{ext}')))
    if not imgs:
        raise SystemExit('No reference images found in ' + a.images)
    with tempfile.TemporaryDirectory() as tmp:
        clips, sents = [], m['sentences']
        for i, s in enumerate(sents):
            sec = s['seconds'] + s['pause'] + (m.get('lead', 0) if i == 0 else 0) + (m.get('tail', 0) if i == len(sents) - 1 else 0)
            clips.append(clip(imgs[i * len(imgs) // len(sents)], s['text'], sec, w, h, i % 2 == 0, tmp, i, a.brand))
        lst = os.path.join(tmp, 'list.txt'); open(lst, 'w').write(''.join(f"file '{c}'\n" for c in clips))
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        run(['ffmpeg', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-i', a.voice, '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', a.out])
    print('video ->', a.out)


if __name__ == '__main__':
    main()
