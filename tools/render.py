#!/usr/bin/env python3
"""Make the video: reference images moving gently (slow zoom), the voice underneath, captions on every sentence.
Nothing is invented: only the images the team supplied are shown, in order.

  python tools/render.py --voice out/x.wav --manifest out/x.json --images refs/ --out out/x.mp4 [--size 1080x1920]
Needs ffmpeg and the DejaVu fonts (both on GitHub's ubuntu runners). Standard library only."""
import argparse, glob, json, os, subprocess, tempfile

FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
# Gujarati and Devanagari (Hindi) need fonts that have those letters; the workflow installs fonts-noto-core.
SCRIPTS = [('Gujarati', 0x0A80, 0x0AFF), ('Devanagari', 0x0900, 0x097F)]
FPS = 30


def font_for(text):
    dirs = [d for d in (os.environ.get('FONT_DIR'), '/usr/share/fonts') if d]
    for name, lo, hi in SCRIPTS:
        if any(lo <= ord(c) <= hi for c in text):
            for d in dirs:
                for f in glob.glob(f'{d}/**/NotoSans{name}-Bold.ttf', recursive=True):
                    return f
            raise SystemExit(f'Captions contain {name} text but no Noto Sans {name} font is installed (apt install fonts-noto-core).')
    return FONT


def load_font(path, size):
    """Pillow with the RAQM layout engine shapes Indic letters correctly (ffmpeg's drawtext puts the short-i vowel sign in the wrong place)."""
    from PIL import ImageFont, features
    if not features.check('raqm'):
        raise SystemExit('Pillow was built without raqm (text shaping). pip install -U pillow and apt install libfribidi0.')
    f = ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.RAQM)
    try:                                    # a variable font (one file, many weights): ask for bold
        f.set_variation_by_axes([min(max(700, ax['minimum']), ax['maximum']) if str(ax['name']).lower().find('weight') >= 0 else ax['default'] for ax in f.get_variation_axes()])
    except (OSError, AttributeError, KeyError):
        pass
    return f


def wrap(text, font, max_px):
    lines, cur = [], ''
    for word in text.split():
        trial = (cur + ' ' + word).strip()
        if cur and font.getlength(trial) > max_px:
            lines.append(cur); cur = word
        else:
            cur = trial
    return lines + ([cur] if cur else [])


def caption_png(text, w, h, path, color=(255, 255, 255, 255)):
    """The caption as a transparent picture the size of the bottom panel."""
    from PIL import Image, ImageDraw
    panel_h = int(h * 0.30); fs = int(h * 0.034); lh = int(fs * 1.5)
    font = load_font(font_for(text), fs)
    lines = wrap(text, font, w * 0.80)
    img = Image.new('RGBA', (w, panel_h), (0, 0, 0, 0)); d = ImageDraw.Draw(img)
    y = (panel_h - len(lines) * lh) / 2
    for line in lines:
        d.text((w * 0.10, y), line, font=font, fill=color); y += lh
    img.save(path)


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit('ffmpeg failed:\n' + r.stderr[-1500:])


def hexc(v, fb):
    v = (v or '').strip().lstrip('#')
    return v.upper() if len(v) == 6 and all(c in '0123456789abcdefABCDEF' for c in v) else fb


def clip(image, text, seconds, w, h, zoom_in, tmp, i, brand, st=None):
    st = st or {}
    accent, panel, txt = hexc(st.get('accent'), 'C81E3C'), hexc(st.get('panel'), '000000'), hexc(st.get('text'), 'FFFFFF')
    frames = max(1, round(seconds * FPS))
    cap = os.path.join(tmp, f'cap{i}.png'); caption_png(text, w, h, cap, tuple(int(txt[k:k + 2], 16) for k in (0, 2, 4)) + (255,))
    z = f"min(1.0+0.12*on/{frames},1.12)" if zoom_in else f"max(1.12-0.12*on/{frames},1.0)"
    big = f'{w * 2}:{h * 2}'
    chain = (f"[0:v]scale={big}:force_original_aspect_ratio=increase,crop={big},"
             f"zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={w}x{h}:fps={FPS},"
             f"drawbox=x=0:y=ih-ih*0.30:w=iw:h=ih*0.30:color=0x{panel}@0.72:t=fill,"
             f"drawbox=x=iw*0.06:y=ih-ih*0.30:w=iw*0.012:h=ih*0.30:color=0x{accent}:t=fill")
    logo = st.get('logo')
    if brand and not logo:
        chain += f",drawtext=fontfile={FONT}:text='{brand}':fontcolor=0xFFFFFF@0.85:fontsize=h*0.022:x=w*0.06:y=h*0.04"
    chain += f"[bg];[bg][1:v]overlay=0:{h - int(h * 0.30)}:shortest=1[b2];"
    chain += (f"[2:v]scale={int(w * 0.17)}:-1[lg];[b2][lg]overlay={int(w * 0.05)}:{int(h * 0.035)}:shortest=1,format=yuv420p[v]" if logo else "[b2]format=yuv420p[v]")
    out = os.path.join(tmp, f'c{i}.mp4')
    run(['ffmpeg', '-y', '-loop', '1', '-i', image, '-loop', '1', '-i', cap] + (['-loop', '1', '-i', logo] if logo else []) +
        ['-filter_complex', chain, '-map', '[v]', '-t', f'{seconds:.3f}', '-r', str(FPS), '-c:v', 'libx264', '-preset', 'veryfast', out])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--voice', required=True); ap.add_argument('--manifest', required=True); ap.add_argument('--images', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--size', default='1080x1920'); ap.add_argument('--brand', default='')
    ap.add_argument('--accent', default=''); ap.add_argument('--panel', default=''); ap.add_argument('--text', default=''); ap.add_argument('--logo', default='')
    a = ap.parse_args()
    w, h = (int(x) for x in a.size.split('x'))
    m = json.load(open(a.manifest))
    st = {'accent': a.accent, 'panel': a.panel, 'text': a.text, 'logo': a.logo or None}
    imgs = sorted(f for ext in ('jpg', 'jpeg', 'png', 'webp') for f in glob.glob(os.path.join(a.images, f'*.{ext}')))
    if not imgs:
        raise SystemExit('No reference images found in ' + a.images)
    with tempfile.TemporaryDirectory() as tmp:
        clips, sents = [], m['sentences']
        for i, s in enumerate(sents):
            sec = s['seconds'] + s['pause'] + (m.get('lead', 0) if i == 0 else 0) + (m.get('tail', 0) if i == len(sents) - 1 else 0)
            clips.append(clip(imgs[i * len(imgs) // len(sents)], s['text'], sec, w, h, i % 2 == 0, tmp, i, a.brand, st))
        lst = os.path.join(tmp, 'list.txt'); open(lst, 'w').write(''.join(f"file '{c}'\n" for c in clips))
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        run(['ffmpeg', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-i', a.voice, '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', a.out])
    print('video ->', a.out)


if __name__ == '__main__':
    main()
