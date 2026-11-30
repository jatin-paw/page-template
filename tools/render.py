#!/usr/bin/env python3
"""Make the video: pictures and clips the team supplied, scene by scene, the voice underneath, a caption on every sentence.
Nothing is invented: only what the team supplied is shown. A scene is a picture (moving gently), a piece of a clip (cut, faster or slower), or a card.

  python tools/render.py --voice out/x.wav --scenes build.json --out out/x.mp4 [--size 1080x1920]        (scenes: see scenes.build_list)
  python tools/render.py --voice out/x.wav --manifest out/x.json --images refs/ --out out/x.mp4          (pictures only, shown in order)
Needs ffmpeg, Pillow and the Noto/DejaVu fonts (all on GitHub's ubuntu runners once the workflow's install step has run)."""
import argparse, glob, json, os, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scenes as sc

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


def hexrgb(v, fb):
    v = (v or '').strip().lstrip('#')
    v = v if len(v) == 6 and all(c in '0123456789abcdefABCDEF' for c in v) else fb
    return tuple(int(v[k:k + 2], 16) for k in (0, 2, 4))


def words_of(text):
    """[(word, highlighted)]: *starred* words are highlighted; the stars themselves are never shown."""
    out = []
    for i, seg in enumerate(text.replace('\n', ' \n ').split('*')):
        for w in seg.split(' '):
            if w: out.append((w, i % 2 == 1))
    return out


def wrap_words(words, font, max_px):
    lines, cur, width = [], [], 0.0
    space = font.getlength(' ')
    for w, hl in words:
        if w == '\n':
            lines.append(cur); cur, width = [], 0.0; continue
        wl = font.getlength(w)
        if cur and width + space + wl > max_px:
            lines.append(cur); cur, width = [], 0.0
        width += (space if cur else 0) + wl; cur.append((w, hl))
    return lines + ([cur] if cur else [])


def draw_line(d, x, y, line, font, fill, hl_fill):
    sp = font.getlength(' ')
    for w, hl in line:
        d.text((x, y), w, font=font, fill=hl_fill if hl else fill); x += font.getlength(w) + sp


def caption_png(text, w, h, path, st):
    """The caption as a transparent picture the size of the bottom panel. Large captions are taller and bigger; *starred* words take the highlight colour."""
    from PIL import Image, ImageDraw
    large = st.get('cap_size') == 'large'
    panel_h = int(h * (0.36 if large else 0.30)); fs = int(h * (0.047 if large else 0.034)); lh = int(fs * 1.45)
    plain = text.replace('*', '')
    font = load_font(font_for(plain), fs)
    lines = wrap_words(words_of(text), font, w * 0.82)
    img = Image.new('RGBA', (w, panel_h), (0, 0, 0, 0)); d = ImageDraw.Draw(img)
    fill = hexrgb(st.get('text'), 'FFFFFF') + (255,); hl = hexrgb(st.get('highlight'), 'FFD400') + (255,)
    y = (panel_h - len(lines) * lh) / 2
    for line in lines:
        draw_line(d, w * 0.09, y, line, font, fill, hl); y += lh
    img.save(path); return panel_h


def card_png(text, w, h, path, st):
    """A full-screen card (the intro or the follow card): paper-coloured, soft vignette, the first line in the text colour and the rest in the accent colour, centred."""
    from PIL import Image, ImageDraw, ImageFilter
    bg = hexrgb(st.get('card'), 'F3E7CF'); ink = hexrgb(st.get('card_text'), '3B2A1A'); acc = hexrgb(st.get('accent'), 'C81E3C')
    img = Image.new('RGB', (w, h), bg)
    v = Image.new('L', (w, h), 0); ImageDraw.Draw(v).ellipse([-w * 0.25, -h * 0.12, w * 1.25, h * 1.12], fill=255); v = v.filter(ImageFilter.GaussianBlur(w * 0.18))
    dark = Image.new('RGB', (w, h), tuple(int(c * 0.78) for c in bg)); img = Image.composite(img, dark, v)
    d = ImageDraw.Draw(img)
    rows = [r.strip() for r in text.split('\n') if r.strip()]
    fs = int(h * 0.040); lh = int(fs * 1.6); font = load_font(font_for(text), fs)
    flat = []
    for i, r in enumerate(rows):
        for ln in wrap_words(words_of(r), font, w * 0.80): flat.append((ln, i))
    y = (h - len(flat) * lh) / 2
    for ln, i in flat:
        t = ' '.join(x for x, _ in ln); tw = font.getlength(t)
        d.text(((w - tw) / 2, y), t, font=font, fill=ink if i == 0 else acc); y += lh
    img.save(path)


def badge_png(text, h, path, st):
    from PIL import Image, ImageDraw
    fs = int(h * 0.026); font = load_font(FONT, fs)
    tw = int(font.getlength(text)); padx, pady = int(fs * 0.9), int(fs * 0.55)
    img = Image.new('RGBA', (tw + 2 * padx, fs + 2 * pady), (0, 0, 0, 0)); d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, img.width - 1, img.height - 1], radius=img.height // 2, fill=hexrgb(st.get('accent'), 'C81E3C') + (255,))
    d.text((padx, pady - fs * 0.08), text, font=font, fill=hexrgb(st.get('badge_text'), 'FFFFFF') + (255,)); img.save(path)


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit('ffmpeg failed:\n' + r.stderr[-1500:])


def zoom_expr(zoom, frames):
    """A slow push-in or pull-out of 12 percent over the scene, or none."""
    if zoom == 'in':  return f"min(1.0+0.12*on/{frames},1.12)"
    if zoom == 'out': return f"max(1.12-0.12*on/{frames},1.0)"
    return '1.0'


def cut_short_footage(src, seconds, w, h, tmp, i):
    """Footage shorter than its scene is cut at the trim point at the right speed, then looped FROM THAT POINT. (ffmpeg's own loop goes back to the start of the
    file, which would show the part the team trimmed away.) Returns the path of the cut piece."""
    seg = os.path.join(tmp, f'seg{i}.mp4')
    avail = max(0.2, (src.get('duration') or 0) - src['start'])
    run(['ffmpeg', '-y', '-ss', f"{src['start']:.3f}", '-t', f'{avail:.3f}', '-i', src['path'], '-an', '-vf',
         f"setpts=PTS/{src['speed']:.4f},fps={FPS},scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1", '-c:v', 'libx264', '-crf', '16', '-preset', 'veryfast', seg])
    return seg


def base_chain(src, seconds, w, h, tmp, i, frames):
    """(ffmpeg input options, the start of the filter chain up to the picture that the panel, caption, logo and badge are laid on)."""
    z = zoom_expr(src.get('zoom'), frames)
    if src['type'] != 'video':
        big = f'{w * 2}:{h * 2}'
        return ['-loop', '1', '-i', src['path']], f"[0:v]scale={big}:force_original_aspect_ratio=increase,crop={big},zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={w}x{h}:fps={FPS}"
    speed = src.get('speed', 1.0)
    need = seconds * speed                                  # seconds of the clip this scene uses
    dur = src.get('duration')
    if dur and need > (dur - src['start']) + 0.05:          # the clip runs out inside the scene: loop it from the trim point
        seg = cut_short_footage(src, seconds, w, h, tmp, i)
        inputs, pre = ['-stream_loop', '-1', '-i', seg], 'null'
    else:
        inputs = ['-ss', f"{src['start']:.3f}", '-i', src['path']]
        pre = f"setpts=PTS/{speed:.4f},fps={FPS},scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1"
    if src.get('zoom') in ('in', 'out'):                    # a gentle push on footage too: scale up first so the move stays smooth
        big = f'{w * 3 // 2 // 2 * 2}:{h * 3 // 2 // 2 * 2}'
        pre += f",scale={big}:force_original_aspect_ratio=increase,crop={big},zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={w}x{h}:fps={FPS}"
    return inputs, f'[0:v]{pre}'


def clip(src, text, seconds, w, h, tmp, i, st):
    """One scene: the picture or footage underneath, then (unless it is a card) the caption panel and caption, the logo and the episode badge.
    src = {type: image|video, path, zoom: in|out|none, start, speed, duration}"""
    frames = max(1, round(seconds * FPS))
    accent, panel = (st.get('accent') or 'C81E3C').lstrip('#').upper(), (st.get('panel') or '000000').lstrip('#').upper()
    inputs, chain = base_chain(src, seconds, w, h, tmp, i, frames)
    cur, k = 'bg', 1
    panel_h = 0
    if text:
        cap = os.path.join(tmp, f'cap{i}.png'); panel_h = caption_png(text, w, h, cap, st)
        chain += f",drawbox=x=0:y=ih-{panel_h}:w=iw:h={panel_h}:color=0x{panel}@0.72:t=fill,drawbox=x=iw*0.05:y=ih-{panel_h}:w=iw*0.012:h={panel_h}:color=0x{accent}:t=fill"
    chain += '[bg];'
    if text:
        inputs += ['-loop', '1', '-i', cap]; chain += f"[{cur}][{k}:v]overlay=0:{h - panel_h}:shortest=1[o{k}];"; cur = f'o{k}'; k += 1
    if st.get('logo') and not st.get('nologo'):
        inputs += ['-loop', '1', '-i', st['logo']]; chain += f"[{k}:v]scale={int(w * 0.17)}:-1[lg];[{cur}][lg]overlay={int(w * 0.05)}:{int(h * 0.035)}:shortest=1[o{k}];"; cur = f'o{k}'; k += 1
    if st.get('badge'):
        b = os.path.join(tmp, 'badge.png')
        if not os.path.exists(b): badge_png(st['badge'], h, b, st)
        inputs += ['-loop', '1', '-i', b]; chain += f"[{cur}][{k}:v]overlay=W-w-{int(w * 0.05)}:{int(h * 0.04)}:shortest=1[o{k}];"; cur = f'o{k}'; k += 1
    chain += f"[{cur}]format=yuv420p[v]"
    out = os.path.join(tmp, f'c{i}.mp4')
    run(['ffmpeg', '-y'] + inputs + ['-filter_complex', chain, '-map', '[v]', '-t', f'{seconds:.3f}', '-r', str(FPS), '-c:v', 'libx264', '-preset', 'veryfast', out])
    return out


def scenes_from_pictures(m, cards, images):
    """The older way in: the voice manifest and a folder of pictures -> scenes with the pictures shown in order."""
    pool = [{'id': f'm{n}', 'name': os.path.basename(p), 'type': 'image', 'path': p, 'duration': None} for n, p in enumerate(images, 1)]
    scenes = sc.auto_assign(sc.scene_list(m, cards), pool)
    return sc.build_list(scenes, {p['id']: p for p in pool}, cards)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--voice', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--scenes', default='', help='JSON file from scenes.build_list: [{type: image|video|card, ...}]')
    ap.add_argument('--manifest', default=''); ap.add_argument('--images', default='')
    ap.add_argument('--size', default='1080x1920'); ap.add_argument('--brand', default='')
    ap.add_argument('--accent', default=''); ap.add_argument('--panel', default=''); ap.add_argument('--text', default=''); ap.add_argument('--logo', default='')
    ap.add_argument('--highlight', default=''); ap.add_argument('--card', default=''); ap.add_argument('--card-text', default=''); ap.add_argument('--cap-size', default='medium')
    ap.add_argument('--captions', default='bar', help='bar (default) or off'); ap.add_argument('--badge', default=''); ap.add_argument('--cards', default='', help='JSON file: {"intro": "...", "outro": "..."} (the text of the cards)')
    ap.add_argument('--ass', default='', help='burn these subtitles (an .ass file) into the finished video'); ap.add_argument('--fontsdir', default=os.environ.get('FONTS_DIR') or os.environ.get('FONT_DIR') or '')
    a = ap.parse_args()
    w, h = (int(x) for x in a.size.split('x'))
    st = {'accent': a.accent, 'panel': a.panel, 'text': a.text, 'logo': a.logo or None, 'highlight': a.highlight, 'card': a.card, 'card_text': a.card_text, 'cap_size': a.cap_size, 'badge': a.badge}
    if a.scenes:
        scenes = json.load(open(a.scenes, encoding='utf-8'))
    else:
        if not a.manifest or not a.images:
            raise SystemExit('Give either --scenes, or --manifest with --images.')
        imgs = sorted(f for ext in ('jpg', 'jpeg', 'png', 'webp') for f in glob.glob(os.path.join(a.images, f'*.{ext}')))
        if not imgs:
            raise SystemExit('No reference images found in ' + a.images)
        scenes = scenes_from_pictures(json.load(open(a.manifest)), json.load(open(a.cards, encoding='utf-8')) if a.cards else {}, imgs)
    with tempfile.TemporaryDirectory() as tmp:
        clips = []
        for i, s in enumerate(scenes):
            if s['type'] == 'card':
                cp = os.path.join(tmp, f'card{i}.png'); card_png(s['text'], w, h, cp, st)
                clips.append(clip({'type': 'image', 'path': cp, 'zoom': 'in' if s.get('kind') != 'outro' else 'out'}, '', s['seconds'], w, h, tmp, i, {**st, 'nologo': True}))
            else:
                clips.append(clip(s, '' if a.captions == 'off' else s['text'], s['seconds'], w, h, tmp, i, st))
        lst = os.path.join(tmp, 'list.txt'); open(lst, 'w').write(''.join(f"file '{c}'\n" for c in clips))
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        final = ['ffmpeg', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-i', a.voice, '-map', '0:v', '-map', '1:a']
        if a.ass:      # classic subtitles: burned in by libass, which shapes Gujarati and Hindi correctly
            final += ['-vf', f"subtitles={a.ass}" + (f":fontsdir={a.fontsdir}" if a.fontsdir else ''), '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20']
        else:
            final += ['-c:v', 'copy']
        run(final + ['-c:a', 'aac', '-b:a', '192k', '-shortest', a.out])
    print('video ->', a.out)


if __name__ == '__main__':
    main()
