"""Subtitles: SRT files and burned-in ASS subtitles, from timed lines [(start, end, text)]. Standard library only."""
import re


def ts(t, ms_sep=','):
    t = max(0.0, float(t)); h, r = divmod(int(t), 3600); m, s = divmod(r, 60)
    return f'{h:02d}:{m:02d}:{s:02d}{ms_sep}{int(round((t - int(t)) * 1000)) % 1000:03d}'


def srt(lines):
    return '\n'.join(f'{i}\n{ts(a)} --> {ts(b)}\n{t}\n' for i, (a, b, t) in enumerate(lines, 1)) + ('\n' if lines else '')


def lines_from_manifest(m):
    """The timed lines of a voice manifest (tools/speak.py): the lead-in first, then each sentence and its pause. Highlight stars are removed."""
    t, out = float(m.get('lead', 0)), []
    for s in m['sentences']:
        out.append((t, t + float(s['seconds']), s['text'].replace('*', '')))
        t += float(s['seconds']) + float(s['pause'])
    return out


def clip_lines(lines, a, b):
    """Lines that overlap the clip [a, b], moved so the clip starts at 0 and cut to its length."""
    out = []
    for s, e, t in lines:
        if e <= a or s >= b: continue
        out.append((max(s, a) - a, min(e, b) - a, t))
    return out


def family(text):
    """The font family the text needs (the workflow installs fonts-noto-core)."""
    if any(0x0A80 <= ord(c) <= 0x0AFF for c in text): return 'Noto Sans Gujarati'
    if any(0x0900 <= ord(c) <= 0x097F for c in text): return 'Noto Sans Devanagari'
    return 'Noto Sans'


def ass(lines, w=1080, h=1920, style='classic'):
    """ASS subtitles for ffmpeg's subtitles filter (libass shapes Gujarati and Hindi correctly). 'classic' = outlined text; 'box' = text on a dark box."""
    fam = family(' '.join(t for _, _, t in lines))
    size, margin_v = int(h * 0.034), int(h * 0.115)
    border, outline, back = (3, 0, '&H99000000') if style == 'box' else (1, 4, '&H00000000')
    head = (f'[Script Info]\nScriptType: v4.00+\nPlayResX: {w}\nPlayResY: {h}\nWrapStyle: 0\n\n[V4+ Styles]\n'
            'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n'
            f'Style: Default,{fam},{size},&H00FFFFFF,&H000000FF,&H00000000,{back},-1,0,0,0,100,100,0,0,{border},{outline},0,2,{int(w * 0.07)},{int(w * 0.07)},{margin_v},1\n\n'
            '[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n')
    esc = lambda t: re.sub(r'\s*\n\s*', r'\\N', t.replace('{', '(').replace('}', ')')).strip()
    return head + ''.join(f'Dialogue: 0,{ts(a, ".")[1:-1]},{ts(b, ".")[1:-1]},Default,,0,0,0,,{esc(t)}\n' for a, b, t in lines)
