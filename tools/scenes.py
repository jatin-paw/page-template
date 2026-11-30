"""The scenes of a video: one scene per spoken sentence (the intro and the follow card each become ONE scene), and the picture or clip shown on each.
Pure Python (no ffmpeg), so it can be tested. The voice decides every scene's length; the team can only change what is shown.

A scene:  {id, kind: hook|story|intro|outro, text, seconds, media, speed, start, zoom}
A media:  {id, name, type: image|video, duration, w, h, path}      (path never leaves the runner)
"""
import re

MAX_SCENES = 60            # the dashboard refuses plans of more than 80 scenes; a long script is merged down to this
CARD = ('intro', 'outro')
SPEED = (0.25, 4.0)
WHOOSH_LEAD = 0.34         # seconds: a whoosh is loudest about 0.34 s into its 0.55 s


def natural_key(name):
    """File names in the order people expect: 2.jpg before 10.jpg, case ignored."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', name)]


def _durations(m):
    """How long each sentence stays on screen: its speech and the pause after it (the first also carries the lead-in, the last the tail)."""
    s = m['sentences']
    return [round(float(x['seconds']) + float(x['pause']) + (float(m.get('lead', 0)) if i == 0 else 0) + (float(m.get('tail', 0)) if i == len(s) - 1 else 0), 3) for i, x in enumerate(s)]


def scene_list(m, cards):
    """The scenes of a voice manifest (tools/speak.py): a sentence each, hook sentences marked, consecutive intro (or follow) sentences merged into one card.
    A card scene's text is the card's own text. Cards the page has no text for are ordinary story scenes."""
    cards = cards or {}
    durs = _durations(m)
    out = []
    for x, d in zip(m['sentences'], durs):
        kind = x.get('kind') if x.get('kind') in ('hook',) + CARD else 'story'
        if kind in CARD and not str(cards.get(kind) or '').strip():
            kind = 'story'
        if out and kind in CARD and out[-1]['kind'] == kind:
            out[-1]['seconds'] = round(out[-1]['seconds'] + d, 3)
            continue
        out.append({'kind': kind, 'text': str(cards[kind]) if kind in CARD else x['text'], 'seconds': d, 'media': None, 'speed': 1.0, 'start': 0.0, 'zoom': 'in'})
    while len(out) > MAX_SCENES:                           # a very long script: join the two shortest neighbouring story scenes
        best = None
        for i in range(len(out) - 1):
            a, b = out[i], out[i + 1]
            if a['kind'] in CARD or b['kind'] in CARD:
                continue
            if best is None or a['seconds'] + b['seconds'] < best[0]:
                best = (a['seconds'] + b['seconds'], i)
        if best is None:
            break
        i = best[1]
        out[i] = {**out[i], 'text': (out[i]['text'] + ' ' + out[i + 1]['text']).strip(), 'seconds': round(out[i]['seconds'] + out[i + 1]['seconds'], 3)}
        del out[i + 1]
    for i, s in enumerate(out, 1):
        s['id'] = f's{i}'
    return out


def auto_assign(scenes, pool):
    """Put the pool on the scenes in sequence (file-name order), spread evenly over the story scenes. A clip used by several scenes moves on through itself, so the
    scenes do not all show its first seconds. Pictures alternate a slow push-in and pull-out; footage plays as it is."""
    story = [s for s in scenes if s['kind'] not in CARD]
    if not story or not pool:
        return scenes
    used, n, k = {}, len(pool), len(story)
    for j, s in enumerate(story):
        m = pool[j * n // k]
        s['media'] = m['id']
        if m['type'] == 'video':
            dur = float(m.get('duration') or 0)
            at = used.get(m['id'], 0.0)
            s['start'] = round(at % dur, 2) if dur > 1 else 0.0
            if dur and dur - s['start'] < min(1.0, dur / 2):     # almost at the end: begin again
                s['start'] = 0.0
            used[m['id']] = at + s['seconds'] * s['speed']
            s['zoom'] = 'none'
        else:
            s['start'], s['zoom'] = 0.0, 'in' if j % 2 == 0 else 'out'
    return scenes


def match_media(plan_media, pool):
    """The runner's files for the media a plan names, found by file name (the folder may have been re-read since the plan was made). Raises a plain message if a file is gone."""
    by = {}
    for m in pool:
        by.setdefault(m['name'], m)
    found, missing = {}, []
    for pm in plan_media:
        m = by.get(pm['name'])
        (found.__setitem__(pm['id'], m) if m and m['type'] == pm.get('type', m['type']) else missing.append(pm['name']))
    if missing:
        raise RuntimeError('These files from the plan are no longer in the folder: ' + ', '.join(missing[:4]) + ('…' if len(missing) > 4 else '') + '. Make the plan again.')
    return found


def merge_edits(fresh, saved):
    """The team's choices (media, speed, start, zoom) from a saved plan onto freshly made scenes with the same id and kind. Used when the voice has to be made again."""
    by = {s['id']: s for s in saved}
    for s in fresh:
        o = by.get(s['id'])
        if o and o.get('kind') == s['kind'] and s['kind'] not in CARD:
            s['media'], s['speed'], s['start'], s['zoom'] = o.get('media'), o.get('speed', 1.0), o.get('start', 0.0), o.get('zoom', 'in')
    return fresh


def clamp_speed(v):
    try:
        return min(SPEED[1], max(SPEED[0], float(v)))
    except (TypeError, ValueError):
        return 1.0


def build_list(scenes, found, cards):
    """What the renderer needs, scene by scene: card text for cards, a file path for pictures and clips, and how to show them. `found` maps media id -> pool item."""
    out = []
    for s in scenes:
        if s['kind'] in CARD:
            out.append({'type': 'card', 'kind': s['kind'], 'seconds': s['seconds'], 'text': str((cards or {}).get(s['kind']) or s['text'])})
            continue
        m = found.get(s.get('media'))
        if not m:
            raise RuntimeError(f"Scene {s['id'][1:]} has no picture or clip.")
        out.append({'type': m['type'], 'kind': s['kind'], 'seconds': s['seconds'], 'text': s['text'], 'path': m['path'], 'start': float(s.get('start') or 0), 'speed': clamp_speed(s.get('speed')), 'zoom': s.get('zoom') if s.get('zoom') in ('in', 'out', 'none') else 'in', 'duration': m.get('duration')})
    return out


def sfx_events(scenes):
    """Where the sound effects go: a bell when the intro card appears, a pop when the follow card appears, and a soft whoosh just before each change of picture
    between two story scenes (it starts 0.34 s early, so that its loudest moment falls on the cut). Returns [(seconds, name, gain)]."""
    out, t = [], 0.0
    for i, s in enumerate(scenes):
        if s['kind'] == 'intro': out.append((t, 'bell', 0.9))
        elif s['kind'] == 'outro': out.append((t, 'pop', 0.8))
        elif i > 0 and scenes[i - 1]['kind'] not in CARD and s.get('media') != scenes[i - 1].get('media'): out.append((max(0.0, t - WHOOSH_LEAD), 'whoosh', 0.7))
        t += s['seconds']
    return out
