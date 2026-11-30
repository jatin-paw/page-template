#!/usr/bin/env python3
"""The soundtrack of a video: the voice at a steady loudness, a music bed that ducks (gets quieter) while the voice speaks, and soft effects on the scene changes.
The bed is one of our own (tools/sounds.py: nothing to licence) or the team's own track from a link (the team must have the rights to it). Without music and effects
nothing is done: the voice goes through untouched."""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pawlib import sh
import scenes as sc

VOICE_LUFS = -15.0                                   # the voice is brought to this loudness first, so music and effects sit at known levels below it
LEVEL_DB = {'low': -18.0, 'medium': -13.0, 'high': -8.0}      # the bed's loudness below the voice WHILE THE VOICE IS SILENT; it ducks a few dB more under speech
SFX_DB = -13.0                                       # effects are made with peaks near full scale; this puts them about 10 dB under the voice's peaks
FORMAT = 'aformat=sample_rates=44100:channel_layouts=stereo'
# the limiter's own auto-level would push the peaks back up to 0 dBFS, so it is off: the ceiling is 0.84 (-1.5 dBFS), which leaves room for the AAC encoder's overshoot
DUCK = 'sidechaincompress=threshold=0.03:ratio=4:attack=15:release=450:makeup=1'


def wanted(sound):
    s = sound or {}
    return (s.get('music') not in (None, '', 'off')) or bool(s.get('sfx'))


def filter_graph(has_bed, has_sfx, level='medium', bed_index=1, sfx_index=2):
    """The ffmpeg filter graph. Inputs: 0 = the voice, then the bed and the effects if used."""
    g = [f'[0:a]{FORMAT},loudnorm=I={VOICE_LUFS}:TP=-1.5:LRA=11,{FORMAT}[v0]']
    mix = ['[v]']
    if has_bed:
        g += ['[v0]asplit=2[v][vk]', f'[{bed_index}:a]loudnorm=I={VOICE_LUFS + LEVEL_DB.get(level, LEVEL_DB["medium"])}:TP=-3:LRA=11,{FORMAT}[b0]', f'[b0][vk]{DUCK}[bd]']
        mix.append('[bd]')
    else:
        g.append('[v0]anull[v]')
    if has_sfx:
        g.append(f'[{sfx_index}:a]volume={SFX_DB:.1f}dB,{FORMAT}[fx]')
        mix.append('[fx]')
    g.append(f"{''.join(mix)}amix=inputs={len(mix)}:normalize=0:duration=first:dropout_transition=0,alimiter=limit=0.84:attack=5:release=60:level=disabled[out]")
    return ';'.join(g)


def custom_bed(url, seconds, work, download):
    """The team's own track: fetched, repeated if it is shorter than the video, cut to length, faded in and out. Returns a stereo 44.1 kHz wav."""
    raw, out = f'{work}/music_in', f'{work}/bed.wav'
    download(url, raw)
    sh(['ffmpeg', '-v', 'error', '-y', '-stream_loop', '-1', '-i', raw, '-t', f'{seconds:.3f}', '-vn', '-ac', '2', '-ar', '44100',
        '-af', f'afade=t=in:d=1.5,afade=t=out:st={max(0.0, seconds - 2.5):.3f}:d=2.5', out])
    return out


def mix(voice, scenes, sound, work, download=None, say=print):
    """Returns the path of the finished soundtrack (a wav), or None when there is nothing to add."""
    if not wanted(sound):
        return None
    seconds = round(sum(s['seconds'] for s in scenes), 3)
    inputs, has_bed, has_sfx = ['-i', voice], False, False
    kind = sound.get('music') or 'off'
    if kind != 'off':
        if kind == 'custom':
            if not sound.get('musicUrl'): raise RuntimeError('This job asks for your own music but there is no link to it.')
            bed = custom_bed(sound['musicUrl'], seconds, work, download); say('Music: your own track')
        else:
            import sounds
            bed = f'{work}/bed.wav'; sounds.write_wav(bed, sounds.make_bed(kind, seconds)); say(f'Music: the "{kind}" bed')
        inputs += ['-i', bed]; has_bed = True
    if sound.get('sfx'):
        import sounds
        ev = sc.sfx_events(scenes)
        if ev:
            fx = f'{work}/sfx.wav'; sounds.write_wav(fx, sounds.sfx_track(ev, seconds)); inputs += ['-i', fx]; has_sfx = True; say(f'Sound effects: {len(ev)}')
    if not has_bed and not has_sfx:
        return None
    out = f'{work}/soundtrack.wav'
    sh(['ffmpeg', '-v', 'error', '-y'] + inputs + ['-filter_complex', filter_graph(has_bed, has_sfx, sound.get('level') or 'medium', 1, 2 if has_bed else 1),
        '-map', '[out]', '-t', f'{seconds:.3f}', '-ar', '44100', '-ac', '2', out])
    return out
