#!/usr/bin/env python3
"""Understand a real recording: speech -> text with timing, using Whisper (faster-whisper, runs on CPU). Hindi, Gujarati and English.
Writes out/<name>.json (the same shape tools/speak.py writes, so tools/render.py can build the video from the REAL recording)
and out/<name>.txt (the transcript, for the team to check).

  python tools/transcribe.py audio/x.m4a [--lang auto|hi|gu|en] [--model large-v3|medium|small]
"""
import argparse, json, os, subprocess


def to_manifest(segments, total, name, lang, model):
    """segments: [(start, end, text)]; total: length of the audio in seconds -> manifest dict (pure, tested without Whisper)."""
    segs = [(float(s), float(e), t.strip()) for s, e, t in segments if t.strip() and float(e) > float(s)]
    sentences = []
    for i, (s, e, t) in enumerate(segs):
        nxt = segs[i + 1][0] if i + 1 < len(segs) else total
        sentences.append({'text': t, 'seconds': round(e - s, 3), 'pause': round(max(0.0, nxt - e), 3) if i + 1 < len(segs) else 0.0})
    return {'name': name, 'engine': 'recording', 'language': lang, 'model': model, 'seconds': round(total, 2),
            'lead': round(segs[0][0], 3) if segs else 0.0, 'tail': round(max(0.0, total - segs[-1][1]), 3) if segs else 0.0, 'sentences': sentences}


def duration(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'default=nw=1:nk=1', path], capture_output=True, text=True)
    return float(r.stdout.strip())


def load_audio(path):
    """16 kHz mono float samples via ffmpeg (avoids faster-whisper's own decoder, whose PyAV version can mismatch)."""
    import numpy as np
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-f', 'f32le', '-ac', '1', '-ar', '16000', '-'], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('audio'); ap.add_argument('--lang', default='auto', choices=['auto', 'hi', 'gu', 'en']); ap.add_argument('--model', default='large-v3'); ap.add_argument('--out', default='out')
    a = ap.parse_args()
    from faster_whisper import WhisperModel          # imported here so the pure part above can be tested without it
    model = WhisperModel(a.model, device='cpu', compute_type='int8')
    segs, info = model.transcribe(load_audio(a.audio), language=None if a.lang == 'auto' else a.lang, vad_filter=True, beam_size=5, condition_on_previous_text=False)
    segments = [(s.start, s.end, s.text) for s in segs]
    name = os.path.splitext(os.path.basename(a.audio))[0]
    m = to_manifest(segments, duration(a.audio), name, info.language, a.model)
    os.makedirs(a.out, exist_ok=True)
    json.dump(m, open(os.path.join(a.out, name + '.json'), 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    open(os.path.join(a.out, name + '.txt'), 'w', encoding='utf-8').write('\n'.join(s['text'] for s in m['sentences']) + '\n')
    print(f"language {info.language} ({info.language_probability:.0%}), {len(m['sentences'])} lines, {m['seconds']}s")
    for s in m['sentences']:
        print('  ', s['text'])


if __name__ == '__main__':
    main()
