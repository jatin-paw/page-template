#!/usr/bin/env python3
"""Turn a script .txt into one natural-sounding WAV using a running VoiceStudio (ElevenLabs-compatible API).

Each sentence is spoken on its own, then joined with human pauses (a little longer at the end of a paragraph).
Writes out/<name>.wav and out/<name>.json (the sentences and their pauses). Standard library only.

  python tools/speak.py scripts/hello.txt --engine edge [--voice en-IN-NeerjaNeural]          (free Microsoft neural voices)
  python tools/speak.py scripts/hello.txt --engine voicestudio --url http://127.0.0.1:3900 [--key KEY]
"""
import argparse, io, json, os, re, subprocess, sys, tempfile, urllib.request, urllib.error, wave

RATE = 24000
GAP = {'.': 0.34, '?': 0.30, '!': 0.28, '।': 0.34}   # pause after a sentence, by its ending
PARAGRAPH = 0.62


def sentences(text):
    """[(sentence, pause_after)] - blank lines split paragraphs; very short fragments are joined to the next sentence."""
    out = []
    for para in re.split(r'\n\s*\n', text.strip()):
        para = ' '.join(para.split())
        if not para:
            continue
        parts = [p for p in re.split(r'(?<=[.!?।])\s+', para) if p]
        merged = []
        for p in parts:
            if merged and len(merged[-1]) < 10:
                merged[-1] += ' ' + p
            else:
                merged.append(p)
        for i, p in enumerate(merged):
            end = p.rstrip('"\')”’')[-1:]
            out.append([p, PARAGRAPH if i == len(merged) - 1 else GAP.get(end, 0.30)])
    if out:
        out[-1][1] = 0.0
    return [tuple(x) for x in out]


def speak(url, key, voice, text, retries=3):
    req = urllib.request.Request(
        f"{url.rstrip('/')}/elevenlabs/v1/text-to-speech/{voice}?output_format=wav_{RATE}",
        data=json.dumps({'text': text, 'model_id': 'eleven_multilingual_v2', 'voice_settings': {'speed': 0.96}}).encode(),
        headers={'Content-Type': 'application/json', **({'xi-api-key': key} if key else {})}, method='POST')
    for attempt in range(retries):
        try:
            # the very first request may download the voice model: allow it a long time
            with urllib.request.urlopen(req, timeout=1500) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == retries - 1:
                raise SystemExit(f'VoiceStudio failed for "{text[:50]}...": {e}')
            print(f'  retrying ({e})', file=sys.stderr)


def speak_edge(voice, text):
    """Microsoft's neural voices through the edge-tts package (free, no key, a few seconds per sentence). Needs ffmpeg."""
    with tempfile.TemporaryDirectory() as d:
        mp3, wav = os.path.join(d, 'a.mp3'), os.path.join(d, 'a.wav')
        subprocess.run(['edge-tts', '--voice', voice, '--rate=-4%', '--text', text, '--write-media', mp3], check=True, capture_output=True)
        subprocess.run(['ffmpeg', '-y', '-i', mp3, '-ar', str(RATE), '-ac', '1', '-sample_fmt', 's16', wav], check=True, capture_output=True)
        return open(wav, 'rb').read()


def trim(wav_bytes):
    """Cut the silence TTS engines leave at both ends of a clip (often ~1s), keeping a short breath, so the pauses we add are the only pauses."""
    cut = 'silenceremove=start_periods=1:start_threshold=-42dB:start_silence=0.06'
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, 'a.wav'), os.path.join(d, 'b.wav')
        open(a, 'wb').write(wav_bytes)
        r = subprocess.run(['ffmpeg', '-y', '-i', a, '-af', f'{cut},areverse,{cut},areverse', '-ar', str(RATE), '-ac', '1', '-sample_fmt', 's16', b], capture_output=True)
        out = open(b, 'rb').read() if r.returncode == 0 and os.path.exists(b) else b''
        return out if len(out) > 2000 else wav_bytes   # never lose the clip if trimming misbehaves


def pcm(wav_bytes):
    with wave.open(io.BytesIO(wav_bytes)) as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise SystemExit('Expected 16-bit mono audio from VoiceStudio.')
        return w.readframes(w.getnframes()), w.getframerate()


def build(items, rate_hint=RATE):
    """items: [(pcm_bytes, rate, pause_after)] -> one WAV (bytes), seconds. Lead-in 0.25s and tail 0.5s of silence."""
    rate = items[0][1] if items else rate_hint
    sil = lambda s: b'\x00\x00' * int(rate * s)
    body = sil(0.25) + b''.join(p + sil(g) for p, _, g in items) + sil(0.5)
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(body)
    return buf.getvalue(), len(body) / 2 / rate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('script'); ap.add_argument('--url', default=os.environ.get('VOICESTUDIO_URL', 'http://127.0.0.1:3900'))
    ap.add_argument('--key', default=os.environ.get('VOICESTUDIO_API_KEY', '')); ap.add_argument('--voice', default=os.environ.get('VOICESTUDIO_VOICE', ''))
    ap.add_argument('--out', default='out'); ap.add_argument('--engine', choices=['voicestudio', 'edge'], default='voicestudio')
    a = ap.parse_args()
    voice = a.voice or ('en-IN-NeerjaNeural' if a.engine == 'edge' else 'default')
    text = open(a.script, encoding='utf-8').read()
    first = text.lstrip().split('\n', 1)[0].strip()
    if first.lower().startswith('#voice:'):            # first line of a script can pick the voice, e.g.  #voice: hi-IN-SwaraNeural
        voice = voice if a.voice else first.split(':', 1)[1].strip() or voice
        text = text.lstrip().split('\n', 1)[1] if '\n' in text.lstrip() else ''
    if len(text) > 6000:
        raise SystemExit('Script is over 6,000 characters; split it into smaller files.')
    parts = sentences(text)
    if not parts:
        raise SystemExit('The script is empty.')
    name = os.path.splitext(os.path.basename(a.script))[0]
    items = []
    for i, (s, gap) in enumerate(parts, 1):
        print(f'[{i}/{len(parts)}] {s[:70]}')
        data, rate = pcm(trim(speak_edge(voice, s.replace('*', '')) if a.engine == 'edge' else speak(a.url, a.key, voice, s.replace('*', ''))))
        items.append((data, rate, gap))
    wav, seconds = build(items)
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, name + '.wav'), 'wb').write(wav)
    json.dump({'name': name, 'seconds': round(seconds, 2), 'voice': voice, 'engine': a.engine, 'lead': 0.25, 'tail': 0.5, 'sentences': [{'text': s, 'pause': g, 'seconds': round(len(d) / 2 / r, 3)} for (s, g), (d, r, _) in zip(parts, items)]},
              open(os.path.join(a.out, name + '.json'), 'w'), indent=2)
    print(f'Done: {a.out}/{name}.wav ({seconds:.1f}s)')


if __name__ == '__main__':
    main()
