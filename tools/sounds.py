#!/usr/bin/env python3
"""Original music beds and sound effects, made by code. Nothing is downloaded and nothing is sampled from anyone's recording, so there is no licence to think about:
these sounds belong to the team. The same name and length always give the same sound (a fixed seed), so a preview is exactly what the video gets.

  beds:  temple (tanpura drone + soft bell), calm (slow warm pad), cinematic (low drone, swells), upbeat (light pulse)
  sfx:   whoosh, bell, pop

  python tools/sounds.py --bed temple --seconds 20 --out temple.wav          python tools/sounds.py --sfx whoosh --out whoosh.wav
Needs numpy only (it comes with faster-whisper)."""
import argparse, wave
import numpy as np

SR = 44100
BEDS = {
    'temple': 'Tanpura-style drone with a soft temple bell now and then. Devotional, warm, very quiet.',
    'calm': 'A slow, warm pad that changes chord every few seconds. Neutral under any story.',
    'cinematic': 'A low drone with slow swells and an occasional soft hit. For serious or dramatic stories.',
    'upbeat': 'A light pulse with a soft kick, a small bass line and a pad. For lighter content.',
}
SFX = {
    'whoosh': 'A soft air sweep, used when the picture changes.',
    'bell': 'A single temple bell, used when the intro card appears.',
    'pop': 'A short soft pop, used when the follow card appears.',
}


# ---------- small tools ----------
def _t(n):
    return np.arange(n, dtype=np.float64) / SR


def _fft_filter(x, shape):
    """Filter in the frequency domain: shape(f) is the gain at each frequency (Hz). Smooth shapes only, so there is no ringing."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1.0 / SR)
    return np.fft.irfft(X * shape(f), len(x))


def lowpass(x, cutoff, order=2):
    return _fft_filter(x, lambda f: 1.0 / (1.0 + (f / cutoff) ** (2 * order)))


def highpass(x, cutoff, order=2):
    return _fft_filter(x, lambda f: 1.0 - 1.0 / (1.0 + (f / max(cutoff, 1.0)) ** (2 * order)))


def bandpass(x, lo, hi):
    return highpass(lowpass(x, hi), lo)


def fade(x, fin=0.0, fout=0.0):
    x = x.copy(); n = len(x)
    a, b = min(n, int(fin * SR)), min(n, int(fout * SR))
    if a: x[:a] *= np.sin(np.linspace(0, np.pi / 2, a)) ** 2
    if b: x[n - b:] *= np.cos(np.linspace(0, np.pi / 2, b)) ** 2
    return x


def reverb(x, rng, rt=1.8, wet=0.25):
    """A soft room: the sound convolved with a decaying burst of noise (different for left and right, so the bed has width). x is (n, 2) or (n,)."""
    mono = x.ndim == 1
    x = np.stack([x, x], axis=1) if mono else x
    m = int(rt * SR); env = np.exp(-6.9 * np.arange(m) / m)
    out = np.empty_like(x)
    nfft = 1 << (len(x) + m - 1).bit_length()
    for ch in (0, 1):
        ir = rng.standard_normal(m) * env; ir = lowpass(ir, 5000); ir /= np.sqrt(np.sum(ir ** 2)) + 1e-9
        y = np.fft.irfft(np.fft.rfft(x[:, ch], nfft) * np.fft.rfft(ir, nfft), nfft)[:len(x)]
        out[:, ch] = (1 - wet) * x[:, ch] + wet * y * (np.std(x[:, ch]) / (np.std(y) + 1e-9))
    return out


def _peak(x, p=0.8):
    m = np.max(np.abs(x)) or 1.0
    return x * (p / m)


def _add(buf, sound, at):
    """Add a sound into a buffer starting at `at` seconds (cut off at the end of the buffer)."""
    i = int(at * SR)
    if i >= len(buf) or i + len(sound) <= 0: return
    a = max(0, -i); n = min(len(sound) - a, len(buf) - max(i, 0))
    if n > 0: buf[max(i, 0):max(i, 0) + n] += sound[a:a + n]


# ---------- instruments ----------
def pluck(freq, seconds, rng, decay=0.9985, drive=2.2):
    """A plucked string (Karplus-Strong), made brighter and buzzier like a tanpura's string by a little saturation."""
    N = max(2, int(round(SR / freq))); n = int(seconds * SR)
    prev = rng.uniform(-1, 1, N); prev -= prev.mean()
    out = np.empty(n + N); out[:N] = prev
    pos = N
    while pos < n + N:
        nxt = decay * 0.5 * (prev + np.roll(prev, 1))
        take = min(N, n + N - pos); out[pos:pos + take] = nxt[:take]; prev = nxt; pos += N
    y = np.tanh(drive * out[:n]) / np.tanh(drive)
    return y * np.minimum(1.0, np.arange(n) / (0.004 * SR))            # a 4 ms attack: no click


def bell(f0=523.25, seconds=3.0, rng=None):
    """A temple bell: a few inharmonic partials, each fading at its own speed."""
    n = int(seconds * SR); t = _t(n); y = np.zeros(n)
    for ratio, amp, tau in ((1.0, 1.0, 1.6), (2.0, 0.55, 1.2), (2.76, 0.42, 0.9), (5.4, 0.22, 0.55), (8.93, 0.12, 0.35)):
        y += amp * np.sin(2 * np.pi * f0 * ratio * t + (0.7 * ratio)) * np.exp(-t / tau)
    return y * np.minimum(1.0, np.arange(n) / (0.003 * SR))


def saw(freq, n, detune_cents=0.0, phase=0.0):
    f = freq * 2 ** (detune_cents / 1200.0)
    return 2.0 * ((f * _t(n) + phase) % 1.0) - 1.0


def kick(seconds=0.22):
    n = int(seconds * SR); t = _t(n); f = 42 + 90 * np.exp(-t / 0.035)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.09)


def hat(rng, seconds=0.05):
    n = int(seconds * SR)
    return highpass(rng.standard_normal(n), 6000) * np.exp(-_t(n) / 0.012)


def _chord_pad(freqs, seconds, rng, cutoff=900):
    n = int(seconds * SR); y = np.zeros(n)
    for f in freqs:
        for cents in (-7, 0, 7):
            y += saw(f, n, cents, rng.uniform())
    y = lowpass(y, cutoff, 2)
    return y / (len(freqs) * 3)


def _note(name):
    """'A2' -> Hz."""
    names = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
    n = names[name[0]] + (1 if '#' in name else 0) + 12 * (int(name[-1]) + 1) - 69
    return 440.0 * 2 ** (n / 12.0)


# ---------- the beds ----------
def bed_temple(seconds, rng):
    n = int(seconds * SR); out = np.zeros(n)
    sa, pa = 130.81, 196.0                                              # C and G: the tanpura's Sa and Pa
    cycle = ((pa / 2, 0.0, 0.8), (sa, 1.7, 0.9), (sa, 3.4, 0.9), (sa / 2, 5.1, 1.0))
    t0, k = 0.0, 0
    while t0 < seconds:
        for f, off, g in cycle:
            if t0 + off < seconds:
                _add(out, g * pluck(f, 6.0, rng), t0 + off + 0.02 * (k % 3))
        t0 += 6.8; k += 1
    out = lowpass(out, 4500)
    pad = (_chord_pad([sa, pa, sa * 2], seconds, rng, 700) * (0.55 + 0.25 * np.sin(2 * np.pi * _t(n) / 9.0)))
    out = out / (np.max(np.abs(out)) or 1) * 0.8 + pad * 0.9
    t = 4.2
    while t < seconds - 1:                                              # a soft bell, now and then
        _add(out, 0.16 * bell(523.25, 3.2), t); t += 11.5
    out = reverb(out, rng, rt=1.9, wet=0.3)
    return _peak(out, 0.8)


def bed_calm(seconds, rng):
    n = int(seconds * SR); out = np.zeros(n)
    chords = ([_note('A2'), _note('E3'), _note('C4'), _note('G4')], [_note('F2'), _note('C3'), _note('A3'), _note('E4')],
              [_note('C3'), _note('G3'), _note('E4'), _note('B4')], [_note('G2'), _note('D3'), _note('B3'), _note('E4')])
    seg, cross = 8.0, 2.5; i, t = 0, 0.0
    while t < seconds:
        pad = _chord_pad(chords[i % 4], seg + cross, rng, 1100)
        _add(out, fade(pad, cross, cross), t); t += seg; i += 1
    shimmer = np.sin(2 * np.pi * _note('E5') * _t(n)) * (0.5 + 0.5 * np.sin(2 * np.pi * _t(n) / 7.0)) ** 3
    out = out / (np.max(np.abs(out)) or 1) + 0.05 * shimmer
    return _peak(reverb(out, rng, rt=2.2, wet=0.3), 0.8)


def bed_cinematic(seconds, rng):
    n = int(seconds * SR); t = _t(n)
    drone = lowpass(saw(55.0, n) + saw(55.0, n, 9) + 0.6 * saw(82.41, n, -5), 420, 2) * (0.7 + 0.3 * np.sin(2 * np.pi * t / 13.0))
    pad = _chord_pad([_note('A2'), _note('E3'), _note('A3'), _note('C4')], seconds, rng, 800) * (0.5 + 0.5 * np.sin(2 * np.pi * t / 16.0 - 1.2) ** 2)
    out = drone / (np.max(np.abs(drone)) or 1) * 0.7 + pad * 1.2
    p = 0.0
    while p < seconds - 2:                                              # a swell and a soft hit every 16 seconds
        m = int(6.0 * SR); sw = highpass(lowpass(rng.standard_normal(m), 2500), 200) * np.sin(np.linspace(0, np.pi, m)) ** 3
        _add(out, 0.08 * sw / (np.max(np.abs(sw)) or 1), p + 8.0)
        hit = np.sin(2 * np.pi * np.cumsum(38 + 80 * np.exp(-_t(int(1.4 * SR)) / 0.12)) / SR) * np.exp(-_t(int(1.4 * SR)) / 0.5)
        _add(out, 0.22 * hit, p + 14.0); p += 16.0
    return _peak(reverb(out, rng, rt=2.4, wet=0.28), 0.8)


def bed_upbeat(seconds, rng, bpm=100):
    n = int(seconds * SR); out = np.zeros(n); beat = 60.0 / bpm
    roots = ('A2', 'F2', 'C3', 'G2')
    b, k = 0.0, 0
    kk, hh = kick(), hat(rng)
    while b < seconds:
        bar = (k // 4) % 4
        if k % 2 == 0: _add(out, 0.5 * kk, b)
        _add(out, 0.12 * hh, b + beat / 2)
        f = _note(roots[bar]); m = int(beat * 0.9 * SR); tt = _t(m)
        bass = lowpass(np.sign(np.sin(2 * np.pi * f * tt)) , 500, 2) * np.exp(-tt / 0.25)
        _add(out, 0.22 * bass * (1.0 if k % 2 == 0 else 0.6), b + (0 if k % 2 == 0 else beat / 2))
        b += beat; k += 1
    pad = _chord_pad([_note('A3'), _note('C4'), _note('E4'), _note('G4')], seconds, rng, 1400) * 0.5
    return _peak(reverb(out + pad, rng, rt=1.0, wet=0.15), 0.8)


_BED = {'temple': bed_temple, 'calm': bed_calm, 'cinematic': bed_cinematic, 'upbeat': bed_upbeat}


def make_bed(name, seconds, seed=7):
    """A music bed of exactly `seconds`, stereo (n, 2) float32 at 44.1 kHz, fading in over 1.5 s and out over 2.5 s. The same arguments always give the same sound."""
    if name not in _BED: raise ValueError(f'No music bed called {name}. Choose from: {", ".join(_BED)}.')
    seconds = max(3.0, float(seconds))
    x = _BED[name](seconds, np.random.default_rng(seed))
    x = x[:int(seconds * SR)]
    if len(x) < int(seconds * SR): x = np.pad(x, ((0, int(seconds * SR) - len(x)), (0, 0)))
    x = np.stack([fade(x[:, 0], 1.5, 2.5), fade(x[:, 1], 1.5, 2.5)], axis=1)
    return x.astype(np.float32)


# ---------- the effects ----------
def sfx_whoosh(rng, seconds=0.55):
    n = int(seconds * SR); noise = rng.standard_normal(n); t = np.linspace(0, 1, n)
    centres = (350, 700, 1400, 2800, 5600); out = np.zeros(n)
    for i, c in enumerate(centres):
        band = bandpass(noise, c / 1.5, c * 1.5)
        out += band * np.exp(-((t - (0.2 + 0.6 * i / (len(centres) - 1))) ** 2) / (2 * 0.16 ** 2))
    return out * np.sin(np.pi * t) ** 2


def sfx_pop(rng, seconds=0.14):
    n = int(seconds * SR); t = _t(n)
    return np.sin(2 * np.pi * np.cumsum(520 + 380 * np.exp(-t / 0.02)) / SR) * np.exp(-t / 0.035)


_SFX = {'whoosh': sfx_whoosh, 'bell': lambda rng: bell(523.25, 2.8), 'pop': sfx_pop}


def make_sfx(name, seed=3):
    """One effect as mono float32, peak 0.9."""
    if name not in _SFX: raise ValueError(f'No sound effect called {name}. Choose from: {", ".join(_SFX)}.')
    return _peak(_SFX[name](np.random.default_rng(seed)), 0.9).astype(np.float32)


def sfx_track(events, seconds, seed=3):
    """The effects placed on a timeline: events = [(time in seconds, name, gain 0..1)] -> stereo (n, 2) float32 of `seconds`."""
    n = int(seconds * SR); mono = np.zeros(n); cache = {}
    for at, name, gain in events:
        if name not in cache: cache[name] = make_sfx(name, seed)
        _add(mono, float(gain) * cache[name], float(at))
    return np.stack([mono, mono], axis=1).astype(np.float32)


def write_wav(path, x, sr=SR):
    """16-bit WAV. x is (n,) or (n, 2) float in -1..1."""
    x = np.clip(np.asarray(x, dtype=np.float64), -1.0, 1.0)
    ch = 1 if x.ndim == 1 else x.shape[1]
    with wave.open(path, 'wb') as w:
        w.setnchannels(ch); w.setsampwidth(2); w.setframerate(sr); w.writeframes((x * 32767.0).astype('<i2').tobytes())


def write_previews(folder, seconds=16.0):
    """Every bed and effect as a small mp3, for the dashboard's Sound page (the previews are made by the same code as the videos' sound, so they are exactly what a video gets)."""
    import os, subprocess, tempfile
    os.makedirs(folder, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        for kind, names, make in (('bed', BEDS, lambda n: make_bed(n, seconds)), ('sfx', SFX, make_sfx)):
            for n in names:
                wav = os.path.join(d, f'{kind}-{n}.wav'); write_wav(wav, make(n))
                subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', wav, '-codec:a', 'libmp3lame', '-b:a', '80k' if kind == 'bed' else '64k', os.path.join(folder, f'{kind}-{n}.mp3')], check=True)
    return sorted(os.listdir(folder))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--bed', choices=list(BEDS)); ap.add_argument('--sfx', choices=list(SFX)); ap.add_argument('--previews', help='write every bed and effect as an mp3 into this folder')
    ap.add_argument('--seconds', type=float, default=20.0); ap.add_argument('--out')
    a = ap.parse_args()
    if a.previews: print('wrote', ', '.join(write_previews(a.previews))); return
    if not a.out: raise SystemExit('Give --out.')
    if bool(a.bed) == bool(a.sfx): raise SystemExit('Give --bed or --sfx.')
    write_wav(a.out, make_bed(a.bed, a.seconds) if a.bed else make_sfx(a.sfx)); print('wrote', a.out)


if __name__ == '__main__':
    main()
