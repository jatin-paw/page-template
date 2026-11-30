import os, re, shutil, subprocess, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
import mix, scenes as sc                 # neither needs numpy (mix loads the sounds only when it makes them)
try:
    import numpy as np
    import sounds
except ImportError:
    np = None
HAVE = bool(np) and shutil.which('ffmpeg') is not None
TOTAL = 12.0
PHRASES = [(0.5, 3.0), (3.6, 6.5), (7.2, 10.5)]
GAPS = [(3.1, 3.5), (6.7, 7.0), (10.7, 11.9)]
KINDS = ['hook', 'intro', 'story', 'story', 'outro']; SECS = [2.0, 2.5, 3.0, 3.0, 1.5]


def speech_like(path, rng):
    """A voice stand-in: syllable-modulated, band-limited noise in phrases with pauses, -20 dBFS RMS while speaking, 24 kHz mono."""
    sr = 24000; v = np.zeros(int(TOTAL * sr))
    for a, b in PHRASES:
        m = int((b - a) * sr); t = np.arange(m) / sr; x = rng.standard_normal(m); X = np.fft.rfft(x); f = np.fft.rfftfreq(m, 1 / sr)
        x = np.fft.irfft(X * ((f > 120) & (f < 3400)) / (1 + (f / 1500) ** 2), m) * (0.55 + 0.45 * np.sin(2 * np.pi * 4.2 * t)) ** 2 * np.minimum(1, np.minimum(t, (b - a) - t) / 0.05)
        v[int(a * sr):int(a * sr) + m] = x
    v *= 0.1 / np.sqrt(np.mean(v[v != 0] ** 2)); sounds.write_wav(path, v, sr)


def scenes():
    return [{'id': f's{i}', 'kind': k, 'seconds': d, 'media': None if k in ('intro', 'outro') else f'm{i}'} for i, (k, d) in enumerate(zip(KINDS, SECS), 1)]


def pcm(path):
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-f', 'f32le', '-ac', '1', '-ar', '44100', '-'], capture_output=True, check=True)
    return np.frombuffer(r.stdout, dtype=np.float32).astype(np.float64)


def rms_db(x, a, b):
    s = x[int(a * 44100):int(b * 44100)]; return 20 * np.log10(max(float(np.sqrt(np.mean(s ** 2))), 1e-9))


def loudness(path):
    r = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', '-i', path, '-af', 'ebur128=peak=true', '-f', 'null', '-'], capture_output=True, text=True).stderr
    return float(re.findall(r'I:\s+(-?[\d.]+) LUFS', r)[-1]), float(re.findall(r'Peak:\s+(-?[\d.]+) dBFS', r)[-1])


class Plain(unittest.TestCase):
    def test_nothing_is_added_unless_music_or_effects_are_asked_for(self):
        self.assertFalse(mix.wanted(None)); self.assertFalse(mix.wanted({})); self.assertFalse(mix.wanted({'music': 'off', 'sfx': False}))
        self.assertTrue(mix.wanted({'music': 'calm'})); self.assertTrue(mix.wanted({'music': 'off', 'sfx': True})); self.assertTrue(mix.wanted({'music': 'custom'}))

    def test_the_filter_graph_matches_what_is_asked(self):
        both = mix.filter_graph(True, True, 'medium'); self.assertIn('sidechaincompress', both); self.assertIn('volume=-13.0dB', both); self.assertIn('amix=inputs=3', both)
        bed = mix.filter_graph(True, False, 'high'); self.assertNotIn('volume=', bed); self.assertIn('amix=inputs=2', bed); self.assertIn(f"loudnorm=I={mix.VOICE_LUFS + mix.LEVEL_DB['high']}", bed)
        fx = mix.filter_graph(False, True); self.assertNotIn('sidechaincompress', fx); self.assertIn('amix=inputs=2', fx)
        for g in (both, bed, fx): self.assertIn('level=disabled', g, "the limiter's auto-level would push the peaks back to 0 dBFS")
        self.assertLess(mix.LEVEL_DB['low'], mix.LEVEL_DB['medium']); self.assertLess(mix.LEVEL_DB['medium'], mix.LEVEL_DB['high']); self.assertLess(mix.LEVEL_DB['high'], -5)

    @unittest.skipUnless(HAVE, 'needs numpy and ffmpeg')
    def test_music_off_and_no_effects_leaves_the_voice_alone(self):
        with tempfile.TemporaryDirectory() as d: self.assertIsNone(mix.mix('x.wav', scenes(), {'music': 'off'}, d, None, lambda m: None))

    @unittest.skipUnless(HAVE, 'needs numpy and ffmpeg')
    def test_your_own_music_without_a_link_is_said_plainly(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(RuntimeError) as e: mix.mix('x.wav', scenes(), {'music': 'custom'}, d, None, lambda m: None)
        self.assertIn('no link', str(e.exception))


@unittest.skipUnless(HAVE, 'needs numpy and ffmpeg')
class Mixed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp(); cls.voice = os.path.join(cls.d, 'voice.wav'); speech_like(cls.voice, np.random.default_rng(5))
        cls.voice_pcm = pcm(cls.voice)

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.d, ignore_errors=True)

    def run_mix(self, sound, download=None):
        return mix.mix(self.voice, scenes(), sound, self.d, download, lambda m: None)

    def test_every_bed_gives_a_stereo_soundtrack_of_exactly_the_video_length_at_a_steady_loudness_and_safe_peak(self):
        for bed in sounds.BEDS:
            out = self.run_mix({'music': bed, 'level': 'medium', 'sfx': True}); probe = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=sample_rate,channels:format=duration', '-of', 'csv=p=0', out], capture_output=True, text=True).stdout.split()
            self.assertEqual(probe[0], '44100,2', bed); self.assertAlmostEqual(float(probe[1]), TOTAL, delta=0.05, msg=bed)
            lufs, peak = loudness(out)
            self.assertAlmostEqual(lufs, -15.0, delta=1.0, msg=f'{bed}: steady loudness'); self.assertLessEqual(peak, -1.0, f'{bed}: true peak must stay under -1 dBFS')

    def test_the_music_gets_quieter_while_the_voice_speaks(self):
        sounds.write_wav(os.path.join(self.d, 'bed_t.wav'), sounds.make_bed('calm', TOTAL))
        g = f"[0:a]{mix.FORMAT},loudnorm=I={mix.VOICE_LUFS}:TP=-1.5:LRA=11,{mix.FORMAT},asplit=2[v][vk];[v]anullsink;[1:a]loudnorm=I={mix.VOICE_LUFS + mix.LEVEL_DB['medium']}:TP=-3:LRA=11,{mix.FORMAT}[b0];[b0][vk]{mix.DUCK}[bd]"
        out = os.path.join(self.d, 'bd.wav'); subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', self.voice, '-i', os.path.join(self.d, 'bed_t.wav'), '-filter_complex', g, '-map', '[bd]', '-t', str(TOTAL), '-ar', '44100', '-ac', '2', out], check=True)
        bd = pcm(out); speaking = np.mean([rms_db(bd, a + 0.3, b - 0.1) for a, b in PHRASES]); gaps = np.mean([rms_db(bd, a, b) for a, b in GAPS])
        self.assertGreaterEqual(gaps - speaking, 6.0, 'it must duck by at least 6 dB'); self.assertLessEqual(gaps - speaking, 14.0, 'and not pump the music out completely')

    def test_the_voice_stays_well_above_the_music_at_every_level(self):
        for level, minimum in (('low', 20.0), ('medium', 17.0), ('high', 12.0)):
            y = pcm(self.run_mix({'music': 'upbeat', 'level': level}))
            speaking = np.mean([rms_db(y, a + 0.3, b - 0.3) for a, b in PHRASES]); music_gap = np.mean([rms_db(y, a, b) for a, b in GAPS])
            self.assertGreaterEqual(speaking - music_gap, minimum, f'{level}: the music in the gaps must sit at least {minimum} dB under the voice')

    def test_the_levels_are_ordered_low_medium_high(self):
        gap = lambda lv: np.mean([rms_db(pcm(self.run_mix({'music': 'calm', 'level': lv})), a, b) for a, b in GAPS])
        lo, me, hi = gap('low'), gap('medium'), gap('high'); self.assertLess(lo + 2.0, me); self.assertLess(me + 2.0, hi)

    def test_the_effects_land_where_the_timeline_says_and_nowhere_else(self):
        ev = sc.sfx_events(scenes()); self.assertTrue(ev)
        ref = os.path.join(self.d, 'ref.wav'); subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', self.voice, '-filter_complex', mix.filter_graph(False, False), '-map', '[out]', '-t', str(TOTAL), '-ar', '44100', '-ac', '2', ref], check=True)
        d = pcm(self.run_mix({'music': 'off', 'sfx': True})) - pcm(ref); near = np.zeros(len(d), bool)
        for t, n, g in ev: near[int(max(0, t - 0.1) * 44100):int((t + {'bell': 3.0, 'pop': 0.3, 'whoosh': 0.7}[n]) * 44100)] = True
        self.assertGreater(float(np.sum(d[near] ** 2) / np.sum(d ** 2)), 0.99)

    def test_your_own_track_is_repeated_to_fit_cut_to_length_and_faded(self):
        short = os.path.join(self.d, 'short.wav'); sounds.write_wav(short, sounds.make_bed('calm', 4.0))          # 4 s track for a 12 s video
        def fetch(url, dest): shutil.copy(short, dest)
        out = self.run_mix({'music': 'custom', 'musicUrl': 'https://example.test/track.wav', 'level': 'high'}, fetch)
        self.assertAlmostEqual(float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', out], capture_output=True, text=True).stdout), TOTAL, delta=0.05)
        bed = pcm(os.path.join(self.d, 'bed.wav')); self.assertAlmostEqual(len(bed) / 44100, TOTAL, delta=0.05); self.assertLess(float(np.abs(bed[-300:]).max()), 0.02, 'faded out at the end')
        self.assertGreater(rms_db(bed, 8.0, 10.0), -50, 'the repeat is really there (not silence after the 4 s track ended)')


if __name__ == '__main__':
    unittest.main()
