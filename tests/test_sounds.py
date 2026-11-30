import os, sys, tempfile, unittest, wave
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
try:
    import numpy as np
    import sounds as S
except ImportError:                       # numpy is installed on the runners (it comes with faster-whisper); a machine without it just skips
    np = None


def db(x): return 20 * np.log10(max(float(x), 1e-9))


@unittest.skipUnless(np, 'needs numpy')
class Beds(unittest.TestCase):
    def test_every_bed_has_exactly_the_length_asked_and_is_clean(self):
        for name in S.BEDS:
            x = S.make_bed(name, 12.0)
            self.assertEqual(x.shape, (int(12.0 * S.SR), 2), name); self.assertEqual(x.dtype, np.float32)
            self.assertTrue(np.isfinite(x).all(), name)
            self.assertLessEqual(float(np.max(np.abs(x))), 0.85, f'{name}: peak must leave headroom')
            self.assertLess(abs(float(x.mean())), 0.01, f'{name}: no DC offset')
            self.assertGreater(db(np.sqrt(np.mean(x[S.SR * 3:S.SR * 9] ** 2))), -35, f'{name}: not silent')

    def test_the_same_request_gives_the_same_sound_and_beds_differ_from_each_other(self):
        for name in S.BEDS: self.assertTrue(np.array_equal(S.make_bed(name, 6.0), S.make_bed(name, 6.0)), name)
        a, b = S.make_bed('temple', 6.0), S.make_bed('calm', 6.0); self.assertFalse(np.allclose(a, b))
        self.assertFalse(np.array_equal(S.make_bed('temple', 6.0, seed=1), S.make_bed('temple', 6.0, seed=2)))

    def test_beds_fade_in_and_out_so_there_is_never_a_click(self):
        for name in S.BEDS:
            x = S.make_bed(name, 10.0)
            self.assertLess(float(np.abs(x[:100]).max()), 0.01, name); self.assertLess(float(np.abs(x[-100:]).max()), 0.01, name)
            self.assertGreater(float(np.abs(x[S.SR * 4:S.SR * 5]).max()), 0.1, f'{name}: but it plays in the middle')

    def test_a_very_short_video_still_gets_a_bed_and_an_unknown_name_is_refused(self):
        self.assertEqual(S.make_bed('calm', 0.5).shape[0], int(3.0 * S.SR), 'at least 3 seconds (the loudness filter needs them)')
        with self.assertRaises(ValueError): S.make_bed('nope', 5)

    def test_the_temple_bed_is_built_on_the_tanpura_notes(self):
        x = S.make_bed('temple', 20.0).mean(axis=1)[S.SR * 3:S.SR * 15]
        spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))); f = np.fft.rfftfreq(len(x), 1 / S.SR)
        band = lambda lo, hi: spec[(f > lo) & (f < hi)].max()
        for note, hz in (('Sa', 130.81), ('Pa', 196.0), ('Sa high', 261.63)): self.assertGreater(band(hz - 3, hz + 3), 5 * np.median(spec[(f > 100) & (f < 400)]), note)


@unittest.skipUnless(np, 'needs numpy')
class Effects(unittest.TestCase):
    def test_each_effect_is_clean_normalised_and_the_length_we_expect(self):
        for name, secs in (('whoosh', 0.55), ('bell', 2.8), ('pop', 0.14)):
            x = S.make_sfx(name); self.assertEqual(len(x), int(secs * S.SR), name); self.assertTrue(np.isfinite(x).all())
            self.assertAlmostEqual(float(np.max(np.abs(x))), 0.9, delta=0.01, msg=name); self.assertTrue(np.array_equal(x, S.make_sfx(name)), name)
        with self.assertRaises(ValueError): S.make_sfx('nope')

    def test_the_bell_rings_at_its_note_and_the_whoosh_sweeps_up(self):
        b = S.make_sfx('bell'); spec = np.abs(np.fft.rfft(b)); f = np.fft.rfftfreq(len(b), 1 / S.SR)
        self.assertAlmostEqual(float(f[np.argmax(spec)]), 523.25, delta=3)
        w = S.make_sfx('whoosh'); third = len(w) // 3
        centroid = lambda y: float((np.abs(np.fft.rfft(y)) * np.fft.rfftfreq(len(y), 1 / S.SR)).sum() / (np.abs(np.fft.rfft(y)).sum() + 1e-9))
        self.assertGreater(centroid(w[2 * third - third // 2:3 * third]), centroid(w[:third]) * 1.5, 'a whoosh rises in pitch')

    def test_the_effects_track_puts_each_effect_where_it_was_told_and_nowhere_else(self):
        tr = S.sfx_track([(1.0, 'pop', 1.0), (3.0, 'bell', 0.5)], 6.0)
        self.assertEqual(tr.shape, (int(6.0 * S.SR), 2)); self.assertTrue(np.array_equal(tr[:, 0], tr[:, 1]))
        energy = lambda a, b: float(np.sum(tr[int(a * S.SR):int(b * S.SR), 0] ** 2))
        self.assertEqual(energy(0, 0.99), 0.0); self.assertGreater(energy(1.0, 1.2), 0.0); self.assertEqual(energy(1.3, 2.99), 0.0)
        self.assertGreater(energy(3.0, 5.8), 0.0)
        self.assertAlmostEqual(float(np.max(np.abs(tr[int(3.0 * S.SR):]))), 0.45, delta=0.02, msg='the gain scales it')

    def test_an_effect_that_runs_past_the_end_is_cut_not_an_error(self):
        tr = S.sfx_track([(5.8, 'bell', 1.0)], 6.0); self.assertEqual(len(tr), int(6.0 * S.SR))

    def test_wav_files_roundtrip_and_never_wrap_around_on_overload(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'a.wav'); S.write_wav(p, np.array([[0.0, 2.0], [-3.0, 0.5]]))
            with wave.open(p) as w: self.assertEqual((w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()), (2, 2, 44100, 2))
            raw = np.frombuffer(wave.open(p).readframes(2), dtype='<i2'); self.assertEqual(list(raw), [0, 32767, -32767, 16383])


if __name__ == '__main__':
    unittest.main()
