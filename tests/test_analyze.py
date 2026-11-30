import json, os, shutil, subprocess, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
import analyze as A

HAVE_FFMPEG = shutil.which('ffmpeg') is not None


class Fake(A.Steps):
    """Small stand-ins for the models, so everything around them is checked without downloading any."""
    def __init__(self, lang='gu', lines=None, screen=None, shown=None, translator=True, fail=()):
        self.lang = lang; self.lines = lines if lines is not None else [(0.2, 2.1, 'નમસ્કાર મિત્રો'), (2.4, 5.0, 'આજે આપણે વાત કરીશું')]
        self.screen = screen if screen is not None else ['', 'આસ્થાનો અમીરસ', 'આસ્થાનો અમીરસ', '| ~ .', 'Follow now', '', '']
        self.shown_text = shown if shown is not None else ['A temple gate at dusk.', 'People at the river.']; self.has_translator = translator; self.fail = set(fail)
        self.calls = {'hear': 0, 'read': 0, 'translator': 0, 'describe': 0, 'translate': 0}; self.read_i = 0

    def hear(self, video, lang, model, tmp):
        self.calls['hear'] += 1; self.model = model
        if 'hear' in self.fail: raise RuntimeError('no audio stream')
        return self.lang, self.lines

    def read(self, frame, langs, tmp):
        self.calls['read'] += 1; self.langs = langs
        if 'read' in self.fail: raise RuntimeError('tesseract is not installed')
        t = self.screen[self.read_i % len(self.screen)]; self.read_i += 1; return t

    def translator(self):
        self.calls['translator'] += 1
        if 'translator' in self.fail or not self.has_translator: raise RuntimeError('out of memory')
        def tr(text, src, tgt='eng_Latn'):
            self.calls['translate'] += 1
            if 'translate' in self.fail: raise RuntimeError('boom')
            return f'[{src}] {text}'
        return tr

    def describe(self, frames):
        self.calls['describe'] += 1
        if 'describe' in self.fail: raise RuntimeError('ComfyUI is not running')
        return [self.shown_text[i % len(self.shown_text)] for i in range(len(frames))]


class Pure(unittest.TestCase):
    def test_how_often_a_frame_is_taken(self):
        self.assertEqual(A.frame_every(52), 6.0); self.assertEqual(A.frame_every(300), 25.0); self.assertEqual(A.frame_every(10), 6.0); self.assertEqual(A.frame_every(0), 6.0)
        self.assertLessEqual(300 / A.frame_every(300), A.MAX_FRAMES)

    def test_screen_text_noise_is_dropped_and_real_text_kept(self):
        self.assertEqual(A.clean_screen_text('| ~ .\n  ,,\n--'), '')
        self.assertEqual(A.clean_screen_text('  આસ્થાનો   અમીરસ  \n~~ . ~\nFollow now |'), 'આસ્થાનો અમીરસ\nFollow now')
        self.assertEqual(A.clean_screen_text('Hello there\nHello there'), 'Hello there', 'a repeated line is kept once')
        self.assertEqual(A.clean_screen_text('a b\n1234 5678'), '', 'fewer than three letters, or mostly digits, is noise')
        self.assertEqual(A.clean_screen_text(''), ''); self.assertEqual(A.clean_screen_text(None), '')

    def test_gujarati_and_hindi_lines_full_of_vowel_signs_are_kept(self):
        # exactly what Tesseract read on a real series card (the digits of "EP:05" came out as Devanagari digits): the line with them is kept, none of the words is lost
        raw = 'નમસ્કાર! સ્વાગત છે તમારું\nપાટણની સિરીઝ\n"આસ્થાનો અમીરસ" ६7:05\nમાં'
        clean = A.clean_screen_text(raw)
        for word in ('નમસ્કાર! સ્વાગત છે તમારું', 'પાટણની સિરીઝ', 'આસ્થાનો અમીરસ'): self.assertIn(word, clean)
        self.assertEqual(A.clean_screen_text('नमस्ते दोस्तों\nआज की कहानी'), 'नमस्ते दोस्तों\nआज की कहानी')
        self.assertEqual(A.clean_screen_text('ા ા ા ો ં'), '', 'a few lone signs are still noise')

    def test_a_caption_that_stays_on_screen_is_listed_once(self):
        got = A.new_screen_text([(0, ''), (6, 'Temple gate'), (12, 'Temple gate'), (18, 'Gate'), (24, 'The river bank'), (30, 'The river bank ')])
        self.assertEqual(got, [(6, 'Temple gate'), (24, 'The river bank')])

    def test_the_markdown_report(self):
        r = A.build_report('ref.mp4', 52.3, 'gu', [{'t': 0.2, 'text': 'નમસ્કાર', 'english': 'Hello'}], [{'t': 6.0, 'text': 'Follow now'}], [{'t': 0.0, 'text': 'A gate.'}], ['A note.'], 6.0)
        md = A.to_markdown(r)
        for part in ('# Analysis: ref.mp4', 'Spoken language: Gujarati · length 0:52', '> A note.', '## Said', '**0:00**  નમસ્કાર', '  → Hello', '## Written on screen', '**0:06**  Follow now', '## Shown', 'check it against the video'): self.assertIn(part, md)
        self.assertNotIn('## Shown', A.to_markdown(A.build_report('x.mp4', 5, 'en', [{'t': 0, 'text': 'Hi'}], [], [], [], 6.0)), 'an empty section is left out')


@unittest.skipUnless(HAVE_FFMPEG, 'needs ffmpeg')
class Around(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp(); cls.video = os.path.join(cls.d, 'ref.mp4')
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc2=size=320x240:rate=15:duration=40', '-f', 'lavfi', '-i', 'sine=frequency=300:duration=40', '-shortest', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', cls.video], check=True)

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.d, ignore_errors=True)

    def run_analysis(self, steps, **opts):
        say = []; work = tempfile.mkdtemp(dir=self.d)
        r = A.analyze(self.video, {'lang': 'auto', 'whisper': 'large-v3', 'ocr': 'guj+hin+eng', **opts}, steps, say.append, work); return r, say

    def test_the_length_and_the_frames_are_real(self):
        self.assertAlmostEqual(A.probe_seconds(self.video), 40.0, delta=0.2)
        frames = A.take_frames(self.video, 6.0, 12, os.path.join(self.d, 'f')); self.assertEqual(len(frames), 7); self.assertEqual([t for t, _ in frames][:3], [0.0, 6.0, 12.0]); self.assertTrue(all(os.path.getsize(p) > 500 for _, p in frames))

    def test_the_whole_report_comes_together(self):
        st = Fake(); r, say = self.run_analysis(st, describe=True)
        self.assertEqual((r['language'], r['every'], r['seconds'] > 39), ('gu', 6.0, True))
        self.assertEqual([x['text'] for x in r['said']], ['નમસ્કાર મિત્રો', 'આજે આપણે વાત કરીશું']); self.assertEqual(r['said'][0]['english'], '[guj_Gujr] નમસ્કાર મિત્રો', 'the spoken language is passed to the translator')
        self.assertEqual([x['text'] for x in r['written']], ['આસ્થાનો અમીરસ', 'Follow now'], 'noise dropped, a repeated caption listed once')
        self.assertIn('english', r['written'][0]); self.assertNotIn('english', r['written'][1], 'English text needs no translation')
        self.assertEqual(len(r['shown']), 7); self.assertEqual(r['shown'][0]['text'], 'A temple gate at dusk.'); self.assertEqual(r['notes'], [])
        self.assertEqual(st.model, 'large-v3'); self.assertEqual(st.langs, 'guj+hin+eng'); self.assertTrue(any('Speech read: 2 lines (gu)' in m for m in say))

    def test_the_pictures_are_described_only_when_asked(self):
        st = Fake(); r, _ = self.run_analysis(st); self.assertEqual(r['shown'], []); self.assertEqual(st.calls['describe'], 0)

    def test_an_english_video_is_never_translated_and_the_translation_model_is_never_loaded(self):
        st = Fake(lang='en', lines=[(0, 2, 'Hello everyone, welcome back.')], screen=['Welcome', ''], translator=True); r, _ = self.run_analysis(st)
        self.assertEqual(st.calls['translator'], 0); self.assertNotIn('english', r['said'][0])

    def test_when_nothing_needs_translating_the_model_is_not_loaded_even_if_the_language_is_unknown(self):
        st = Fake(lang=None, lines=[], screen=['']); r, _ = self.run_analysis(st); self.assertEqual(st.calls['translator'], 0)

    def test_one_step_failing_is_a_note_and_the_others_still_count(self):
        for step, note in (('hear', 'The speech step failed: no audio stream'), ('read', 'The reading step failed: tesseract is not installed'), ('translator', 'Translation is not available: out of memory')):
            r, _ = self.run_analysis(Fake(fail=[step])); self.assertIn(note, r['notes'], step)
            self.assertTrue(r['said'] or r['written'], f'{step}: something is still reported')
        r, _ = self.run_analysis(Fake(fail=['describe']), describe=True); self.assertIn('The picture description failed: ComfyUI is not running', r['notes']); self.assertTrue(r['said'])
        r, _ = self.run_analysis(Fake(fail=['hear'])); self.assertEqual(r['said'], []); self.assertEqual(r['language'], None)

    def test_a_line_that_cannot_be_translated_is_kept_without_english_and_said_once(self):
        r, _ = self.run_analysis(Fake(fail=['translate'])); self.assertTrue(all('english' not in x for x in r['said']))
        self.assertEqual(len([n for n in r['notes'] if n.startswith('A line could not be translated')]), 1)

    def test_a_long_video_is_cut_short_and_says_so(self):
        long_video = os.path.join(self.d, 'long.mp4')
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'color=c=black:s=160x120:r=1:d=420', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', long_video], check=True)
        st = Fake(); work = tempfile.mkdtemp(dir=self.d); r = A.analyze(long_video, {'lang': 'auto'}, st, lambda m: None, work)
        self.assertTrue(any('first 5 minutes of this 7-minute video' in n for n in r['notes'])); self.assertEqual(r['every'], 25.0)

    def test_the_number_of_translated_lines_is_capped_and_the_screen_text_comes_first(self):
        lines = [(i, i + 0.5, f'લાઇન {i}') for i in range(200)]; st = Fake(lines=lines); r, _ = self.run_analysis(st)
        said_en = sum(1 for x in r['said'] if 'english' in x); written_en = sum(1 for x in r['written'] if 'english' in x)
        self.assertEqual(len(r['said']), 200, 'every line is reported; only the translation is capped')
        self.assertEqual(written_en, 1, 'the text on screen was translated first')
        self.assertEqual(said_en + written_en, A.MAX_TRANSLATE); self.assertEqual(st.calls['translate'], A.MAX_TRANSLATE)


class RealOCR(unittest.TestCase):
    """The one model-backed step that can run anywhere: Tesseract on a card with Gujarati and English text (skipped without Tesseract and its Gujarati data)."""
    @unittest.skipUnless(shutil.which('tesseract') and 'guj' in subprocess.run(['tesseract', '--list-langs'], capture_output=True, text=True).stdout and os.path.exists('/usr/share/fonts') , 'needs tesseract with Gujarati')
    def test_a_card_with_gujarati_and_english_text_is_read(self):
        try:
            from PIL import Image, ImageDraw
            import render
        except Exception:
            self.skipTest('needs Pillow with raqm')
        with tempfile.TemporaryDirectory() as d:
            png = os.path.join(d, 'card.png')
            try: render.card_png('નમસ્કાર! સ્વાગત છે તમારું\nપાટણની સિરીઝ\n"આસ્થાનો અમીરસ" EP:05 માં\nFollow @aapnupatan', 1080, 1920, png, {})
            except SystemExit: self.skipTest('no Noto Gujarati font on this machine')
            text = A.clean_screen_text(A.Steps().read(png, 'guj+hin+eng', d))
            self.assertEqual(A.language.script_of(text), 'guj_Gujr', text)
            for word in ('નમસ્કાર', 'પાટણની', 'આસ્થાનો', 'Follow'): self.assertIn(word, text, 'a real card: the words survive reading and cleaning')


if __name__ == '__main__':
    unittest.main()
