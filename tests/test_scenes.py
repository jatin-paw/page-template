import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
import scenes as sc


def manifest(kinds, secs=2.0, pause=0.3, lead=0.25, tail=0.5):
    return {'lead': lead, 'tail': tail, 'sentences': [{'text': f'Sentence {i}.', 'pause': pause, 'seconds': secs, 'kind': k} for i, k in enumerate(kinds, 1)]}


class SceneList(unittest.TestCase):
    def test_one_scene_per_sentence_with_lead_and_tail(self):
        out = sc.scene_list(manifest(['hook', 'story', 'story']), {})
        self.assertEqual([s['kind'] for s in out], ['hook', 'story', 'story'])
        self.assertEqual([s['id'] for s in out], ['s1', 's2', 's3'])
        self.assertAlmostEqual(out[0]['seconds'], 2.0 + 0.3 + 0.25)          # the first scene carries the lead-in
        self.assertAlmostEqual(out[1]['seconds'], 2.3)
        self.assertAlmostEqual(out[2]['seconds'], 2.3 + 0.5)                  # the last scene carries the tail

    def test_consecutive_card_sentences_become_one_card_with_the_card_text(self):
        out = sc.scene_list(manifest(['story', 'intro', 'intro', 'story', 'outro', 'outro']), {'intro': 'Amo Patan\nEP 05', 'outro': 'Follow @amo'})
        self.assertEqual([s['kind'] for s in out], ['story', 'intro', 'story', 'outro'])
        self.assertEqual(out[1]['text'], 'Amo Patan\nEP 05')
        self.assertAlmostEqual(out[1]['seconds'], 4.6)                        # two sentences + their pauses
        self.assertEqual(out[3]['text'], 'Follow @amo')

    def test_a_card_the_page_has_no_text_for_is_an_ordinary_scene(self):
        out = sc.scene_list(manifest(['intro', 'story']), {'intro': '   '})
        self.assertEqual([s['kind'] for s in out], ['story', 'story'])

    def test_total_length_equals_the_voice(self):
        m = manifest(['hook', 'intro', 'story', 'story', 'outro'])
        total = sum(s['seconds'] for s in sc.scene_list(m, {'intro': 'a', 'outro': 'b'}))
        self.assertAlmostEqual(total, m['lead'] + m['tail'] + 5 * 2.3, places=2)

    def test_a_very_long_script_is_merged_down_and_cards_are_never_merged(self):
        kinds = ['intro'] + ['story'] * 90 + ['outro']
        out = sc.scene_list(manifest(kinds), {'intro': 'i', 'outro': 'o'})
        self.assertLessEqual(len(out), sc.MAX_SCENES)
        self.assertEqual(out[0]['kind'], 'intro'); self.assertEqual(out[-1]['kind'], 'outro')
        self.assertAlmostEqual(sum(s['seconds'] for s in out), 0.25 + 0.5 + 92 * 2.3, places=1)
        self.assertEqual(len({s['id'] for s in out}), len(out))


class Assign(unittest.TestCase):
    pool = [{'id': 'm1', 'type': 'image'}, {'id': 'm2', 'type': 'video', 'duration': 20.0}, {'id': 'm3', 'type': 'image'}]

    def test_media_go_on_the_story_scenes_in_sequence_and_cards_get_none(self):
        s = sc.scene_list(manifest(['intro', 'story', 'story', 'story', 'outro']), {'intro': 'i', 'outro': 'o'})
        sc.auto_assign(s, self.pool)
        self.assertEqual([x['media'] for x in s], [None, 'm1', 'm2', 'm3', None])

    def test_a_clip_used_by_several_scenes_moves_on_through_itself(self):
        pool = [{'id': 'm1', 'type': 'video', 'duration': 30.0}]
        s = sc.auto_assign(sc.scene_list(manifest(['story'] * 4, secs=4.7), {}), pool)
        starts = [x['start'] for x in s]
        self.assertEqual(starts[0], 0.0)
        self.assertEqual(starts, sorted(starts))
        self.assertTrue(all(b - a > 4 for a, b in zip(starts, starts[1:])))   # each scene picks up where the last stopped
        self.assertTrue(all(x['zoom'] == 'none' for x in s))                  # footage plays as it is

    def test_the_start_wraps_before_the_end_of_a_short_clip(self):
        pool = [{'id': 'm1', 'type': 'video', 'duration': 5.0}]
        s = sc.auto_assign(sc.scene_list(manifest(['story'] * 3, secs=3.7), {}), pool)
        self.assertTrue(all(x['start'] < 5.0 for x in s))
        self.assertTrue(all(5.0 - x['start'] >= 1.0 or x['start'] == 0.0 for x in s))

    def test_pictures_alternate_push_in_and_pull_out(self):
        pool = [{'id': f'm{i}', 'type': 'image'} for i in range(1, 5)]
        s = sc.auto_assign(sc.scene_list(manifest(['story'] * 4), {}), pool)
        self.assertEqual([x['zoom'] for x in s], ['in', 'out', 'in', 'out'])
        self.assertEqual([x['media'] for x in s], ['m1', 'm2', 'm3', 'm4'])

    def test_more_media_than_scenes_are_spread_and_never_repeat(self):
        pool = [{'id': f'm{i}', 'type': 'image'} for i in range(1, 11)]
        s = sc.auto_assign(sc.scene_list(manifest(['story'] * 4), {}), pool)
        picked = [x['media'] for x in s]
        self.assertEqual(len(set(picked)), 4)
        self.assertEqual(picked, sorted(picked, key=lambda i: int(i[1:])))


class Match(unittest.TestCase):
    pool = [{'id': 'm1', 'name': 'a.jpg', 'type': 'image', 'path': '/x/a.jpg'}, {'id': 'm2', 'name': 'b.mp4', 'type': 'video', 'path': '/x/b.mp4'}]

    def test_media_are_found_by_file_name_even_if_the_ids_changed(self):
        found = sc.match_media([{'id': 'm7', 'name': 'b.mp4', 'type': 'video'}, {'id': 'm9', 'name': 'a.jpg', 'type': 'image'}], self.pool)
        self.assertEqual(found['m7']['path'], '/x/b.mp4'); self.assertEqual(found['m9']['path'], '/x/a.jpg')

    def test_a_missing_file_is_said_plainly(self):
        with self.assertRaises(RuntimeError) as e:
            sc.match_media([{'id': 'm1', 'name': 'gone.mp4', 'type': 'video'}], self.pool)
        self.assertIn('gone.mp4', str(e.exception)); self.assertIn('Make the plan again', str(e.exception))

    def test_a_file_that_changed_type_counts_as_missing(self):
        with self.assertRaises(RuntimeError):
            sc.match_media([{'id': 'm1', 'name': 'b.mp4', 'type': 'image'}], self.pool)


class Build(unittest.TestCase):
    def test_edits_carry_over_by_scene_id_but_never_onto_cards(self):
        fresh = sc.scene_list(manifest(['intro', 'story', 'story']), {'intro': 'i'})
        saved = [{'id': 's1', 'kind': 'intro', 'media': 'm5', 'speed': 2, 'start': 3, 'zoom': 'out'}, {'id': 's2', 'kind': 'story', 'media': 'm2', 'speed': 0.5, 'start': 4.5, 'zoom': 'none'}]
        out = sc.merge_edits(fresh, saved)
        self.assertIsNone(out[0]['media']); self.assertEqual(out[1]['media'], 'm2'); self.assertEqual(out[1]['speed'], 0.5)
        self.assertIsNone(out[2]['media'])

    def test_build_list_resolves_files_and_clamps_the_speed(self):
        scenes = [{'id': 's1', 'kind': 'intro', 'text': 'x', 'seconds': 2, 'media': None}, {'id': 's2', 'kind': 'story', 'text': 'T', 'seconds': 3, 'media': 'm1', 'speed': 99, 'start': 1.5, 'zoom': 'sideways'}]
        out = sc.build_list(scenes, {'m1': {'path': '/x/b.mp4', 'type': 'video', 'duration': 8}}, {'intro': 'Card text'})
        self.assertEqual(out[0], {'type': 'card', 'kind': 'intro', 'seconds': 2, 'text': 'Card text'})
        self.assertEqual((out[1]['type'], out[1]['path'], out[1]['speed'], out[1]['start'], out[1]['zoom']), ('video', '/x/b.mp4', 4.0, 1.5, 'in'))

    def test_a_scene_without_media_stops_the_build_with_its_number(self):
        with self.assertRaises(RuntimeError) as e:
            sc.build_list([{'id': 's3', 'kind': 'story', 'text': 'T', 'seconds': 3, 'media': None}], {}, {})
        self.assertIn('Scene 3', str(e.exception))

    def test_natural_order(self):
        names = ['10.jpg', '2.jpg', 'B.jpg', 'a.jpg', '1.jpg']
        self.assertEqual(sorted(names, key=sc.natural_key), ['1.jpg', '2.jpg', '10.jpg', 'a.jpg', 'B.jpg'])

class SoundEffects(unittest.TestCase):
    def sc(self, kinds, secs, media):
        return [{'id': f's{i}', 'kind': k, 'seconds': d, 'media': m} for i, (k, d, m) in enumerate(zip(kinds, secs, media), 1)]

    def test_events_are_exactly_where_they_should_be(self):
        scenes = self.sc(['hook', 'hook', 'intro', 'story', 'story', 'story', 'outro'], [2.5, 2.5, 3.0, 2.5, 3.0, 3.0, 2.0], ['m1', 'm1', None, 'm2', 'm3', 'm3', None])
        got = [(round(t, 2), n) for t, n, _ in sc.sfx_events(scenes)]
        # cuts: s4 starts at 8.0 (after a card: no whoosh), s5 at 10.5 (m2 -> m3: whoosh 0.34 early), s6 at 13.5 (same picture: none), outro at 16.5 (pop); intro at 5.0 (bell)
        self.assertEqual(got, [(5.0, 'bell'), (10.16, 'whoosh'), (16.5, 'pop')])

    def test_no_whoosh_between_scenes_that_show_the_same_picture_or_right_after_a_card(self):
        scenes = self.sc(['story', 'story', 'story'], [2.0, 2.0, 2.0], ['m1', 'm1', 'm1'])
        self.assertEqual(sc.sfx_events(scenes), [])

    def test_a_whoosh_never_starts_before_the_video_does(self):
        scenes = self.sc(['story', 'story'], [0.2, 2.0], ['m1', 'm2'])
        self.assertEqual([t for t, n, _ in sc.sfx_events(scenes) if n == 'whoosh'], [0.0])


if __name__ == '__main__':
    unittest.main()
