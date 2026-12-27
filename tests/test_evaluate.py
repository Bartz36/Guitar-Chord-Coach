"""Tests for take filenames and scoring. No microphone or recordings needed."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

import evaluate
import listen
from audio_input import SAMPLE_RATE
from test_chords import VOICINGS, tones


class NameTests(unittest.TestCase):
    def test_round_trip(self):
        name = listen.take_name("G", "pick", 1, "livingroom", 1)
        self.assertEqual(name, "G_pick_s1_livingroom_01.wav")
        fields = listen.parse_name(name)
        self.assertEqual(fields["session"], 1)
        self.assertEqual(fields["location"], "livingroom")
        self.assertFalse(fields["rough"])
        self.assertTrue(listen.parse_name("D_finger_s2_den_03_rough.wav")["rough"])
        self.assertIsNone(listen.parse_name("notes.wav"))

    def test_numbers_never_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "G_pick_s1_den_04_rough.wav").touch()
            self.assertEqual(listen.next_number(folder, "G", "pick", 1, "den"), 5)
            self.assertEqual(listen.next_number(folder, "G", "pick", 2, "den"), 1)


class ScoringTests(unittest.TestCase):
    def results(self, labels_until):
        """Build (time, label) pairs every 0.1 s from [(end_time, label), ...]."""
        out = []
        for i in range(1, 61):
            t = i / 10
            out.append((t, next((l for end, l in labels_until if t <= end), None)))
        return out

    def test_perfect_take(self):
        score = evaluate.score_chord(self.results([(1.3, None), (9, "G")]), "G", 1.0)
        self.assertEqual(score["correct"], score["windows"])
        self.assertAlmostEqual(score["latency"], 0.4)
        self.assertEqual(score["changes"], 0)

    def test_dropout_counts_as_wrong_and_as_changes(self):
        labels = [(1.3, None), (3.0, "G"), (3.5, None), (9, "G")]
        score = evaluate.score_chord(self.results(labels), "G", 1.0)
        self.assertLess(score["correct"], score["windows"])
        self.assertEqual(score["changes"], 2)

    def test_wrong_chord_never_arrives(self):
        score = evaluate.score_chord(self.results([(9, "C")]), "G", 1.0)
        self.assertEqual(score["correct"], 0)
        self.assertEqual(score["latency"], float("inf"))

    def test_whole_recording(self):
        quiet = np.zeros(SAMPLE_RATE, dtype=np.float32)
        signal = np.concatenate([quiet, tones(VOICINGS["G"], seconds=4.0)])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "G_pick_s1_den_01.wav"
            listen.save_wav(path, signal, SAMPLE_RATE)
            score = evaluate.score_take(path, listen.parse_name(path.name))
        self.assertEqual(score["correct"], score["windows"])
        self.assertLess(score["latency"], 0.7)

    def test_split_by_session_or_location(self):
        old = evaluate.TEST_SESSIONS, evaluate.TEST_LOCATIONS
        evaluate.TEST_SESSIONS, evaluate.TEST_LOCATIONS = {2}, {"kitchen"}
        try:
            take = lambda s, l: {"session": s, "location": l}
            self.assertFalse(evaluate.is_test(take(1, "den")))
            self.assertTrue(evaluate.is_test(take(2, "den")))
            self.assertTrue(evaluate.is_test(take(1, "kitchen")))
        finally:
            evaluate.TEST_SESSIONS, evaluate.TEST_LOCATIONS = old


if __name__ == "__main__":
    unittest.main()
