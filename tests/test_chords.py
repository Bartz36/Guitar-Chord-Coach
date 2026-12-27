"""Tests with generated tones. Run: python -m unittest discover tests"""

import unittest

import numpy as np

import chords
from audio_input import SAMPLE_RATE, WINDOW_SIZE

# Frequencies (Hz) of the strings that ring in each open chord shape.
VOICINGS = {
    "G": [98.00, 123.47, 146.83, 196.00, 246.94, 392.00],
    "C": [130.81, 164.81, 196.00, 261.63, 329.63],
    "D": [146.83, 220.00, 293.66, 369.99],
}


def tones(freqs, seconds=1.0, volume=0.3):
    """Notes with a few overtones each, a rough stand-in for strings."""
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    signal = sum(
        np.sin(2 * np.pi * f * k * t) / k**2 for f in freqs for k in (1, 2, 3, 4)
    )
    return (volume * signal / np.max(np.abs(signal))).astype(np.float32)


def classify(signal):
    return chords.classify(signal[:WINDOW_SIZE], SAMPLE_RATE)


class ChromaTests(unittest.TestCase):
    def test_single_notes_land_in_the_right_bin(self):
        # Includes low notes, where FFT bins are coarsest.
        for freq, name in [(82.41, "E"), (98.0, "G"), (110.0, "A"), (440.0, "A")]:
            t = np.arange(WINDOW_SIZE) / SAMPLE_RATE
            notes = chords.chroma(np.sin(2 * np.pi * freq * t), SAMPLE_RATE)
            self.assertEqual(chords.NOTE_NAMES[int(np.argmax(notes))], name, freq)


class ClassifyTests(unittest.TestCase):
    def test_each_chord(self):
        for name, freqs in VOICINGS.items():
            self.assertEqual(classify(tones(freqs)), name)

    def test_quiet_chord_is_still_found(self):
        self.assertEqual(classify(tones(VOICINGS["C"], volume=0.05)), "C")

    def test_silence(self):
        self.assertIsNone(classify(np.zeros(WINDOW_SIZE, dtype=np.float32)))

    def test_white_noise(self):
        noise = np.random.default_rng(0).normal(0, 0.1, WINDOW_SIZE)
        self.assertIsNone(classify(noise.astype(np.float32)))

    def test_single_note_is_not_a_chord(self):
        self.assertIsNone(classify(tones([196.0])))


class SmootherTests(unittest.TestCase):
    def test_one_odd_result_does_not_change_the_label(self):
        smoother = chords.Smoother(length=5, votes=4)
        labels = [smoother.update(x) for x in ["G", "G", "G", "G", "C", "G"]]
        self.assertEqual(labels, [None, None, None, "G", "G", "G"])

    def test_label_changes_after_enough_votes(self):
        smoother = chords.Smoother(length=5, votes=4)
        for x in ["G"] * 5 + ["C"] * 3:
            self.assertNotEqual(smoother.update(x), "C")
        self.assertEqual(smoother.update("C"), "C")


class DetectTakeTests(unittest.TestCase):
    def test_silence_then_chord(self):
        silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
        signal = np.concatenate([silence, tones(VOICINGS["D"], seconds=2.0)])
        results = chords.detect_take(signal, SAMPLE_RATE)
        self.assertTrue(all(label is None for t, label in results if t <= 1.0))
        self.assertTrue(all(label == "D" for t, label in results if t >= 1.5))


if __name__ == "__main__":
    unittest.main()
