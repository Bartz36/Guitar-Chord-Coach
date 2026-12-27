"""Chord detection from audio samples. Pure NumPy, no microphone needed."""

from collections import Counter, deque

import numpy as np

from audio_input import WINDOW_SIZE

HOP_SIZE = 2048  # new samples between two analyses, about 46 ms

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
CHORDS = {
    "G": ("G", "B", "D"),
    "C": ("C", "E", "G"),
    "D": ("D", "F#", "A"),
}

# Starting guesses. Tune them on the tuning takes only.
MIN_FREQ = 70.0  # Hz, just below the low E string (82 Hz)
MAX_FREQ = 1200.0  # Hz
PEAK_FLOOR = 0.05  # ignore peaks under this fraction of the strongest one
MIN_RMS = 0.01  # quieter than this is silence
MIN_SCORE = 0.75  # how well the notes must match a chord, 0 to 1
MIN_MARGIN = 0.05  # how far the best chord must beat the second best
SMOOTH_LENGTH = 5  # recent results that vote
SMOOTH_VOTES = 4  # votes needed to change the shown label


def chroma(window, sample_rate):
    """Return 12 numbers: how strong each note (C to B) is, in any octave."""
    # The Hann window fades both ends, which reduces smearing in the FFT.
    spectrum = np.abs(np.fft.rfft(window * np.hanning(len(window))))

    # Peaks are bins louder than both neighbours.
    left, mid, right = spectrum[:-2], spectrum[1:-1], spectrum[2:]
    is_peak = (mid > left) & (mid >= right) & (mid > PEAK_FLOOR * spectrum.max())
    bins = np.nonzero(is_peak)[0] + 1

    # FFT bins are 5.4 Hz apart, about one semitone for low notes. Fitting a
    # parabola through each peak and its neighbours locates it more precisely.
    a, b, c = (np.log(spectrum[bins + i] + 1e-12) for i in (-1, 0, 1))
    offset = 0.5 * (a - c) / (a - 2 * b + c - 1e-12)
    freqs = (bins + offset) * sample_rate / len(window)

    keep = (freqs >= MIN_FREQ) & (freqs <= MAX_FREQ)
    # MIDI note numbers count semitones, with A = 440 Hz being 69.
    midi = np.round(69 + 12 * np.log2(freqs[keep] / 440.0)).astype(int)

    result = np.zeros(12)
    np.add.at(result, midi % 12, spectrum[bins[keep]])
    return result


def template(name):
    """12 numbers with a 1 for each note in the chord."""
    vector = np.zeros(12)
    for note in CHORDS[name]:
        vector[NOTE_NAMES.index(note)] = 1.0
    return vector


def match(notes):
    """Return the best chord name for a chroma vector, or None."""
    norm = np.linalg.norm(notes)
    if norm == 0:
        return None
    # Cosine similarity: compares the shape of the vectors, not loudness.
    scores = {
        name: float(notes @ template(name)) / (norm * np.linalg.norm(template(name)))
        for name in CHORDS
    }
    ranked = sorted(scores, key=scores.get, reverse=True)
    best = scores[ranked[0]]
    second = scores[ranked[1]] if len(ranked) > 1 else 0.0
    if best < MIN_SCORE or best - second < MIN_MARGIN:
        return None
    return ranked[0]


def rms(samples):
    """Root mean square, a measure of loudness."""
    return float(np.sqrt(np.mean(np.square(samples)))) if len(samples) else 0.0


def classify(window, sample_rate):
    """Label one window on its own, without smoothing."""
    if rms(window) < MIN_RMS:
        return None
    return match(chroma(window, sample_rate))


class Smoother:
    """Change the label only when most recent results agree (stops flicker)."""

    def __init__(self, length=SMOOTH_LENGTH, votes=SMOOTH_VOTES):
        self.votes = votes
        self.recent = deque(maxlen=length)
        self.label = None

    def update(self, raw):
        self.recent.append(raw)
        candidate, count = Counter(self.recent).most_common(1)[0]
        if count >= self.votes:
            self.label = candidate
        return self.label


def detect_take(samples, sample_rate):
    """Run a whole recording through the detector, as if it were live.

    Returns a list of (time in seconds at the end of the window, label).
    """
    smoother = Smoother()
    results = []
    for end in range(WINDOW_SIZE, len(samples) + 1, HOP_SIZE):
        window = samples[end - WINDOW_SIZE : end]
        label = smoother.update(classify(window, sample_rate))
        results.append((end / sample_rate, label))
    return results
