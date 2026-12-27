"""Microphone input: keeps the newest samples, and can record a take."""

import threading

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 44100  # samples per second
WINDOW_SIZE = 8192  # samples analysed at once, about 0.19 s


class AudioInput:
    """Mono microphone stream.

    sounddevice calls _callback on its own audio thread each time a block of
    samples arrives. The main program reads the data from its own thread, so a
    lock guards everything the two share.
    """

    def __init__(self, sample_rate=SAMPLE_RATE, window_size=WINDOW_SIZE):
        self.sample_rate = sample_rate
        self._lock = threading.Lock()
        self._window = np.zeros(window_size, dtype=np.float32)
        self._total = 0  # samples received since the start
        self._overflows = 0  # times the system reported lost input
        self._take = None  # list of blocks while recording, otherwise None
        self._stream = None

    def _callback(self, indata, frames, time_info, status):
        # Keep this short: if it runs late, audio gets dropped.
        # indata is reused after we return, so copy the data out.
        block = indata[:, 0].copy()  # shape (frames, 1) -> (frames,)
        size = len(self._window)

        with self._lock:
            if status.input_overflow:
                self._overflows += 1
            if len(block) >= size:
                self._window[:] = block[-size:]
            else:
                # Shift the old samples left and put the new ones at the end.
                self._window[: -len(block)] = self._window[len(block) :]
                self._window[-len(block) :] = block
            self._total += len(block)
            if self._take is not None:
                self._take.append(block)

    def latest(self):
        """Return (copy of the newest window, total samples received).

        The total tells the caller how much new audio has arrived since the
        last call. Until it reaches the window size, the start of the window
        is still zeros.
        """
        with self._lock:
            return self._window.copy(), self._total

    @property
    def overflows(self):
        with self._lock:
            return self._overflows

    def start_recording(self):
        with self._lock:
            self._take = []

    def stop_recording(self):
        """Return every sample received since start_recording()."""
        with self._lock:
            blocks, self._take = self._take, None
        if not blocks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(blocks)

    def __enter__(self):
        # Opens the default microphone. Samples are floats from -1 to 1.
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            callback=self._callback,
        )
        self._stream.start()
        return self

    def __exit__(self, *exc):
        self._stream.stop()
        self._stream.close()
