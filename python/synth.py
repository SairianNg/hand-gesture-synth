"""
Step 3 - a tiny chord synthesizer: each note is a sine wave, a chord is their sum.

    python synth.py        # plays C - G - Am - F to check your speakers

A chord is 3 notes: root, third, fifth.  Major third = +4 semitones,
minor third = +3, fifth = +7.  Frequency of MIDI note m = 440 * 2^((m - 69) / 12).
"""
import time

import numpy as np

SR = 44100

# Gesture -> chord (key of C). One..four fingers give I-V-vi-IV, the 4-chord
# progression behind a huge number of pop songs. Change these to taste.
CHORDS = {
    "one": ("C", 60, "maj"),
    "two": ("G", 55, "maj"),
    "three": ("A", 57, "min"),
    "four": ("F", 53, "maj"),
    "five": ("D", 62, "min"),
}


def midi_to_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def chord_for(gesture, swap_quality=False):
    """Return (list of MIDI notes, chord name), or (None, '-') for silence (fist)."""
    if gesture not in CHORDS:
        return None, "-"
    letter, root, quality = CHORDS[gesture]
    if swap_quality:
        quality = "min" if quality == "maj" else "maj"
    third = 4 if quality == "maj" else 3
    return [root, root + third, root + 7], letter + ("m" if quality == "min" else "")


class ChordSynth:
    def __init__(self, sr=SR, block=1024):
        self.sr, self.block = sr, block
        self.freqs = np.array([261.63, 329.63, 392.0])
        self.phase = np.zeros(3)
        self.amp = 0.0
        self.target_amp = 0.0
        self.stream = None

    def set(self, notes, volume):
        """notes: list of 3 MIDI numbers (or None for silence); volume 0..1."""
        if notes:
            self.freqs = np.array([midi_to_hz(n) for n in notes])
            self.target_amp = float(np.clip(volume, 0, 1))
        else:
            self.target_amp = 0.0

    def render(self, n):
        """Next n audio samples. Phase is carried over so chord changes don't click."""
        t = np.arange(1, n + 1)
        out = np.zeros(n)
        for i, f in enumerate(self.freqs):
            ph = self.phase[i] + 2 * np.pi * f * t / self.sr
            out += np.sin(ph) + 0.3 * np.sin(2 * ph)   # small 2nd harmonic: warmer than pure sine
            self.phase[i] = ph[-1] % (2 * np.pi)
        rate = 0.3 if self.target_amp > self.amp else 0.08            # fast attack, slow fade-out
        new_amp = self.amp + rate * (self.target_amp - self.amp)
        env = np.linspace(self.amp, new_amp, n)
        self.amp = new_amp
        return (0.15 * env * out).astype(np.float32)

    def start(self):
        import sounddevice as sd

        def callback(outdata, frames, time_info, status):
            outdata[:, 0] = self.render(frames)

        self.stream = sd.OutputStream(samplerate=self.sr, channels=1,
                                      blocksize=self.block, callback=callback)
        self.stream.start()

    def stop(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()


if __name__ == "__main__":
    synth = ChordSynth()
    synth.start()
    for g in ["one", "two", "three", "four"]:
        notes, name = chord_for(g)
        print(name)
        synth.set(notes, 0.8)
        time.sleep(1.0)
    synth.set(None, 0)
    time.sleep(0.5)
    synth.stop()
