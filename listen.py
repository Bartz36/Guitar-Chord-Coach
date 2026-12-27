"""Live chord detection, and recording of test takes.

python listen.py
python listen.py record G strum --session 1 --location bedroom --takes 4
python listen.py compare on --location bedroom
"""

import argparse
import re
import time
import wave
from pathlib import Path

import numpy as np

import chords
from audio_input import SAMPLE_RATE, WINDOW_SIZE, AudioInput

RECORDINGS_DIR = Path(__file__).parent / "recordings"

# What can be recorded, and the techniques (or noise types) each one allows.
KINDS = {
    "G": ("strum", "pick", "finger"),
    "C": ("strum", "pick", "finger"),
    "D": ("strum", "pick", "finger"),
    "muted": ("strum", "pick", "finger"),
    "talking": ("voice",),
    "silence": ("quiet", "fan", "typing"),
}
CHORD_SECONDS = 7  # 1 s quiet, then one strum left ringing
OTHER_SECONDS = 10
GET_READY_SECONDS = 2
QUIET_LEAD_SECONDS = 1

# Example: G_pick_s1_livingroom_01.wav, with _rough added for imperfect takes.
NAME_PATTERN = re.compile(
    r"^(?P<chord>[A-Za-z]+)_(?P<technique>[a-z]+)_s(?P<session>\d+)"
    r"_(?P<location>[a-z0-9]+)_(?P<number>\d+)(?P<rough>_rough)?\.wav$"
)


def take_name(chord, technique, session, location, number, rough=False):
    suffix = "_rough" if rough else ""
    return f"{chord}_{technique}_s{session}_{location}_{number:02d}{suffix}.wav"


def parse_name(filename):
    """Return the fields of a take's filename, or None if it isn't a take."""
    match = NAME_PATTERN.match(filename)
    if not match:
        return None
    fields = match.groupdict()
    fields["session"] = int(fields["session"])
    fields["number"] = int(fields["number"])
    fields["rough"] = fields["rough"] is not None
    return fields


def next_number(folder, chord, technique, session, location):
    """One more than the highest existing take, so nothing is overwritten."""
    numbers = [0]
    for path in folder.glob("*.wav"):
        f = parse_name(path.name)
        if f and (f["chord"], f["technique"], f["session"], f["location"]) == (
            chord,
            technique,
            session,
            location,
        ):
            numbers.append(f["number"])
    return max(numbers) + 1


def save_wav(path, samples, sample_rate):
    """Write mono 16-bit WAV."""
    data = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)  # bytes per sample
        f.setframerate(sample_rate)
        f.writeframes(data.tobytes())


def load_wav(path):
    with wave.open(str(path), "rb") as f:
        data = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
        return data.astype(np.float32) / 32767, f.getframerate()


def live():
    smoother = chords.Smoother()
    analysed = 0  # sample count at the last analysis
    print("Listening. Press Ctrl+C to stop.")
    with AudioInput() as audio:
        try:
            while True:
                window, total = audio.latest()
                if total >= WINDOW_SIZE and total - analysed >= chords.HOP_SIZE:
                    analysed = total
                    label = smoother.update(chords.classify(window, SAMPLE_RATE))
                    # \r rewrites the same line.
                    print(
                        f"\rChord: {label or '-':<4} level {chords.rms(window):.3f}"
                        f"  lost blocks {audio.overflows}   ",
                        end="",
                        flush=True,
                    )
                time.sleep(0.005)
        except KeyboardInterrupt:
            print()


def record_one(audio, chord, seconds):
    time.sleep(GET_READY_SECONDS)
    audio.start_recording()
    if chord in chords.CHORDS or chord == "muted":
        print("  stay quiet...")
        time.sleep(QUIET_LEAD_SECONDS)
        print("  STRUM once and let it ring")
        time.sleep(seconds - QUIET_LEAD_SECONDS)
    elif chord == "talking":
        print("  TALK now")
        time.sleep(seconds)
    else:
        print("  recording background, don't play")
        time.sleep(seconds)
    return audio.stop_recording()


def record(audio, folder, chord, technique, session, location, takes):
    folder.mkdir(parents=True, exist_ok=True)
    seconds = CHORD_SECONDS if chord in chords.CHORDS or chord == "muted" else OTHER_SECONDS
    done = 0
    while done < takes:
        input(f"\n{chord} / {technique}, take {done + 1} of {takes}. Press Enter...")
        lost_before = audio.overflows
        samples = record_one(audio, chord, seconds)

        peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
        print(f"  done. Peak level {peak:.2f}")
        if peak >= 0.99:
            print("  WARNING: clipped (too loud). Move further from the mic.")
        if audio.overflows > lost_before:
            print("  WARNING: audio was lost. Discard this take.")

        answer = input("  Enter = keep, r = keep as rough, d = discard: ").strip().lower()
        if answer == "d":
            continue
        number = next_number(folder, chord, technique, session, location)
        name = take_name(chord, technique, session, location, number, answer == "r")
        save_wav(folder / name, samples, audio.sample_rate)
        print(f"  saved {folder.name}/{name}")
        done += 1


def compare(state, location, session):
    """Record the same set of strums for the enhancements on/off comparison."""
    folder = RECORDINGS_DIR / f"compare_{state}"
    print(f"Recording with Windows audio enhancements {state.upper()}.")
    print("Sit in the same spot, same distance from the laptop, for both runs.")
    with AudioInput() as audio:
        record(audio, folder, "silence", "quiet", session, location, 1)
        for chord in chords.CHORDS:
            for technique in ("pick", "finger"):
                record(audio, folder, chord, technique, session, location, 2)


def location_name(text):
    if not re.fullmatch(r"[a-z0-9]+", text):
        raise argparse.ArgumentTypeError("use lowercase letters and digits only")
    return text


def main():
    parser = argparse.ArgumentParser(description="Live chord detection and recording")
    commands = parser.add_subparsers(dest="command")

    rec = commands.add_parser("record", help="record test takes")
    rec.add_argument("chord", choices=KINDS)
    rec.add_argument("technique", help="strum, pick, finger, voice, quiet, fan or typing")
    rec.add_argument("--session", type=int, required=True)
    rec.add_argument("--location", type=location_name, required=True)
    rec.add_argument("--takes", type=int, default=4)

    comp = commands.add_parser("compare", help="enhancements on/off recordings")
    comp.add_argument("state", choices=("on", "off"))
    comp.add_argument("--location", type=location_name, required=True)
    comp.add_argument("--session", type=int, default=1)

    args = parser.parse_args()
    if args.command == "record":
        if args.technique not in KINDS[args.chord]:
            parser.error(f"{args.chord} takes: {', '.join(KINDS[args.chord])}")
        with AudioInput() as audio:
            record(
                audio, RECORDINGS_DIR, args.chord, args.technique,
                args.session, args.location, args.takes,
            )
    elif args.command == "compare":
        compare(args.state, args.location, args.session)
    else:
        live()


if __name__ == "__main__":
    main()
