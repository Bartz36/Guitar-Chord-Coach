"""Score recorded takes against the M2 pass criteria in CLAUDE.md.

python evaluate.py               tuning takes only
python evaluate.py --by location
python evaluate.py --test        held-out takes; only once the code is final
python evaluate.py --compare     Windows enhancements on vs off
"""

import argparse
import time

import numpy as np

import chords
from listen import RECORDINGS_DIR, load_wav, parse_name

# The final test set: every take from these sessions OR at these locations.
# Those takes are never used for tuning. Fill in BEFORE recording them.
TEST_SESSIONS = set()  # for example {2}
TEST_LOCATIONS = set()  # for example {"kitchen"}

# How the criteria are measured. Fixed before tuning.
HELD_START = 0.7  # seconds after the strum (the latency allowance)
HELD_END = 3.7
STABLE_SECONDS = 0.5  # a correct label must last this long to count as arrived


def is_test(take):
    return take["session"] in TEST_SESSIONS or take["location"] in TEST_LOCATIONS


def find_onset(samples, sample_rate):
    """Time of the strum: the first 10 ms much louder than the quiet lead-in."""
    block = sample_rate // 100
    levels = [chords.rms(samples[i : i + block]) for i in range(0, len(samples), block)]
    floor = np.median(levels[:50])  # first half second
    threshold = max(5 * floor, chords.MIN_RMS)
    for index, level in enumerate(levels):
        if level > threshold:
            return index * block / sample_rate
    return None


def score_chord(results, chord, onset):
    """Score one held-chord take from its (time, label) results."""
    held = [
        label for t, label in results if onset + HELD_START <= t <= onset + HELD_END
    ]
    score = {
        "windows": len(held),
        "correct": sum(label == chord for label in held),
        "latency": float("inf"),  # stays infinite if it never arrives
        "changes": None,
    }

    until_end = [(t, label) for t, label in results if onset <= t <= onset + HELD_END]
    run_start = None
    for i, (t, label) in enumerate(until_end):
        if label != chord:
            run_start = None
            continue
        if run_start is None:
            run_start = i
        start_time = until_end[run_start][0]
        if t - start_time >= STABLE_SECONDS:
            score["latency"] = start_time - onset
            labels = [other for _, other in until_end[run_start:]]
            score["changes"] = sum(a != b for a, b in zip(labels, labels[1:]))
            break
    return score


def score_take(path, take):
    samples, sample_rate = load_wav(path)
    results = chords.detect_take(samples, sample_rate)
    score = dict(take, name=path.name)

    if take["chord"] not in chords.CHORDS:
        # Silence, talking or muted: every chord label is a false positive.
        score["windows"] = len(results)
        score["false"] = sum(label is not None for _, label in results)
        return score

    onset = find_onset(samples, sample_rate)
    if onset is None:
        score.update(windows=1, correct=0, latency=float("inf"), changes=None)
    else:
        score.update(score_chord(results, take["chord"], onset))
    return score


def load_scores(folder):
    scores = []
    for path in sorted(folder.glob("*.wav")):
        take = parse_name(path.name)
        if take is None:
            print(f"Skipping {path.name}: name not recognised")
            continue
        scores.append(score_take(path, take))
    return scores


def ratio(scores, key):
    windows = sum(s["windows"] for s in scores)
    return sum(s[key] for s in scores) / windows if windows else None


def summarize(scores):
    """Return a list of (criterion, value, passed). None means no data."""
    held = [s for s in scores if s["chord"] in chords.CHORDS]
    other = [s for s in scores if s["chord"] not in chords.CHORDS]
    clean = [s for s in held if not s["rough"]]

    accuracy_clean = ratio(clean, "correct")
    accuracy_all = ratio(held, "correct")
    false_rate = ratio(other, "false")
    latency = float(np.median([s["latency"] for s in held])) if held else None
    # A take whose label never arrived has no change count; it fails accuracy.
    changes = [s["changes"] for s in held if s["changes"] is not None]
    worst = max(changes) if changes else None

    def check(value, passes):
        return value, None if value is None else passes(value)

    return [
        ("Accuracy, clean takes (>= 95%)", *check(accuracy_clean, lambda v: v >= 0.95)),
        ("Accuracy, all takes (>= 90%)", *check(accuracy_all, lambda v: v >= 0.90)),
        ("False positives (<= 5%)", *check(false_rate, lambda v: v <= 0.05)),
        ("Median latency s (< 0.7)", *check(latency, lambda v: v < 0.7)),
        ("Worst extra changes (<= 1)", *check(worst, lambda v: v <= 1)),
    ]


def describe(score):
    if "false" in score:
        return f"false positives {score['false'] / max(score['windows'], 1):6.1%}"
    accuracy = score["correct"] / max(score["windows"], 1)
    return (
        f"accuracy {accuracy:6.1%}  latency {score['latency']:.2f} s"
        f"  extra changes {score['changes']}"
    )


def print_report(title, scores):
    print(f"\n=== {title}: {len(scores)} takes ===")
    if not scores:
        return
    for s in scores:
        print(f"  {s['name']:<40} {describe(s)}")
    print()
    for name, value, passed in summarize(scores):
        shown = "no data" if value is None else f"{value:.3f}"
        verdict = {True: "PASS", False: "FAIL", None: "-"}[passed]
        print(f"  {name:<32} {shown:>8}  {verdict}")


def compare():
    """Put the enhancements on and off recordings side by side."""
    for state in ("on", "off"):
        folder = RECORDINGS_DIR / f"compare_{state}"
        print_report(f"Enhancements {state}", load_scores(folder))

        floors, loudest, peaks, sustains = [], [], [], []
        for path in sorted(folder.glob("*.wav")):
            take = parse_name(path.name)
            if take is None:
                continue
            samples, rate = load_wav(path)
            if take["chord"] == "silence":
                floors.append(chords.rms(samples))
                continue
            # Needs no strum detection, so it still works if the mic
            # hardly picks up the guitar.
            loudest.append(
                max(
                    chords.rms(samples[i : i + rate // 10])
                    for i in range(0, len(samples), rate // 10)
                )
            )
            onset = find_onset(samples, rate)
            if onset is None:
                continue

            def level(start, end):
                return chords.rms(samples[int(start * rate) : int(end * rate)])

            early = level(onset, onset + 0.5)
            late = level(onset + 2.5, onset + 3.5)
            peaks.append(early)
            sustains.append(20 * np.log10((late + 1e-9) / (early + 1e-9)))

        if loudest:
            floor = f"{np.mean(floors):.5f}" if floors else "no data"
            print(f"  Background level {floor}, loudest level {np.mean(loudest):.5f}")
            print(f"  Strum detected in {len(peaks)} of {len(loudest)} chord takes")
        if peaks:
            print(f"  Strum level {np.mean(peaks):.3f}")
            # A much bigger drop with enhancements on suggests noise suppression.
            print(f"  Level 3 s after the strum: {np.mean(sustains):.1f} dB")


def main():
    parser = argparse.ArgumentParser(description="Score recorded takes")
    parser.add_argument("--test", action="store_true", help="run the held-out takes")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--by", choices=("chord", "technique", "session", "location"))
    args = parser.parse_args()

    if args.compare:
        compare()
        return

    if args.test and not (TEST_SESSIONS and TEST_LOCATIONS):
        parser.error("set TEST_SESSIONS and TEST_LOCATIONS in evaluate.py first")

    # Split by filename first, so test audio isn't even read while tuning.
    paths = [
        path
        for path in sorted(RECORDINGS_DIR.glob("*.wav"))
        if (take := parse_name(path.name)) and is_test(take) == args.test
    ]
    scores = [score_take(path, parse_name(path.name)) for path in paths]

    if args.test and scores:
        # Keep a record, so repeated test runs are visible.
        with open(RECORDINGS_DIR / "test_runs.log", "a") as log:
            log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {len(scores)} takes\n")

    title = "TEST set" if args.test else "TUNING set"
    print_report(title, scores)
    if args.by:
        for value in sorted({s[args.by] for s in scores}):
            group = [s for s in scores if s[args.by] == value]
            print_report(f"{title}, {args.by} {value}", group)


if __name__ == "__main__":
    main()
