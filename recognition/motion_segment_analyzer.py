
"""
EFA - MOTION SEGMENT ANALYZER

Analyzes saved motion scores and identifies
individual bursts inside longer recordings.

Research only. Does not classify encounters.
"""

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

EVENT_DIR = PROJECT_ROOT / "screenshots" / "live_candidates"

# Initial research thresholds.
BASELINE_THRESHOLD = 0.025
BURST_THRESHOLD = 0.12

# Join nearby bursts if separated by no more than this many frames.
MAX_GAP_FRAMES = 3

FPS = 1 / 0.12


def load_event(event_path):

    metadata_path = event_path / "event.json"

    if not metadata_path.exists():
        print(f"\nSkipping incomplete event: {event_path.name}")
        return None

    with metadata_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def detect_bursts(scores):

    active = []

    for index, score in enumerate(scores):

        if score >= BURST_THRESHOLD:
            active.append(index)

    if not active:
        return []

    bursts = []

    start = active[0]
    previous = active[0]

    for index in active[1:]:

        gap = index - previous

        if gap > MAX_GAP_FRAMES + 1:

            bursts.append((start, previous))
            start = index

        previous = index

    bursts.append((start, previous))

    return bursts


def analyze_event(event_path):

    metadata = load_event(event_path)

    if metadata is None:
        return

    scores = metadata["motion_scores"]
    bursts = detect_bursts(scores)

    print("\n======================================")
    print(f" EVENT: {event_path.name}")
    print("======================================")

    print(f"Total frames: {len(scores)}")
    print(f"Recorded duration: {metadata['duration_seconds']} seconds")
    print(f"Motion bursts: {len(bursts)}")

    for number, (start, end) in enumerate(bursts, start=1):

        duration = (end - start + 1) / FPS

        segment_scores = scores[start:end + 1]

        print(f"\nBurst {number}")
        print(f"Start frame: {start + 1}")
        print(f"End frame: {end + 1}")
        print(f"Approx. duration: {duration:.2f} seconds")
        print(f"Peak motion: {max(segment_scores):.4f}")


def main():

    print("EFA - MOTION SEGMENT ANALYZER")
    print("=" * 45)

    event_folders = sorted(
        EVENT_DIR.glob("event_*")
    )

    for event_path in event_folders:

        if event_path.is_dir():
            analyze_event(event_path)

    print("\n======================================")
    print(" SEGMENT ANALYSIS COMPLETED")
    print("======================================")


if __name__ == "__main__":
    main()
