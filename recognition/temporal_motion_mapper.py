"""
EFA - TEMPORAL MOTION MAPPER

Tracks directional motion independently across
three horizontal screen zones over time.

Research only. Does not classify encounters.
"""

from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVENT_DIR = PROJECT_ROOT / "screenshots" / "live_candidates"

FPS = 1 / 0.12

MIN_FLOW_MAGNITUDE = 1.2
MIN_MOVING_PIXELS = 10
DIRECTION_THRESHOLD = 0.5

ZONES = ("LEFT", "CENTER", "RIGHT")


def load_frames(event_path):

    frames = []

    for path in sorted(event_path.glob("frame_*.png")):

        frame = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE
        )

        if frame is not None:
            frames.append(cv2.resize(frame, (640, 360)))

    return frames


def classify_zone(flow):

    horizontal = flow[..., 0]
    vertical = flow[..., 1]

    magnitude = np.sqrt(
        horizontal ** 2 + vertical ** 2
    )

    moving = magnitude >= MIN_FLOW_MAGNITUDE

    count = int(np.count_nonzero(moving))

    if count < MIN_MOVING_PIXELS:
        return "QUIET", 0.0

    dx = horizontal[moving]

    rightward = np.count_nonzero(dx > DIRECTION_THRESHOLD)
    leftward = np.count_nonzero(dx < -DIRECTION_THRESHOLD)

    total = rightward + leftward

    if total == 0:
        return "UNCLEAR", 0.0

    if rightward > leftward:
        return "RIGHTWARD", rightward / total

    return "LEFTWARD", leftward / total


def analyze_pair(previous, current):

    flow = cv2.calcOpticalFlowFarneback(
        previous,
        current,
        None,
        0.5,
        3,
        15,
        3,
        5,
        1.2,
        0
    )

    width = flow.shape[1]

    boundaries = [
        0,
        width // 3,
        (width * 2) // 3,
        width
    ]

    results = {}

    for index, zone in enumerate(ZONES):

        region = flow[
            :,
            boundaries[index]:boundaries[index + 1]
        ]

        direction, agreement = classify_zone(region)

        results[zone] = {
            "direction": direction,
            "agreement": agreement
        }

    return results


def analyze_event(event_path):

    frames = load_frames(event_path)

    if len(frames) < 2:
        return

    print("\n======================================")
    print(f"EVENT: {event_path.name}")
    print("======================================")

    print(f"Frames: {len(frames)}")
    print(f"Duration: {(len(frames) - 1) / FPS:.2f}s")

    for index, (previous, current) in enumerate(
        zip(frames, frames[1:]),
        start=1
    ):

        results = analyze_pair(previous, current)

        values = []

        for zone in ZONES:

            direction = results[zone]["direction"]
            values.append(f"{zone}: {direction}")

        print(
            f"FRAME {index:03d} | "
            + " | ".join(values)
        )


def main():

    print("EFA - TEMPORAL MOTION MAPPER")
    print("=" * 45)

    for event_path in sorted(EVENT_DIR.glob("event_*")):

        if event_path.is_dir():
            analyze_event(event_path)

    print("\nTEMPORAL MAPPING COMPLETED")


if __name__ == "__main__":
    main()