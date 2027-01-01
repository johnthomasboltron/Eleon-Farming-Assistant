"""
EFA - SPATIAL OPTICAL FLOW ANALYZER

Measures optical flow independently in three
horizontal screen regions.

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
            frame = cv2.resize(frame, (640, 360))
            frames.append(frame)

    return frames


def analyze_zone(flow, x1, x2):

    region = flow[:, x1:x2]

    horizontal = region[..., 0]
    vertical = region[..., 1]

    magnitude = np.sqrt(
        horizontal ** 2 + vertical ** 2
    )

    moving = magnitude >= MIN_FLOW_MAGNITUDE
    moving_count = int(np.count_nonzero(moving))

    if moving_count < MIN_MOVING_PIXELS:
        return {
            "direction": "QUIET",
            "moving_pixels": moving_count,
            "agreement": 0.0,
            "median_dx": 0.0
        }

    dx = horizontal[moving]

    rightward = np.count_nonzero(dx > DIRECTION_THRESHOLD)
    leftward = np.count_nonzero(dx < -DIRECTION_THRESHOLD)

    total_directional = rightward + leftward

    if total_directional == 0:
        direction = "UNCLEAR"
        agreement = 0.0

    elif rightward > leftward:
        direction = "RIGHTWARD"
        agreement = rightward / total_directional

    else:
        direction = "LEFTWARD"
        agreement = leftward / total_directional

    return {
        "direction": direction,
        "moving_pixels": moving_count,
        "agreement": agreement,
        "median_dx": float(np.median(dx))
    }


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

        results[zone] = analyze_zone(
            flow,
            boundaries[index],
            boundaries[index + 1]
        )

    return results


def analyze_event(event_path):

    frames = load_frames(event_path)

    if len(frames) < 2:
        return

    results = [
        analyze_pair(previous, current)
        for previous, current in zip(frames, frames[1:])
    ]

    print("\n======================================")
    print(f"EVENT: {event_path.name}")
    print("======================================")

    print(f"Frames: {len(frames)}")
    print(f"Duration: {(len(frames) - 1) / FPS:.2f}s")

    for zone in ZONES:

        print(f"\n{zone} ZONE")

        directions = [
            result[zone]["direction"]
            for result in results
        ]

        for direction in ("RIGHTWARD", "LEFTWARD", "UNCLEAR", "QUIET"):

            count = directions.count(direction)

            if count:
                print(f"  {direction:<10} {count} comparisons")

        agreements = [
            result[zone]["agreement"]
            for result in results
            if result[zone]["direction"] != "QUIET"
        ]

        if agreements:
            print(
                f"  Average directional agreement: "
                f"{np.mean(agreements):.1%}"
            )


def main():

    print("EFA - SPATIAL OPTICAL FLOW ANALYZER")
    print("=" * 45)

    for event_path in sorted(EVENT_DIR.glob("event_*")):

        if event_path.is_dir():
            analyze_event(event_path)

    print("\nSPATIAL OPTICAL FLOW ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()