
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVENT_DIR = PROJECT_ROOT / "screenshots" / "live_candidates"

FRAME_WIDTH = 640
FRAME_HEIGHT = 360

DIFF_THRESHOLD = 25
MIN_REGION_AREA = 80
MAX_REGION_AREA = 15000
MAX_TRACK_DISTANCE = 70
MIN_TRACK_LENGTH = 8


def load_frames(event_path):
    frames = []

    paths = sorted(event_path.glob("frame_*.png"))

    for path in paths:
        frame = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

        if frame is not None:
            frame = cv2.resize(
                frame,
                (FRAME_WIDTH, FRAME_HEIGHT)
            )
            frames.append(frame)

    return frames


def detect_regions(previous, current):
    difference = cv2.absdiff(previous, current)

    _, mask = cv2.threshold(
        difference,
        DIFF_THRESHOLD,
        255,
        cv2.THRESH_BINARY
    )

    kernel = np.ones((3, 3), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        np.ones((7, 7), np.uint8)
    )

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(mask, 8)
    )

    regions = []

    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])

        if not MIN_REGION_AREA <= area <= MAX_REGION_AREA:
            continue

        x = int(stats[index, cv2.CC_STAT_LEFT])
        y = int(stats[index, cv2.CC_STAT_TOP])
        width = int(stats[index, cv2.CC_STAT_WIDTH])
        height = int(stats[index, cv2.CC_STAT_HEIGHT])

        center_x, center_y = centroids[index]

        regions.append({
            "x": float(center_x),
            "y": float(center_y),
            "area": area,
            "bbox": (x, y, width, height)
        })

    return regions



def associate_tracks(tracks, regions, frame_number):
    # Only tracks seen within the last two frames can continue.
    active_tracks = [
        track for track in tracks
        if frame_number - track["last_seen"] <= 2
    ]

    # Build all possible track-to-region matches.
    candidates = []

    for track_index, track in enumerate(active_tracks):
        previous_x, previous_y = track["points"][-1]

        for region_index, region in enumerate(regions):
            distance = np.hypot(
                region["x"] - previous_x,
                region["y"] - previous_y
            )

            if distance <= MAX_TRACK_DISTANCE:
                candidates.append(
                    (distance, track_index, region_index)
                )

    # Closest matches are considered first.
    candidates.sort(key=lambda item: item[0])

    used_tracks = set()
    used_regions = set()

    for distance, track_index, region_index in candidates:
        if track_index in used_tracks:
            continue

        if region_index in used_regions:
            continue

        track = active_tracks[track_index]
        region = regions[region_index]

        track["points"].append(
            (region["x"], region["y"])
        )
        track["frames"].append(frame_number)
        track["areas"].append(region["area"])
        track["last_seen"] = frame_number

        used_tracks.add(track_index)
        used_regions.add(region_index)

    # Start new tracks for unmatched regions.
    for region_index, region in enumerate(regions):
        if region_index in used_regions:
            continue

        tracks.append({
            "points": [(region["x"], region["y"])],
            "frames": [frame_number],
            "areas": [region["area"]],
            "last_seen": frame_number
        })

def associate_tracks(tracks, regions, frame_number):
    # Only tracks seen within the last two frames can continue.
    active_tracks = [
        track for track in tracks
        if frame_number - track["last_seen"] <= 2
    ]

    # Build all possible track-to-region matches.
    candidates = []

    for track_index, track in enumerate(active_tracks):
        previous_x, previous_y = track["points"][-1]

        for region_index, region in enumerate(regions):
            distance = np.hypot(
                region["x"] - previous_x,
                region["y"] - previous_y
            )

            if distance <= MAX_TRACK_DISTANCE:
                candidates.append(
                    (distance, track_index, region_index)
                )

    # Closest matches are considered first.
    candidates.sort(key=lambda item: item[0])

    used_tracks = set()
    used_regions = set()

    for distance, track_index, region_index in candidates:
        if track_index in used_tracks:
            continue

        if region_index in used_regions:
            continue

        track = active_tracks[track_index]
        region = regions[region_index]

        track["points"].append(
            (region["x"], region["y"])
        )
        track["frames"].append(frame_number)
        track["areas"].append(region["area"])
        track["last_seen"] = frame_number

        used_tracks.add(track_index)
        used_regions.add(region_index)

    # Start new tracks for unmatched regions.
    for region_index, region in enumerate(regions):
        if region_index in used_regions:
            continue

        tracks.append({
            "points": [(region["x"], region["y"])],
            "frames": [frame_number],
            "areas": [region["area"]],
            "last_seen": frame_number
        })



def analyze_event(event_path):
    frames = load_frames(event_path)

    if len(frames) < 2:
        return

    tracks = []

    for frame_number, (previous, current) in enumerate(
        zip(frames, frames[1:]),
        start=1
    ):
        regions = detect_regions(previous, current)

        associate_tracks(
            tracks,
            regions,
            frame_number
        )

    print("\n" + "=" * 45)
    print(f"EVENT: {event_path.name}")
    print(f"Frames: {len(frames)}")
    print(f"Detected tracks: {len(tracks)}")
    print("=" * 45)

    valid_tracks = [
        track for track in tracks
        if len(track["points"]) >= MIN_TRACK_LENGTH
    ]

    print(f"Tracks with at least {MIN_TRACK_LENGTH} observations: "
          f"{len(valid_tracks)}")

    print("\nTRACK SUMMARY")

    left = 0
    right = 0
    stable = 0

    for track in valid_tracks:
        points = track["points"]
        delta_x = points[-1][0] - points[0][0]

        if delta_x < -20:
            left += 1
        elif delta_x > 20:
            right += 1
        else:
            stable += 1

    print(f"Leftward tracks:  {left}")
    print(f"Rightward tracks: {right}")
    print(f"Stable tracks:    {stable}")
    print(f"Total valid:      {len(valid_tracks)}")


def main():
    print("\nEFA - MOVING REGION TRACKER")
    print("=" * 45)

    for event_path in sorted(EVENT_DIR.glob("event_*")):
        if event_path.is_dir():
            analyze_event(event_path)


if __name__ == "__main__":
    main()
