
"""
EFA - LIVE ENCOUNTER MOTION MONITOR

Milestone 3:
Captures complete motion events as frame sequences.

This is passive monitoring only.
No gameplay controls or automatic statistics recording.
"""

import time
import json
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
from PIL import ImageGrab

from encounter_recognizer import EncounterRecognizer


PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_ROOT / "screenshots" / "live_candidates"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CAPTURE_INTERVAL = 0.12
MOTION_THRESHOLD = 0.025
PIXEL_DIFFERENCE_THRESHOLD = 22
REQUIRED_ACTIVE_FRAMES = 2
QUIET_RESET_SECONDS = 0.7

ROI = {
    "x1": 0.15,
    "x2": 0.85,
    "y1": 0.15,
    "y2": 0.85,
}


def capture_screen():
    screenshot = ImageGrab.grab()
    image = np.array(screenshot)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def extract_screen_region(frame):
    """Extract the original-resolution central screen region."""

    height, width = frame.shape[:2]

    x1 = int(width * ROI["x1"])
    x2 = int(width * ROI["x2"])
    y1 = int(height * ROI["y1"])
    y2 = int(height * ROI["y2"])

    return frame[y1:y2, x1:x2].copy()


def prepare_motion_region(frame):
    region = extract_screen_region(frame)

    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (640, 360))
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    return gray


def calculate_motion(previous, current):
    difference = cv2.absdiff(previous, current)

    _, mask = cv2.threshold(
        difference,
        PIXEL_DIFFERENCE_THRESHOLD,
        255,
        cv2.THRESH_BINARY,
    )

    changed_pixels = cv2.countNonZero(mask)
    total_pixels = mask.shape[0] * mask.shape[1]

    return changed_pixels / total_pixels


def save_event(frames, motion_scores, recognizer=None):
    """Save an event and analyze its encounter sequence."""

    if not frames:
        return

    recognition = None

    if recognizer is not None:
        scores = [
            recognizer.score_frame(frame)
            for frame in frames
        ]

        whole_event_analysis = recognizer.analyze_scores(scores)
        local_analysis = recognizer.analyze_local_windows(scores)

        detected = (
            whole_event_analysis.get("detected", False)
            or local_analysis.get("detected", False)
        )

        recognition = {
            "status": (
                "POSSIBLE_ENCOUNTER"
                if detected
                else "NO_SEQUENCE_MATCH"
            ),
            "detected": detected,
            "peak_similarity": (
                local_analysis.get("peak_similarity")
                if local_analysis.get("detected")
                else whole_event_analysis.get("peak_similarity", 0.0)
            ),
            "whole_event": whole_event_analysis,
            "local_windows": local_analysis,
        }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    event_dir = OUTPUT_DIR / f"event_{timestamp}"
    event_dir.mkdir(parents=True, exist_ok=True)

    for index, frame in enumerate(frames, start=1):
        filename = f"frame_{index:03d}.png"
        cv2.imwrite(str(event_dir / filename), frame)

    metadata = {
        "frame_count": len(frames),
        "capture_interval_seconds": CAPTURE_INTERVAL,
        "duration_seconds": round(
            len(frames) * CAPTURE_INTERVAL, 2
        ),
        "motion_scores": [
            round(score, 5) for score in motion_scores
        ],
        "average_motion": (
            round(float(np.mean(motion_scores)), 5)
            if motion_scores
            else 0.0
        ),
        "peak_motion": (
            round(float(np.max(motion_scores)), 5)
            if motion_scores
            else 0.0
        ),
        "encounter_analysis": recognition,
        "classification": (
            recognition["status"]
            if recognition is not None
            else "UNVERIFIED_CANDIDATE"
        ),
    }

    with open(event_dir / "event.json", "w") as file:
        json.dump(metadata, file, indent=4)

    print("\n======================================")
    print(" MOTION EVENT SAVED")
    print("======================================")
    print(f"Frames: {len(frames)}")
    print(f"Folder: {event_dir}")

    if recognition is None:
        print("Recognition: UNAVAILABLE")

    elif recognition["detected"]:
        print("Recognition: POSSIBLE ENCOUNTER")
        print(
            f"Similarity: "
            f"{recognition['peak_similarity']:.4f}"
        )

    else:
        print("Recognition: NO SEQUENCE MATCH")


def run_live_monitor():

    print("\n======================================")
    print(" EFA - LIVE ENCOUNTER MONITOR")
    print("======================================")

    print("\nPassive screen monitoring started.")
    print("Detection region: central screen area")
    print("Press CTRL+C to stop.")

    try:
        recognizer = EncounterRecognizer()
        print("Encounter recognizer: READY")

    except FileNotFoundError as error:
        recognizer = None
        print(f"Encounter recognizer unavailable: {error}")

    previous_frame = capture_screen()
    previous_region = prepare_motion_region(previous_frame)

    active_frames = 0
    event_active = False
    quiet_since = None

    event_frames = []
    event_scores = []

    try:
        while True:

            time.sleep(CAPTURE_INTERVAL)

            frame = capture_screen()
            current_region = prepare_motion_region(frame)

            motion_score = calculate_motion(
                previous_region,
                current_region,
            )

            previous_region = current_region

            if motion_score >= MOTION_THRESHOLD:

                active_frames += 1
                quiet_since = None

                if (
                    not event_active
                    and active_frames >= REQUIRED_ACTIVE_FRAMES
                ):
                    event_active = True
                    event_frames = []
                    event_scores = []

                    print("\nMotion event started...")

                if event_active:
                    event_frames.append(
                        extract_screen_region(frame)
                    )
                    event_scores.append(motion_score)

            else:

                active_frames = 0

                if event_active:

                    if quiet_since is None:
                        quiet_since = time.monotonic()

                    elif (
                        time.monotonic() - quiet_since
                        >= QUIET_RESET_SECONDS
                    ):
                        save_event(
                            event_frames,
                            event_scores,
                            recognizer,
                        )

                        event_active = False
                        quiet_since = None
                        event_frames = []
                        event_scores = []

                        print("Monitoring for next event...")

    except KeyboardInterrupt:

        if event_active and event_frames:
            print(
                "\nSaving the incomplete event before stopping..."
            )
            save_event(
                event_frames,
                event_scores,
                recognizer,
            )

        print("\nMonitoring stopped.")

    finally:
        print("EFA live monitor closed.")


if __name__ == "__main__":
    run_live_monitor()
