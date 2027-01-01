"""
EFA - EVENT CONTACT SHEET

Creates a visual overview of captured event frames.
Original captures remain untouched.
"""

import cv2
from pathlib import Path
import math

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVENT_DIR = PROJECT_ROOT / "screenshots" / "live_candidates"
OUTPUT_DIR = PROJECT_ROOT / "screenshots" / "contact_sheets"

SAMPLES_PER_EVENT = 15
THUMB_WIDTH = 320
THUMB_HEIGHT = 180
COLUMNS = 3


def create_contact_sheet(event_path):
    frames = sorted(event_path.glob("frame_*.png"))

    if not frames:
        print(f"No frames found: {event_path.name}")
        return

    step = max(1, math.ceil(len(frames) / SAMPLES_PER_EVENT))
    selected = frames[::step][:SAMPLES_PER_EVENT]

    thumbnails = []

    for frame_path in selected:
        image = cv2.imread(str(frame_path))

        if image is None:
            continue

        image = cv2.resize(image, (THUMB_WIDTH, THUMB_HEIGHT))

        label = frame_path.stem
        cv2.rectangle(image, (0, 0), (150, 25), (0, 0, 0), -1)
        cv2.putText(
            image,
            label,
            (5, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        thumbnails.append(image)

    if not thumbnails:
        return

    rows = math.ceil(len(thumbnails) / COLUMNS)

    sheet = cv2.imread(str(selected[0]))
    sheet_height = rows * THUMB_HEIGHT
    sheet_width = COLUMNS * THUMB_WIDTH

    sheet = cv2.resize(
        sheet,
        (sheet_width, sheet_height)
    )

    sheet[:] = 35

    for index, thumbnail in enumerate(thumbnails):
        row = index // COLUMNS
        col = index % COLUMNS

        y = row * THUMB_HEIGHT
        x = col * THUMB_WIDTH

        sheet[
            y:y + THUMB_HEIGHT,
            x:x + THUMB_WIDTH
        ] = thumbnail

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"{event_path.name}_contact.png"
    cv2.imwrite(str(output_path), sheet)

    print(f"Created: {output_path}")
    print(f"Frames sampled: {len(thumbnails)}")


def main():
    print("\nEFA - EVENT CONTACT SHEET")
    print("=" * 40)

    events = sorted(EVENT_DIR.glob("event_*"))

    for event_path in events:
        if event_path.is_dir() and list(event_path.glob("frame_*.png")):
            print(f"\nProcessing: {event_path.name}")
            create_contact_sheet(event_path)

    print("\nContact sheet generation complete.")


if __name__ == "__main__":
    main()