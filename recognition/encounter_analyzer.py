import cv2
from pathlib import Path
import math

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SAMPLE_DIR = (
    PROJECT_ROOT
    / "screenshots"
    / "samples"
    / "encounter_animation"
)

OUTPUT_DIR = PROJECT_ROOT / "screenshots" / "samples"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def create_contact_sheet():

    image_files = sorted(SAMPLE_DIR.glob("*.png"))

    if not image_files:
        print("No encounter samples found.")
        return

    print(f"Found {len(image_files)} encounter samples.")

    columns = 4
    thumbnail_width = 480
    thumbnail_height = 270
    label_height = 35

    rows = math.ceil(len(image_files) / columns)

    sheet = 255 * (
        __import__("numpy").ones(
            (
                rows * (thumbnail_height + label_height),
                columns * thumbnail_width,
                3
            ),
            dtype="uint8"
        )
    )

    for index, image_path in enumerate(image_files):

        frame = cv2.imread(str(image_path))

        if frame is None:
            print(f"Could not load: {image_path.name}")
            continue

        height, width = frame.shape[:2]

        scale = min(
            thumbnail_width / width,
            thumbnail_height / height
        )

        resized = cv2.resize(
            frame,
            None,
            fx=scale,
            fy=scale
        )

        y = (index // columns) * (
            thumbnail_height + label_height
        )

        x = (index % columns) * thumbnail_width

        h, w = resized.shape[:2]

        sheet[
            y:y + h,
            x:x + w
        ] = resized

        cv2.putText(
            sheet,
            f"Sample {index + 1}",
            (x + 10, y + thumbnail_height + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            2
        )

        print(
            f"Sample {index + 1}: "
            f"{width}x{height}"
        )

    output_path = OUTPUT_DIR / "encounter_contact_sheet.png"

    cv2.imwrite(str(output_path), sheet)

    print("\nCONTACT SHEET CREATED")
    print(f"Saved to: {output_path}")

def extract_encounter_regions():

    import numpy as np

    image_files = sorted(SAMPLE_DIR.glob("*.png"))

    output_dir = OUTPUT_DIR / "encounter_regions"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not image_files:
        print("No encounter samples found.")
        return

    for index, image_path in enumerate(image_files, start=1):

        frame = cv2.imread(str(image_path))

        if frame is None:
            continue

        height, width = frame.shape[:2]

        # Initial inspection crop: central 60% of the screen
        left = int(width * 0.20)
        right = int(width * 0.80)
        top = int(height * 0.20)
        bottom = int(height * 0.80)

        encounter_region = frame[top:bottom, left:right]

        output_path = output_dir / f"encounter_region_{index:02d}.png"

        cv2.imwrite(str(output_path), encounter_region)

    print(f"\nExtracted {len(image_files)} encounter regions.")
    print(f"Saved to: {output_dir}")


if __name__ == "__main__":
    print("Starting contact sheet...")
    create_contact_sheet()

    print("\nStarting region extraction...")
    extract_encounter_regions()

    print("\nALL TASKS COMPLETED!")