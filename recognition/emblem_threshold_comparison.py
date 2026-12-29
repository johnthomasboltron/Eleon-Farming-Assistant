import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = (
    ROOT / "screenshots" / "samples"
    / "symbol_crops" / "batch_test"
)

REFERENCE_FRAMES = [
    "encounter_region_07_crop.png",
    "encounter_region_02_crop.png"
]

THRESHOLDS = [40, 60, 80, 100, 120, 140, 160, 180, 200]
MIN_AREA = 100


def analyze_frame(filename):

    path = INPUT_DIR / filename
    image = cv2.imread(str(path))

    if image is None:
        print(f"ERROR: Could not load {filename}")
        return

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    print(f"\nFRAME: {filename}")
    print("=" * 55)

    for threshold_value in THRESHOLDS:

        _, binary = cv2.threshold(
            blurred,
            threshold_value,
            255,
            cv2.THRESH_BINARY
        )

        count, labels, stats, centroids = (
            cv2.connectedComponentsWithStats(
                binary,
                connectivity=8
            )
        )

        components = []

        # Skip component 0 because it is the background.
        for index in range(1, count):

            x, y, w, h, area = stats[index]

            if area < MIN_AREA:
                continue

            center_x, center_y = centroids[index]

            components.append({
                "area": area,
                "x": x,
                "y": y,
                "width": w,
                "height": h,
                "center_x": center_x,
                "center_y": center_y
            })

        components.sort(
            key=lambda item: item["area"],
            reverse=True
        )

        print(f"\nTHRESHOLD: {threshold_value}")
        print(f"Components: {len(components)}")

        for index, item in enumerate(components[:5], 1):

            print(
                f"  #{index}: "
                f"Area={item['area']}, "
                f"Box={item['width']}x{item['height']}, "
                f"Position=({item['x']},{item['y']}), "
                f"Center=({item['center_x']:.1f},"
                f"{item['center_y']:.1f})"
            )

    print("\n" + "=" * 55)


def main():

    print("\nEFA - EMBLEM THRESHOLD COMPARISON")
    print("================================")

    for filename in REFERENCE_FRAMES:
        analyze_frame(filename)

    print("\nTHRESHOLD COMPARISON COMPLETED")


if __name__ == "__main__":
    main()
