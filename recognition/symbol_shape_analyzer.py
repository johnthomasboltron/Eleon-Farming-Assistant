import cv2
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CROP_DIR = (
    PROJECT_ROOT
    / "screenshots"
    / "samples"
    / "symbol_crops"
)


def analyze_thresholds():

    image_files = sorted(CROP_DIR.glob("*.png"))

    if not image_files:
        print("No symbol crops found.")
        return

    print("\n================================")
    print(" EFA - OTSU THRESHOLD ANALYZER")
    print("================================")

    for index, image_path in enumerate(image_files, start=1):

        frame = cv2.imread(str(image_path))

        if frame is None:
            continue

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        threshold_value, mask = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        valid_contours = [
            contour
            for contour in contours
            if cv2.contourArea(contour) > 100
        ]

        largest_area = 0

        if valid_contours:
            largest_area = max(
                cv2.contourArea(contour)
                for contour in valid_contours
            )

        print(f"\nIMAGE {index}: {image_path.name}")
        print("------------------------------")
        print(f"Otsu Threshold: {threshold_value:.2f}")
        print(f"Detected Regions: {len(valid_contours)}")
        print(f"Largest Region: {largest_area:.2f}")

    print("\nOTSU ANALYSIS COMPLETED!")


if __name__ == "__main__":
    analyze_thresholds()
