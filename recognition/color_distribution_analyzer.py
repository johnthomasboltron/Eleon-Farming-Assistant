import cv2
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGE_PATH = (
    PROJECT_ROOT
    / "screenshots"
    / "samples"
    / "encounter_regions"
    / "encounter_region_07.png"
)


def analyze_color_distribution():

    frame = cv2.imread(str(IMAGE_PATH))

    if frame is None:
        print("Could not load image.")
        return

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    saturation = hsv[:, :, 1]
    hue = hsv[:, :, 0]
    brightness = hsv[:, :, 2]

    print("\nEFA - COLOR DISTRIBUTION ANALYZER")
    print("================================")

    for threshold in [20, 40, 60, 80, 100, 120, 150]:

        mask = saturation > threshold
        percentage = np.mean(mask) * 100

        print(
            f"Saturation > {threshold}: "
            f"{percentage:.2f}% of image"
        )

    colored = saturation > 40

    if np.any(colored):

        print("\nColored pixel statistics:")
        print(f"Median Hue: {np.median(hue[colored]):.2f}")
        print(f"Median Saturation: {np.median(saturation[colored]):.2f}")
        print(f"Median Brightness: {np.median(brightness[colored]):.2f}")

    else:
        print("\nNo sufficiently saturated pixels found.")


if __name__ == "__main__":
    analyze_color_distribution()
