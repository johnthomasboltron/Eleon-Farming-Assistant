import cv2
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REGION_DIR = (
    PROJECT_ROOT
    / "screenshots"
    / "samples"
    / "encounter_regions"
)


def analyze_rarity_colors():

    image_files = sorted(REGION_DIR.glob("*.png"))

    if not image_files:
        print("No encounter regions found.")
        return

    print("\n================================")
    print(" EFA - RARITY COLOR ANALYZER")
    print("================================")
    print(f"Analyzing {len(image_files)} images.\n")

    for index, image_path in enumerate(image_files, start=1):

        frame = cv2.imread(str(image_path))

        if frame is None:
            print(f"Could not load: {image_path.name}")
            continue

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        hue = hsv[:, :, 0]
        saturation = hsv[:, :, 1]
        brightness = hsv[:, :, 2]

        average_hue = np.mean(hue)
        average_saturation = np.mean(saturation)
        average_brightness = np.mean(brightness)

        low_saturation = np.mean(saturation < 40) * 100
        high_saturation = np.mean(saturation > 100) * 100

        print(f"IMAGE {index}: {image_path.name}")
        print("------------------------------")
        print(f"Average Hue:        {average_hue:.2f}")
        print(f"Average Saturation: {average_saturation:.2f}")
        print(f"Average Brightness: {average_brightness:.2f}")
        print(f"Low Saturation:     {low_saturation:.2f}%")
        print(f"High Saturation:    {high_saturation:.2f}%")
        print()


if __name__ == "__main__":
    analyze_rarity_colors()
