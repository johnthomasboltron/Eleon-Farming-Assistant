from pathlib import Path
import cv2
import numpy as np

SOURCE_DIR = Path(
    "screenshots/samples/reference_templates/source_images"
)

REFERENCES = {
    "COMMON": "common_source.jpeg",
    "RARE": "rare_source.jpeg",
    "LEGENDARY": "legendary_source.jpeg",
    "MYTHIC": "mythic_source.jpeg",
}


def main():
    for name, filename in REFERENCES.items():
        image = cv2.imread(str(SOURCE_DIR / filename))
        height, width = image.shape[:2]

        # Central analysis region; excludes outer image edges.
        roi = image[
            int(height * 0.20):int(height * 0.80),
            int(width * 0.20):int(width * 0.80)
        ]

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]

        colorful = (saturation >= 60) & (value >= 40)

        print("\n" + "=" * 40)
        print(name)
        print("=" * 40)
        print("ROI dimensions:", roi.shape[1], "x", roi.shape[0])
        print("Colorful pixels:", int(np.count_nonzero(colorful)))
        print(
            "Colorful percentage:",
            round(float(np.mean(colorful) * 100), 2), "%"
        )
        print(
            "Median saturation:",
            round(float(np.median(saturation)), 2)
        )


if __name__ == "__main__":
    main()
