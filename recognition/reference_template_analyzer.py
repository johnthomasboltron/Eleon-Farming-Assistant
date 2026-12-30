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


def analyze_reference(name, filename):
    path = SOURCE_DIR / filename
    image = cv2.imread(str(path))

    if image is None:
        print(f"ERROR: Could not load {filename}")
        return

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    visible = value >= 40
    colored = visible & (saturation >= 45)
    gray = visible & (saturation < 45)

    print("\n" + "=" * 45)
    print(f"REFERENCE: {name}")
    print("=" * 45)

    print("Image dimensions:", image.shape[1], "x", image.shape[0])
    print("Visible pixels:", int(np.count_nonzero(visible)))
    print("Colored pixels:", int(np.count_nonzero(colored)))
    print("Low-saturation pixels:", int(np.count_nonzero(gray)))

    if np.any(visible):
        print("Median brightness:", round(float(np.median(value[visible])), 2))

    if np.any(colored):
        print("Median hue:", round(float(np.median(hue[colored])), 2))
        print("Median saturation:", round(float(np.median(saturation[colored])), 2))

    print("Hue distribution:")

    for label, lower, upper in [
        ("Blue", 90, 135),
        ("Yellow/Gold", 15, 38),
        ("Cyan/Purple", 75, 169),
    ]:
        count = int(np.count_nonzero(
            colored & (hue >= lower) & (hue <= upper)
        ))

        print(f"  {label}: {count} pixels")


def main():
    print("EFA - REFERENCE TEMPLATE ANALYZER")

    for name, filename in REFERENCES.items():
        analyze_reference(name, filename)

    print("\nReference analysis complete.")


if __name__ == "__main__":
    main()
