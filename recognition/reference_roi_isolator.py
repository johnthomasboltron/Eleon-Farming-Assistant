from pathlib import Path
import cv2
import numpy as np

SOURCE_DIR = Path(
    "screenshots/samples/reference_templates/source_images"
)

OUTPUT_DIR = Path(
    "screenshots/samples/reference_templates/roi_previews"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REFERENCES = {
    "COMMON": "common_source.jpeg",
    "RARE": "rare_source.jpeg",
    "LEGENDARY": "legendary_source.jpeg",
    "MYTHIC": "mythic_source.jpeg",
}

# Central emblem region, based on the four reference images.
X1, X2 = 0.30, 0.70
Y1, Y2 = 0.15, 0.85


def create_mask(name, image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    if name == "COMMON":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(
            gray, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        return mask

    if name == "RARE":
        selected = (
            (h >= 90) & (h <= 135) &
            (s >= 60) & (v >= 40)
        )

    elif name == "LEGENDARY":
        selected = (
            (h >= 15) & (h <= 38) &
            (s >= 60) & (v >= 40)
        )

    elif name == "MYTHIC":
        selected = (
            ((h >= 75) & (h <= 100)) |
            ((h >= 130) & (h <= 169))
        ) & (s >= 45) & (v >= 40)

    return selected.astype(np.uint8) * 255


def main():
    for name, filename in REFERENCES.items():
        image = cv2.imread(str(SOURCE_DIR / filename))

        if image is None:
            print("Could not load:", filename)
            continue

        height, width = image.shape[:2]

        x1 = int(width * X1)
        x2 = int(width * X2)
        y1 = int(height * Y1)
        y2 = int(height * Y2)

        roi = image[y1:y2, x1:x2]

        mask = create_mask(name, roi)

        crop_path = OUTPUT_DIR / f"{name.lower()}_roi.png"
        mask_path = OUTPUT_DIR / f"{name.lower()}_roi_mask.png"

        cv2.imwrite(str(crop_path), roi)
        cv2.imwrite(str(mask_path), mask)

        print(
            f"{name}: ROI {roi.shape[1]}x{roi.shape[0]} | "
            f"Mask pixels: {np.count_nonzero(mask)}"
        )

    print("\nAll four ROI previews generated.")


if __name__ == "__main__":
    main()
