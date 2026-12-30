from pathlib import Path
import cv2
import numpy as np

SOURCE_DIR = Path(
    "screenshots/samples/reference_templates/source_images"
)

OUTPUT_DIR = Path(
    "screenshots/samples/reference_templates/color_masks"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REFERENCES = {
    "COMMON": "common_source.jpeg",
    "RARE": "rare_source.jpeg",
    "LEGENDARY": "legendary_source.jpeg",
    "MYTHIC": "mythic_source.jpeg",
}


def create_mask(name, image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    if name == "COMMON":
        mask = (saturation < 45) & (value >= 40)

    elif name == "RARE":
        mask = (
            (hue >= 90) & (hue <= 135) &
            (saturation >= 60) & (value >= 40)
        )

    elif name == "LEGENDARY":
        mask = (
            (hue >= 15) & (hue <= 38) &
            (saturation >= 60) & (value >= 40)
        )

    elif name == "MYTHIC":
        mask = (
            ((hue >= 75) & (hue <= 89)) |
            ((hue >= 136) & (hue <= 169))
        ) & (saturation >= 60) & (value >= 40)

    return (mask.astype(np.uint8) * 255)


def main():
    for name, filename in REFERENCES.items():
        image = cv2.imread(str(SOURCE_DIR / filename))

        mask = create_mask(name, image)

        output_path = OUTPUT_DIR / f"{name.lower()}_mask.png"
        cv2.imwrite(str(output_path), mask)

        print(
            f"{name}: saved {output_path.name} | "
            f"{np.count_nonzero(mask)} matching pixels"
        )

    print("\nColor-mask previews generated.")


if __name__ == "__main__":
    main()
