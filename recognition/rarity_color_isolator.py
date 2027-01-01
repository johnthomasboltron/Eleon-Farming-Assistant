
"""
EFA - RARITY COLOR ISOLATOR

Creates independent color-family masks for
experimental emblem localization.

Does not classify rarity or modify production logic.
"""

import cv2
import numpy as np
from pathlib import Path


OUTPUT_DIR = (
    Path(__file__).resolve().parent.parent
    / "screenshots"
    / "samples"
    / "color_isolation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def isolate_color_families(image):

    if image is None:
        raise ValueError("Invalid image.")

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    visible = value >= 40

    masks = {
        "GRAY": (
            visible &
            (saturation < 45)
        ),

        "BLUE": (
            visible &
            (saturation >= 45) &
            (hue >= 90) &
            (hue <= 135)
        ),

        "GOLD": (
            visible &
            (saturation >= 45) &
            (hue >= 15) &
            (hue <= 38)
        ),

        "CYAN_PURPLE": (
            visible &
            (saturation >= 45) &
            (
                ((hue >= 75) & (hue <= 89)) |
                ((hue >= 136) & (hue <= 169))
            )
        )
    }

    return masks


def analyze_mask(mask):

    binary = mask.astype(np.uint8) * 255

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    regions = []

    for index in range(1, count):

        x, y, width, height, area = stats[index]

        if area < 100:
            continue

        regions.append({
            "area": int(area),
            "bbox": [
                int(x),
                int(y),
                int(width),
                int(height)
            ],
            "centroid": [
                round(float(centroids[index][0]), 2),
                round(float(centroids[index][1]), 2)
            ]
        })

    regions.sort(
        key=lambda item: item["area"],
        reverse=True
    )

    return regions


def process_image(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Could not load {image_path}"
        )

    masks = isolate_color_families(image)

    height, width = image.shape[:2]
    total_pixels = height * width

    print("\n" + "=" * 45)
    print(f"IMAGE: {image_path.name}")
    print("=" * 45)

    for family, mask in masks.items():

        pixel_count = int(np.count_nonzero(mask))
        coverage = pixel_count / total_pixels

        output_path = (
            OUTPUT_DIR
            / f"{image_path.stem}_{family.lower()}.png"
        )

        cv2.imwrite(
            str(output_path),
            mask.astype(np.uint8) * 255
        )

        regions = analyze_mask(mask)

        print(f"\n{family}")
        print(f"Pixels: {pixel_count}")
        print(f"Coverage: {coverage:.4f}")
        print(f"Regions: {len(regions)}")

        for region in regions[:5]:
            print(f"  {region}")


if __name__ == "__main__":

    sample_dir = (
        Path(__file__).resolve().parent.parent
        / "screenshots"
        / "samples"
        / "symbol_crops"
        / "batch_test_02"
    )

    image_paths = sorted(
        list(sample_dir.glob("*.png")) +
        list(sample_dir.glob("*.jpg")) +
        list(sample_dir.glob("*.jpeg"))
    )

    print("EFA - COLOR ISOLATION ANALYSIS")
    print(f"Samples: {len(image_paths)}")

    for image_path in image_paths:

        try:
            process_image(image_path)

        except Exception as error:
            print(f"ERROR: {image_path.name}: {error}")

    print("\nCOLOR ISOLATION COMPLETED")
    print(f"Output directory: {OUTPUT_DIR}")
