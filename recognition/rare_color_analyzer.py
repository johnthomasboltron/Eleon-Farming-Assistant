import cv2
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = (
    PROJECT_ROOT
    / "screenshots"
    / "samples"
    / "symbol_crops"
    / "batch_test_02"
)

THRESHOLD = 120
MIN_AREA = 1000
MAX_AREA = 20000

SATURATION_THRESHOLD = 40


def analyze_full_image(image):

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    saturation = hsv[:, :, 1]
    hue = hsv[:, :, 0]

    colored_mask = (
        saturation > SATURATION_THRESHOLD
    )

    colored_pixels = hsv[colored_mask]

    total_pixels = image.shape[0] * image.shape[1]

    colored_percentage = (
        len(colored_pixels) / total_pixels
    ) * 100

    print("\nFULL IMAGE COLOR ANALYSIS")
    print("------------------------")
    print(f"Colored Pixels: {colored_percentage:.2f}%")

    if len(colored_pixels) > 0:

        print(
            f"Median Hue: "
            f"{np.median(colored_pixels[:, 0]):.2f}"
        )

        print(
            f"Median Saturation: "
            f"{np.median(colored_pixels[:, 1]):.2f}"
        )

    else:

        print("Median Hue: None")
        print("Median Saturation: 0.00")


def analyze_components(image):

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    _, binary = cv2.threshold(
        blurred,
        THRESHOLD,
        255,
        cv2.THRESH_BINARY
    )

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(binary, 8)
    )

    print("\nCOMPONENT COLOR ANALYSIS")
    print("------------------------")

    for component_id in range(1, count):

        area = int(
            stats[component_id, cv2.CC_STAT_AREA]
        )

        if not MIN_AREA <= area <= MAX_AREA:
            continue

        pixels = hsv[labels == component_id]

        colored = pixels[
            pixels[:, 1] > SATURATION_THRESHOLD
        ]

        if len(colored) > 0:

            median_hue = float(
                np.median(colored[:, 0])
            )

            median_saturation = float(
                np.median(colored[:, 1])
            )

        else:

            median_hue = None
            median_saturation = 0

        colored_percentage = (
            len(colored) / len(pixels)
        ) * 100

        print(f"\nArea: {area}")
        print(f"Median Hue: {median_hue}")
        print(
            f"Median Saturation: "
            f"{median_saturation:.2f}"
        )
        print(
            f"Colored Pixels: "
            f"{colored_percentage:.2f}%"
        )


def main():

    files = sorted(INPUT_DIR.glob("*.png"))

    print("EFA - FULL IMAGE COLOR ANALYZER")
    print(f"Images found: {len(files)}")

    for index, path in enumerate(files, start=1):

        image = cv2.imread(str(path))

        if image is None:
            continue

        print(f"\n{'=' * 40}")
        print(f"IMAGE {index}: {path.name}")
        print("=" * 40)

        analyze_full_image(image)
        analyze_components(image)


if __name__ == "__main__":
    main()
