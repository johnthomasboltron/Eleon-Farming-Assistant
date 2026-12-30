
import cv2
import numpy as np
from pathlib import Path


# ==========================================
# EFA - RARITY CLASSIFIER
# Initial feature extraction module
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SUPPORTED_RARITIES = (
    "COMMON",
    "RARE",
    "LEGENDARY",
    "MYTHIC",
    "UNKNOWN"
)


def extract_color_features(image):
    """
    Extract general color information from an image.

    This does not classify rarity yet.
    """

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    saturation = hsv[:, :, 1]
    hue = hsv[:, :, 0]

    colored_pixels = saturation > 40

    colored_percentage = (
        np.count_nonzero(colored_pixels)
        / colored_pixels.size
    ) * 100

    if np.any(colored_pixels):
        median_hue = float(
            np.median(hue[colored_pixels])
        )

        median_saturation = float(
            np.median(saturation[colored_pixels])
        )
    else:
        median_hue = None
        median_saturation = None

    return {
        "colored_percentage": round(colored_percentage, 2),
        "median_hue": (
            round(median_hue, 2)
            if median_hue is not None else None
        ),
        "median_saturation": (
            round(median_saturation, 2)
            if median_saturation is not None else None
        )
    }


def extract_shape_features(image):
    """
    Extract preliminary shape measurements.

    These measurements are diagnostic only.
    They are not yet validated rarity rules.
    """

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
        120,
        255,
        cv2.THRESH_BINARY
    )

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    valid_contours = [
        contour
        for contour in contours
        if cv2.contourArea(contour) >= 100
    ]

    if not valid_contours:
        return {
            "contour_count": 0,
            "largest_area": 0,
            "aspect_ratio": None,
            "solidity": None
        }

    largest = max(
        valid_contours,
        key=cv2.contourArea
    )

    area = cv2.contourArea(largest)

    x, y, width, height = cv2.boundingRect(largest)

    aspect_ratio = (
        width / height if height else None
    )

    hull = cv2.convexHull(largest)
    hull_area = cv2.contourArea(hull)

    solidity = (
        area / hull_area
        if hull_area > 0 else None
    )

    return {
        "contour_count": len(valid_contours),
        "largest_area": round(area, 2),
        "aspect_ratio": (
            round(aspect_ratio, 3)
            if aspect_ratio is not None else None
        ),
        "solidity": (
            round(solidity, 3)
            if solidity is not None else None
        )
    }


def extract_features(image):
    """
    Combine color and shape measurements.
    """

    if image is None:
        raise ValueError("Image could not be loaded.")

    return {
        "color": extract_color_features(image),
        "shape": extract_shape_features(image)
    }


def analyze_image(image_path):
    """
    Load an image and extract its features.
    """

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Could not load image: {image_path}"
        )

    return extract_features(image)


if __name__ == "__main__":

    sample_folder = (
        PROJECT_ROOT
        / "screenshots"
        / "samples"
        / "symbol_crops"
        / "batch_test_02"
    )

    image_files = sorted(
        sample_folder.glob("*.png")
    )

    print("\n========================================")
    print(" EFA - RARITY FEATURE EXTRACTOR")
    print("========================================")

    if not image_files:
        print("No sample images found.")
    else:
        sample_path = image_files[6]

        features = analyze_image(sample_path)

        print(f"\nSample: {sample_path.name}")

        print("\nCOLOR FEATURES")
        for key, value in features["color"].items():
            print(f"{key}: {value}")

        print("\nSHAPE FEATURES")
        for key, value in features["shape"].items():
            print(f"{key}: {value}")

    print("\nFEATURE EXTRACTION COMPLETED")
