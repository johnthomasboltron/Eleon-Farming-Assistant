
"""
EFA - RARITY COLOR CLASSIFIER

Recognizes four emblem color families:
GRAY, BLUE, YELLOW_GOLD, CYAN_PURPLE.

Supports an optional shared emblem mask.
Reports individual color-band evidence for diagnostics.
"""

import cv2
import numpy as np


MIN_VISIBLE_PIXELS = 20
MIN_COLORED_PIXELS = 20

GRAY_SATURATION_MAX = 45
COLORED_SATURATION_MIN = 45

GRAY_RATIO_THRESHOLD = 0.65
MIN_CLASSIFICATION_CONFIDENCE = 0.35

HUE_RANGES = {
    "blue": (90, 135),
    "yellow_gold": (15, 38),
    "cyan": (75, 89),
    "purple": (136, 169),
}


def classify_color(image, mask=None):

    if image is None:
        raise ValueError("Invalid image.")

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    region = np.ones(image.shape[:2], dtype=bool)

    if mask is not None:

        if mask.shape != image.shape[:2]:
            raise ValueError(
                "Mask dimensions must match image dimensions."
            )

        region &= mask > 0

    visible = region & (value >= 40)
    visible_count = int(np.count_nonzero(visible))

    if visible_count < MIN_VISIBLE_PIXELS:
        return {
            "color_family": "unknown",
            "confidence": 0.0,
            "evidence": "Insufficient visible emblem pixels."
        }

    selected_saturation = saturation[visible]

    gray_count = int(np.count_nonzero(
        selected_saturation < GRAY_SATURATION_MAX
    ))

    gray_ratio = gray_count / visible_count

    if gray_ratio >= GRAY_RATIO_THRESHOLD:
        return {
            "color_family": "gray",
            "confidence": round(float(gray_ratio), 3),
            "visible_pixels": visible_count,
            "colored_pixels": visible_count - gray_count,
            "evidence": {
                "gray_pixels": gray_count,
                "gray_ratio": round(float(gray_ratio), 3)
            }
        }

    colored = (
        visible &
        (saturation >= COLORED_SATURATION_MIN)
    )

    selected_hues = hue[colored]
    colored_count = len(selected_hues)

    if colored_count < MIN_COLORED_PIXELS:
        return {
            "color_family": "unknown",
            "confidence": 0.0,
            "visible_pixels": visible_count,
            "colored_pixels": colored_count,
            "evidence": "Insufficient colored emblem pixels."
        }

    band_counts = {}

    for band, (lower, upper) in HUE_RANGES.items():

        band_counts[band] = int(np.count_nonzero(
            (selected_hues >= lower) &
            (selected_hues <= upper)
        ))

    color_counts = {
        "blue": band_counts["blue"],
        "yellow_gold": band_counts["yellow_gold"],
        "cyan_purple": (
            band_counts["cyan"] +
            band_counts["purple"]
        )
    }

    family, count = max(
        color_counts.items(),
        key=lambda item: item[1]
    )

    confidence = count / colored_count

    if confidence < MIN_CLASSIFICATION_CONFIDENCE:
        family = "unknown"

    color_ratios = {
        key: round(value / colored_count, 3)
        for key, value in color_counts.items()
    }

    band_ratios = {
        key: round(value / colored_count, 3)
        for key, value in band_counts.items()
    }

    return {
        "color_family": family,
        "confidence": round(float(confidence), 3),
        "visible_pixels": visible_count,
        "colored_pixels": colored_count,
        "evidence": {
            "color_counts": color_counts,
            "color_ratios": color_ratios,
            "individual_bands": band_counts,
            "band_ratios": band_ratios
        }
    }


if __name__ == "__main__":

    print("EFA - RARITY COLOR CLASSIFIER")
    print("Supported families:")
    print("- Gray")
    print("- Blue")
    print("- Yellow/Gold")
    print("- Cyan/Purple")
    print()
    print("Individual cyan and purple evidence enabled.")
