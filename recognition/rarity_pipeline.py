
"""
EFA - RARITY RECOGNITION PIPELINE

Combines existing color, shape, and rarity profile
modules into one diagnostic workflow.

Final rarity classification remains disabled until
the visual features are validated.
"""

import cv2
import numpy as np
from pathlib import Path

from rarity_color_classifier import classify_color
from rarity_shape_classifier import extract_shape_features
from rarity_profiles import RARITY_PROFILES
from rarity_decision_engine import decide_rarity


PROJECT_ROOT = Path(__file__).resolve().parent.parent

SAMPLE_DIR = (
    PROJECT_ROOT
    / "screenshots"
    / "samples"
    / "symbol_crops"
    / "batch_test_02"
)




def analyze_frame(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Could not load image: {image_path}"
        )

    # Detect the emblem components first.
    shape_result = extract_shape_features(image)

    # Use the same detected pixels for color analysis.
    emblem_mask = shape_result.get("emblem_mask")

    if emblem_mask is not None:

        mask_path = (
            PROJECT_ROOT
            / "screenshots"
            / "samples"
            / "symbol_crops"
            / "emblem_mask_debug.png"
        )

        cv2.imwrite(
            str(mask_path),
            emblem_mask
        )

        print(f"\nEmblem mask saved: {mask_path}")

    color_result = classify_color(
        image,
        mask=emblem_mask
    )

    # Remove the pixel array from the printed report.
    shape_result.pop("emblem_mask", None)

        # Make a provisional rarity decision.
    decision = decide_rarity(
        color_result,
        shape_result
    )

    return {
        "image": image_path.name,
        "color": color_result,
        "shape": shape_result,
        "final_rarity": decision["rarity"],
        "confidence": decision["confidence"],
        "reason": decision["reason"],
        "decision_evidence": decision["evidence"]
    }


def print_report(result):

    print("\n========================================")
    print(" EFA - RARITY EVIDENCE REPORT")
    print("========================================")

    print(f"Image: {result['image']}")

    print("\nCOLOR EVIDENCE")
    for key, value in result["color"].items():
        print(f"{key}: {value}")

    print("\nSHAPE EVIDENCE")
    for key, value in result["shape"].items():

        if key == "radial_profile":
            continue

        print(f"{key}: {value}")

    print("\nCLASSIFICATION")
    print(f"Result: {result['final_rarity']}")
    print(f"Confidence: {result['confidence']}")
    print(f"Reason: {result['reason']}")

    print("\nDecision evidence:")
    for item in result["decision_evidence"]:
        print(f"- {item}")


if __name__ == "__main__":

    image_path = SAMPLE_DIR / "symbol_07.png"

    result = analyze_frame(image_path)

    print_report(result)

    print("\nPIPELINE EXECUTION COMPLETED")
