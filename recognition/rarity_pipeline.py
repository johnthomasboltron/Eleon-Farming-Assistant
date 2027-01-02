
"""
EFA - RARITY RECOGNITION PIPELINE

Reusable image-based recognition interface.

Supports:
- Individual image files
- OpenCV images already held in memory
- Batch reference testing

Classification remains experimental until independently
validated against real encounter samples.
"""

import cv2
import numpy as np
from pathlib import Path

try:
    from .rarity_color_classifier import classify_color
    from .rarity_shape_classifier import extract_shape_features
    from .rarity_decision_engine import decide_rarity
except ImportError:
    from rarity_color_classifier import classify_color
    from rarity_shape_classifier import extract_shape_features
    from rarity_decision_engine import decide_rarity


PROJECT_ROOT = Path(__file__).resolve().parent.parent

SAMPLE_DIR = (
    PROJECT_ROOT
    / "screenshots"
    / "samples"
    / "symbol_crops"
    / "batch_test_02"
)


def create_color_roi(image):
    """Create a central-region mask for color analysis."""

    height, width = image.shape[:2]

    mask = np.zeros((height, width), dtype=np.uint8)

    x1 = int(width * 0.15)
    x2 = int(width * 0.85)

    y1 = int(height * 0.15)
    y2 = int(height * 0.85)

    mask[y1:y2, x1:x2] = 255

    return mask


def analyze_image(
    image,
    image_name="live_frame",
    save_debug=False,
    localization_score=None,
    min_localization_score=0.45
):
    """
    Analyze an image already loaded into OpenCV.

    Input:
        image: BGR NumPy image
        image_name: descriptive image identifier
        save_debug: optionally save the experimental shape mask
    """

    if image is None:
        raise ValueError("Image is empty.")

    if not isinstance(image, np.ndarray):
        raise TypeError("Expected an OpenCV NumPy image.")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a three-channel BGR image.")

    if localization_score is not None:
        if localization_score < min_localization_score:
            return {
                "image": image_name,
                "color": {},
                "shape": {},
                "status": "LOW_LOCALIZATION_CONFIDENCE",
                "final_rarity": "UNKNOWN",
                "confidence": 0.0,
                "reason": (
                    f"Template similarity {localization_score:.4f} "
                    f"is below the required "
                    f"{min_localization_score:.4f}."
                ),
                "decision_evidence": []
            }

    # Stage 1: Color analysis
    color_roi = create_color_roi(image)

    color_result = classify_color(
        image,
        mask=color_roi
    )

    # Stage 2: Shape analysis
    shape_result = extract_shape_features(image)

    emblem_mask = shape_result.get("emblem_mask")

    if save_debug and emblem_mask is not None:
        mask_path = (
            PROJECT_ROOT
            / "screenshots"
            / "samples"
            / "symbol_crops"
            / "emblem_mask_debug.png"
        )

        cv2.imwrite(str(mask_path), emblem_mask)

    # Remove image data from the returned report.
    shape_result.pop("emblem_mask", None)

    # Stage 3: Decision
    decision = decide_rarity(
        color_result,
        shape_result
    )

    return {
        "image": image_name,
        "color": color_result,
        "shape": shape_result,
        "status": decision["status"],
        "final_rarity": decision["rarity"],
        "confidence": decision["confidence"],
        "reason": decision["reason"],
        "decision_evidence": decision["evidence"]
    }


def analyze_frame(image_path, save_debug=True):
    """Load an image file and pass it to the reusable image analyzer."""

    image_path = Path(image_path)

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not load image: {image_path}")

    return analyze_image(
        image,
        image_name=image_path.name,
        save_debug=save_debug
    )


def print_report(result):

    print("\n========================================")
    print(" EFA - RARITY EVIDENCE REPORT")
    print("========================================")

    print(f"Image: {result['image']}")
    print(f"Status: {result['status']}")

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

    image_paths = sorted(
        list(SAMPLE_DIR.glob("*.png")) +
        list(SAMPLE_DIR.glob("*.jpg")) +
        list(SAMPLE_DIR.glob("*.jpeg"))
    )

    print("EFA - BATCH RARITY RECOGNITION")
    print("=" * 45)
    print(f"Samples found: {len(image_paths)}")

    if not image_paths:
        print("No image samples found.")
        raise SystemExit(1)

    results = []

    for image_path in image_paths:

        print(f"\nProcessing: {image_path.name}")

        try:
            result = analyze_frame(image_path)
            results.append(result)
            print_report(result)

        except Exception as error:
            print(f"ERROR processing {image_path.name}: {error}")

    print("\n========================================")
    print(" BATCH SUMMARY")
    print("========================================")

    for result in results:
        print(
            f"{result['image']}: "
            f"{result['status']} - "
            f"{result['final_rarity']} "
            f"({result['confidence']})"
        )

    print("\nPIPELINE EXECUTION COMPLETED")
