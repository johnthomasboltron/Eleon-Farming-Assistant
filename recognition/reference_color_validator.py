
"""
EFA - FOUR-RARITY COLOR VALIDATION

Uses the production rarity color classifier.
No duplicated color-classification rules.
"""

from pathlib import Path

import cv2

from rarity_color_classifier import classify_color


SOURCE_DIR = Path(
    "screenshots/samples/reference_templates/source_images"
)

REFERENCES = {
    "COMMON": "common_source.jpeg",
    "RARE": "rare_source.jpeg",
    "LEGENDARY": "legendary_source.jpeg",
    "MYTHIC": "mythic_source.jpeg",
}

FAMILY_TO_RARITY = {
    "gray": "COMMON",
    "blue": "RARE",
    "yellow_gold": "LEGENDARY",
    "cyan_purple": "MYTHIC",
    "unknown": "UNKNOWN",
}


def classify_reference(image):

    result = classify_color(image)

    predicted = FAMILY_TO_RARITY.get(
        result["color_family"],
        "UNKNOWN"
    )

    confidence = result["confidence"]
    evidence = result.get("evidence", {})

    # Preserve the existing three-value return format
    # so reference_robustness_test.py remains compatible.
    if isinstance(evidence, dict):

        scores = evidence.get("color_ratios", {})

        if predicted == "COMMON":
            scores = {
                "COMMON": confidence
            }

    else:
        scores = {}

    return predicted, confidence, scores


def main():

    print("=" * 55)
    print("EFA - FOUR-RARITY COLOR VALIDATION")
    print("Production classifier integration")
    print("=" * 55)

    correct = 0
    total = len(REFERENCES)

    for expected, filename in REFERENCES.items():

        path = SOURCE_DIR / filename
        image = cv2.imread(str(path))

        if image is None:
            print(f"\n{expected}: IMAGE NOT FOUND")
            continue

        height, width = image.shape[:2]

        roi = image[
            int(height * 0.15):int(height * 0.85),
            int(width * 0.30):int(width * 0.70)
        ]

        result = classify_color(roi)

        predicted = FAMILY_TO_RARITY.get(
            result["color_family"],
            "UNKNOWN"
        )

        confidence = result["confidence"]
        evidence = result.get("evidence", {})

        passed = predicted == expected

        if passed:
            correct += 1

        print(f"\nExpected: {expected}")
        print(f"Predicted: {predicted}")
        print(f"Confidence: {confidence:.3f}")

        print("Color evidence:")

        if isinstance(evidence, dict):

            for key, value in evidence.items():
                print(f"  {key}: {value}")

        else:
            print(f"  {evidence}")

        print("Result:", "PASS" if passed else "REVIEW")

    print("\n" + "=" * 55)
    print(f"Production reference matches: {correct}/{total}")
    print("Reference matching is not live-game accuracy.")
    print("=" * 55)


if __name__ == "__main__":
    main()
