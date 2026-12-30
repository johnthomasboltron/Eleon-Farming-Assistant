from pathlib import Path
import cv2
import numpy as np

from reference_color_validator import classify_reference

SOURCE_DIR = Path(
    "screenshots/samples/reference_templates/source_images"
)

REFERENCES = {
    "COMMON": "common_source.jpeg",
    "RARE": "rare_source.jpeg",
    "LEGENDARY": "legendary_source.jpeg",
    "MYTHIC": "mythic_source.jpeg",
}

TESTS = {
    "Original": (1.0, 0),
    "Darker": (0.8, -10),
    "Brighter": (1.15, 10),
    "Lower contrast": (0.8, 0),
}


def main():
    passed = 0
    total = 0

    print("EFA - REFERENCE COLOR ROBUSTNESS TEST")
    print("=" * 55)

    for expected, filename in REFERENCES.items():
        image = cv2.imread(str(SOURCE_DIR / filename))

        if image is None:
            print("Missing:", filename)
            continue

        height, width = image.shape[:2]

        roi = image[
            int(height * 0.15):int(height * 0.85),
            int(width * 0.30):int(width * 0.70)
        ]

        print(f"\n{expected}")

        for test_name, (alpha, beta) in TESTS.items():
            adjusted = cv2.convertScaleAbs(
                roi,
                alpha=alpha,
                beta=beta
            )

            predicted, confidence, _ = classify_reference(adjusted)

            success = predicted == expected

            passed += int(success)
            total += 1

            print(
                f"  {test_name:<16} "
                f"{predicted:<10} "
                f"{confidence:.3f} "
                f"{'PASS' if success else 'REVIEW'}"
            )

    print("\n" + "=" * 55)
    print(f"Reference variation matches: {passed}/{total}")
    print("These are derived-reference tests, not live accuracy.")


if __name__ == "__main__":
    main()
