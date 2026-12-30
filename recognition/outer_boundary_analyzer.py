
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    ROOT / "screenshots" / "samples"
    / "symbol_crops" / "batch_test"
    / "encounter_region_07_crop.png"
)

OUTPUT_PATH = (
    ROOT / "screenshots" / "samples"
    / "outer_edge_comparison.png"
)

CANNY_SETTINGS = [
    (20, 60),
    (40, 100),
    (60, 140),
    (80, 180)
]


def main():

    print("\nEFA - OUTER EDGE COMPARISON")
    print("============================")

    image = cv2.imread(str(INPUT_PATH))

    if image is None:
        print(f"Could not load: {INPUT_PATH}")
        return

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    panels = []

    for lower, upper in CANNY_SETTINGS:

        edges = cv2.Canny(gray, lower, upper)

        edge_pixels = cv2.countNonZero(edges)

        print(
            f"\nCanny ({lower}, {upper})"
            f"\nEdge pixels: {edge_pixels}"
        )

        panel = cv2.cvtColor(
            edges,
            cv2.COLOR_GRAY2BGR
        )

        cv2.putText(
            panel,
            f"CANNY {lower}-{upper}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

        panels.append(panel)

    comparison = np.hstack(panels)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    cv2.imwrite(str(OUTPUT_PATH), comparison)

    print(f"\nSaved: {OUTPUT_PATH}")
    print("\nEDGE COMPARISON COMPLETED")


if __name__ == "__main__":
    main()
