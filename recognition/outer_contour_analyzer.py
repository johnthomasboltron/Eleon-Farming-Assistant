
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
    / "outer_contour_comparison.png"
)

CANNY_LOW = 40
CANNY_HIGH = 100

KERNEL_SIZES = [3, 5, 7, 9]


def analyze_closing(edges, kernel_size):

    kernel = np.ones(
        (kernel_size, kernel_size),
        dtype=np.uint8
    )

    closed = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    contours, _ = cv2.findContours(
        closed,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    valid = [
        contour for contour in contours
        if cv2.contourArea(contour) > 100
    ]

    valid.sort(
        key=cv2.contourArea,
        reverse=True
    )

    print(f"\nCLOSING KERNEL: {kernel_size}x{kernel_size}")
    print(f"External contours: {len(contours)}")
    print(f"Significant contours: {len(valid)}")

    if valid:
        largest = valid[0]

        area = cv2.contourArea(largest)
        x, y, width, height = cv2.boundingRect(largest)

        print(f"Largest contour area: {area:.2f}")
        print(f"Bounding box: {width} x {height}")
        print(f"Position: ({x}, {y})")

    return closed, valid


def main():

    print("\nEFA - OUTER CONTOUR ISOLATION")
    print("================================")

    image = cv2.imread(str(INPUT_PATH))

    if image is None:
        print(f"Could not load image: {INPUT_PATH}")
        return

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    edges = cv2.Canny(
        gray,
        CANNY_LOW,
        CANNY_HIGH
    )

    panels = []

    for kernel_size in KERNEL_SIZES:

        closed, contours = analyze_closing(
            edges,
            kernel_size
        )

        panel = image.copy()

        # Draw all significant external contours in green.
        if contours:
            cv2.drawContours(
                panel,
                contours,
                -1,
                (0, 255, 0),
                2
            )

        cv2.putText(
            panel,
            f"CLOSING {kernel_size}x{kernel_size}",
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

    cv2.imwrite(
        str(OUTPUT_PATH),
        comparison
    )

    print(f"\nComparison saved: {OUTPUT_PATH}")
    print("\nOUTER CONTOUR ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
