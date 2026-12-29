import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = (
    ROOT / "screenshots" / "samples"
    / "symbol_crops" / "batch_test"
)

KERNEL_SIZE = 5
MIN_AREA = 100


def analyze_geometry():

    image_paths = sorted(INPUT_DIR.glob("*.png"))

    if not image_paths:
        print("No images found.")
        return

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (KERNEL_SIZE, KERNEL_SIZE)
    )

    print("\nEFA - CONTOUR GEOMETRY ANALYZER")
    print("================================")
    print(f"Kernel: {KERNEL_SIZE}x{KERNEL_SIZE}")

    for image_path in image_paths:

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Could not load {image_path.name}")
            continue

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        blurred = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        edges = cv2.Canny(
            blurred,
            40,
            100
        )

        joined = cv2.morphologyEx(
            edges,
            cv2.MORPH_CLOSE,
            kernel
        )

        contours, _ = cv2.findContours(
            joined,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        candidates = sorted(
            [
                c for c in contours
                if cv2.contourArea(c) >= MIN_AREA
            ],
            key=cv2.contourArea,
            reverse=True
        )

        print(f"\nIMAGE: {image_path.name}")
        print("--------------------------------")

        if not candidates:
            print("No significant contours found.")
            continue

        for index, contour in enumerate(
            candidates[:5],
            start=1
        ):

            area = cv2.contourArea(contour)

            x, y, w, h = cv2.boundingRect(contour)

            center_x = x + w / 2
            center_y = y + h / 2

            aspect_ratio = w / h if h else 0

            print(
                f"Contour {index}\n"
                f"  Area: {area:.0f}\n"
                f"  Bounding box: {w}x{h}\n"
                f"  Position: ({x}, {y})\n"
                f"  Center: ({center_x:.1f}, {center_y:.1f})\n"
                f"  Aspect ratio: {aspect_ratio:.3f}"
            )

    print("\n================================")
    print("GEOMETRY ANALYSIS COMPLETED")


if __name__ == "__main__":
    analyze_geometry()
