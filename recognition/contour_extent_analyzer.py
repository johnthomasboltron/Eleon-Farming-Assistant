import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = (
    ROOT / "screenshots" / "samples"
    / "symbol_crops" / "batch_test"
)

KERNEL_SIZE = 5
MIN_AREA = 100


def analyze_extent():

    paths = sorted(INPUT_DIR.glob("*.png"))

    print("\nEFA - CONTOUR EXTENT ANALYZER")
    print("================================")

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (KERNEL_SIZE, KERNEL_SIZE)
    )

    for path in paths:

        image = cv2.imread(str(path))

        if image is None:
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 40, 100)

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

        contours = sorted(
            [
                c for c in contours
                if cv2.contourArea(c) >= MIN_AREA
            ],
            key=cv2.contourArea,
            reverse=True
        )

        print(f"\n{path.name}")
        print("--------------------------------")

        for i, contour in enumerate(contours[:5], 1):

            area = cv2.contourArea(contour)
            x, y, w, h = cv2.boundingRect(contour)

            box_area = w * h
            extent = area / box_area if box_area else 0

            print(
                f"Contour {i}: "
                f"Area={area:.0f}, "
                f"Box={w}x{h}, "
                f"Extent={extent:.4f}"
            )

    print("\n================================")
    print("ANALYSIS COMPLETED")


if __name__ == "__main__":
    analyze_extent()
