import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = (
    ROOT / "screenshots" / "samples"
    / "symbol_crops" / "batch_test"
)

REFERENCE_FRAME = "encounter_region_07_crop.png"

KERNEL_SIZE = 5
MIN_AREA = 100


def extract_contours(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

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

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (KERNEL_SIZE, KERNEL_SIZE)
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

    contours = [
        contour for contour in contours
        if cv2.contourArea(contour) >= MIN_AREA
    ]

    return sorted(
        contours,
        key=cv2.contourArea,
        reverse=True
    )


def describe_contour(contour):

    area = cv2.contourArea(contour)

    x, y, w, h = cv2.boundingRect(contour)

    center_x = x + w / 2
    center_y = y + h / 2

    extent = area / (w * h) if w * h else 0

    return {
        "area": area,
        "x": x,
        "y": y,
        "width": w,
        "height": h,
        "center_x": center_x,
        "center_y": center_y,
        "extent": extent
    }


def analyze():

    reference_path = INPUT_DIR / REFERENCE_FRAME

    image = cv2.imread(str(reference_path))

    if image is None:
        print("ERROR: Reference image not found.")
        return

    contours = extract_contours(image)

    if len(contours) < 5:
        print("ERROR: Not enough contours detected.")
        return

    print("\nEFA - COMMON EMBLEM GEOMETRY BASELINE")
    print("======================================")

    print(f"Reference: {REFERENCE_FRAME}")
    print(f"Image size: {image.shape[1]}x{image.shape[0]}")

    measurements = [
        describe_contour(contour)
        for contour in contours[:5]
    ]

    # Calculate the average center of the five components.
    center_x = np.mean([
        item["center_x"] for item in measurements
    ])

    center_y = np.mean([
        item["center_y"] for item in measurements
    ])

    print(f"\nEstimated component center:")
    print(f"X: {center_x:.2f}")
    print(f"Y: {center_y:.2f}")

    print("\nCOMPONENT MEASUREMENTS")
    print("--------------------------------------")

    for index, item in enumerate(measurements, 1):

        relative_x = item["center_x"] - center_x
        relative_y = item["center_y"] - center_y

        print(f"\nComponent {index}")
        print(f"Area: {item['area']:.0f}")
        print(
            f"Bounding box: "
            f"{item['width']}x{item['height']}"
        )
        print(
            f"Center: "
            f"({item['center_x']:.1f}, "
            f"{item['center_y']:.1f})"
        )
        print(
            f"Relative position: "
            f"({relative_x:.1f}, {relative_y:.1f})"
        )
        print(f"Extent: {item['extent']:.4f}")

    print("\n======================================")
    print("BASELINE ANALYSIS COMPLETED")


if __name__ == "__main__":
    analyze()
