import cv2
import numpy as np
from pathlib import Path
import math

ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    ROOT / "screenshots" / "samples"
    / "symbol_crops" / "batch_test"
    / "encounter_region_07_crop.png"
)

OUTPUT_PATH = (
    ROOT / "screenshots" / "samples"
    / "symbol_debug" / "contour_join_test.png"
)

KERNEL_SIZES = [3, 5, 7, 9, 13]


def analyze_contours():

    image = cv2.imread(str(INPUT_PATH))

    if image is None:
        print("Could not load sample image.")
        return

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

    columns = 2
    cell_size = 300
    label_height = 30
    rows = math.ceil(len(KERNEL_SIZES) / columns)

    sheet = np.full(
        (
            rows * (cell_size + label_height),
            columns * cell_size,
            3
        ),
        255,
        dtype=np.uint8
    )

    print("\nEFA - CONTOUR JOIN ANALYZER")
    print("--------------------------------")

    for index, size in enumerate(KERNEL_SIZES):

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (size, size)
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

        candidates = [
            contour for contour in contours
            if cv2.contourArea(contour) >= 100
        ]

        candidates.sort(
            key=cv2.contourArea,
            reverse=True
        )

        overlay = image.copy()

        for contour in candidates:
            cv2.drawContours(
                overlay,
                [contour],
                -1,
                (0, 255, 0),
                2
            )

        print(f"\nKernel: {size}x{size}")
        print(f"Detected contours: {len(candidates)}")

        for number, contour in enumerate(
            candidates[:5], start=1
        ):
            x, y, w, h = cv2.boundingRect(contour)

            print(
                f"  {number}. "
                f"Area={cv2.contourArea(contour):.0f} | "
                f"Size={w}x{h}"
            )

        resized = cv2.resize(
            overlay,
            (cell_size, cell_size)
        )

        row = index // columns
        col = index % columns

        x = col * cell_size
        y = row * (cell_size + label_height)

        sheet[
            y:y + cell_size,
            x:x + cell_size
        ] = resized

        cv2.putText(
            sheet,
            f"Kernel {size}x{size}",
            (x + 8, y + cell_size + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            1
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    cv2.imwrite(str(OUTPUT_PATH), sheet)

    print("\n--------------------------------")
    print(f"Saved: {OUTPUT_PATH}")
    print("CONTOUR JOIN TEST COMPLETED")


if __name__ == "__main__":
    analyze_contours()
