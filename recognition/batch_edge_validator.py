import cv2
import numpy as np
from pathlib import Path
import math

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = (
    ROOT / "screenshots" / "samples"
    / "symbol_crops" / "batch_test"
)

OUTPUT_DIR = (
    ROOT / "screenshots" / "samples"
    / "symbol_debug"
)

OUTPUT_PATH = OUTPUT_DIR / "batch_edge_validation.png"


def validate_edges():

    files = sorted(INPUT_DIR.glob("*.png"))

    if not files:
        print("No emblem crops found.")
        return

    columns = 4
    cell_size = 180
    label_height = 24
    rows = math.ceil(len(files) / columns)

    sheet = np.full(
        (
            rows * (cell_size + label_height),
            columns * cell_size,
            3
        ),
        255,
        dtype=np.uint8
    )

    successful = 0

    print("\nEFA - BATCH EDGE VALIDATOR")
    print("--------------------------------")

    for index, path in enumerate(files):

        image = cv2.imread(str(path))

        if image is None:
            print(f"FAILED: {path.name}")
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

        contours, _ = cv2.findContours(
            edges,
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE
        )

        overlay = image.copy()
        visible = 0

        for contour in contours:

            if cv2.contourArea(contour) < 100:
                continue

            cv2.drawContours(
                overlay,
                [contour],
                -1,
                (0, 255, 0),
                2
            )

            visible += 1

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
            f"Sample {index + 1}",
            (x + 5, y + cell_size + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1
        )

        successful += 1

        print(
            f"{path.name}: "
            f"{visible} visible contours"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    cv2.imwrite(
        str(OUTPUT_PATH),
        sheet
    )

    print("--------------------------------")
    print(f"Processed: {successful}/{len(files)}")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    validate_edges()
