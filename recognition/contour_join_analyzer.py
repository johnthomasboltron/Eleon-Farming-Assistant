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
    / "symbol_debug" / "batch_contour_join"
)

KERNEL_SIZES = [3, 5, 7, 9, 13]

COLUMNS = 4
CELL_SIZE = 240
LABEL_HEIGHT = 30


def analyze_contours():

    image_paths = sorted(INPUT_DIR.glob("*.png"))

    if not image_paths:
        print("No PNG images found.")
        return

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nEFA - BATCH CONTOUR JOIN ANALYZER")
    print("--------------------------------")

    for size in KERNEL_SIZES:

        results = []

        rows = math.ceil(len(image_paths) / COLUMNS)

        sheet = np.full(
            (
                rows * (CELL_SIZE + LABEL_HEIGHT),
                COLUMNS * CELL_SIZE,
                3
            ),
            255,
            dtype=np.uint8
        )

        print(f"\nKERNEL: {size}x{size}")
        print("--------------------------------")

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (size, size)
        )

        for index, image_path in enumerate(image_paths):

            image = cv2.imread(str(image_path))

            if image is None:
                print(f"Could not load: {image_path.name}")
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

            candidates = [
                contour for contour in contours
                if cv2.contourArea(contour) >= 100
            ]

            candidates.sort(
                key=cv2.contourArea,
                reverse=True
            )

            overlay = image.copy()

            cv2.drawContours(
                overlay,
                candidates,
                -1,
                (0, 255, 0),
                2
            )

            count = len(candidates)

            largest_area = (
                cv2.contourArea(candidates[0])
                if candidates else 0
            )

            results.append({
                "name": image_path.name,
                "count": count,
                "largest_area": largest_area
            })

            print(
                f"{image_path.name} | "
                f"Contours: {count} | "
                f"Largest area: {largest_area:.0f}"
            )

            resized = cv2.resize(
                overlay,
                (CELL_SIZE, CELL_SIZE)
            )

            row = index // COLUMNS
            col = index % COLUMNS

            x = col * CELL_SIZE
            y = row * (CELL_SIZE + LABEL_HEIGHT)

            sheet[
                y:y + CELL_SIZE,
                x:x + CELL_SIZE
            ] = resized

            cv2.putText(
                sheet,
                f"{image_path.stem} | C:{count}",
                (x + 5, y + CELL_SIZE + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 0, 0),
                1
            )

        output_path = OUTPUT_DIR / f"kernel_{size:02d}.png"

        cv2.imwrite(
            str(output_path),
            sheet
        )

        if results:
            counts = [item["count"] for item in results]

            print("\nKERNEL SUMMARY")
            print(f"Frames analyzed: {len(results)}")
            print(f"Average contours: {np.mean(counts):.2f}")
            print(f"Minimum contours: {min(counts)}")
            print(f"Maximum contours: {max(counts)}")

        print(f"Saved: {output_path}")

    print("\n--------------------------------")
    print("BATCH CONTOUR JOIN TEST COMPLETED")


if __name__ == "__main__":
    analyze_contours()
