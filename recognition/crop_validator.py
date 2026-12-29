import cv2
from pathlib import Path
import math

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = (
    ROOT / "screenshots" / "samples"
    / "symbol_crops" / "batch_test"
)

OUTPUT_PATH = (
    ROOT / "screenshots" / "samples"
    / "symbol_debug" / "crop_validation.png"
)

def create_contact_sheet():

    files = sorted(INPUT_DIR.glob("*.png"))

    if not files:
        print("No cropped images found.")
        return

    columns = 4
    cell_size = 180
    rows = math.ceil(len(files) / columns)

    sheet = cv2.cvtColor(
        cv2.UMat(
            255 * __import__("numpy").ones(
                (rows * (cell_size + 25),
                 columns * cell_size, 3),
                dtype="uint8"
            )
        ).get(),
        cv2.COLOR_RGB2BGR
    )

    for index, path in enumerate(files):

        image = cv2.imread(str(path))

        if image is None:
            continue

        image = cv2.resize(
            image,
            (cell_size, cell_size)
        )

        row = index // columns
        col = index % columns

        x = col * cell_size
        y = row * (cell_size + 25)

        sheet[
            y:y + cell_size,
            x:x + cell_size
        ] = image

        cv2.putText(
            sheet,
            f"Sample {index + 1}",
            (x + 5, y + cell_size + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    cv2.imwrite(str(OUTPUT_PATH), sheet)

    print("Contact sheet created!")
    print(f"Samples: {len(files)}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    create_contact_sheet()
