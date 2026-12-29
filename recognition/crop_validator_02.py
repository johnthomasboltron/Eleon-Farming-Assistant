import cv2
from pathlib import Path
import math

INPUT_DIR = Path("screenshots/samples/symbol_crops/batch_test_02")
OUTPUT_FILE = Path("screenshots/samples/symbol_crops/contact_sheet_02.png")

files = sorted(INPUT_DIR.glob("*.png"))

if not files:
    print("No crops found.")
    raise SystemExit

columns = 4
cell_size = 180
label_height = 25
rows = math.ceil(len(files) / columns)

sheet = 255 * __import__("numpy").ones(
    (rows * (cell_size + label_height),
     columns * cell_size, 3),
    dtype="uint8"
)

for index, file in enumerate(files):
    image = cv2.imread(str(file))

    if image is None:
        continue

    image = cv2.resize(image, (cell_size, cell_size))

    row = index // columns
    col = index % columns

    x = col * cell_size
    y = row * (cell_size + label_height)

    sheet[y:y + cell_size, x:x + cell_size] = image

    cv2.putText(
        sheet,
        f"Frame {index + 1}",
        (x + 5, y + cell_size + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        1
    )

cv2.imwrite(str(OUTPUT_FILE), sheet)

print(f"Frames included: {len(files)}")
print(f"Contact sheet saved: {OUTPUT_FILE}")
