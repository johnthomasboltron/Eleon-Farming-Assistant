import cv2
from pathlib import Path

INPUT_DIR = Path("screenshots/samples/encounter_regions_02")
OUTPUT_DIR = Path("screenshots/samples/symbol_crops/batch_test_02")

CENTER_X = 528
CENTER_Y = 321
CROP_SIZE = 600

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

image_paths = sorted(INPUT_DIR.glob("*.png"))

print("\nEFA - SECOND EMBLEM CROP TEST")
print("=" * 40)

successful = 0

for image_path in image_paths:
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"FAILED: {image_path.name}")
        continue

    height, width = image.shape[:2]

    x1 = CENTER_X - CROP_SIZE // 2
    y1 = CENTER_Y - CROP_SIZE // 2
    x2 = x1 + CROP_SIZE
    y2 = y1 + CROP_SIZE

    if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
        print(f"OUT OF BOUNDS: {image_path.name}")
        continue

    crop = image[y1:y2, x1:x2]

    output_path = OUTPUT_DIR / image_path.name.replace(
        "encounter_region", "symbol"
    )

    if cv2.imwrite(str(output_path), crop):
        successful += 1
        print(f"OK: {image_path.name} -> {crop.shape[1]}x{crop.shape[0]}")

print("\n" + "=" * 40)
print(f"Frames processed: {len(image_paths)}")
print(f"Successful crops: {successful}")
print(f"Output folder: {OUTPUT_DIR}")
