import cv2
from pathlib import Path

INPUT_DIR = Path("screenshots/samples/encounter_animation_02")
OUTPUT_DIR = Path("screenshots/samples/encounter_regions_02")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

image_paths = sorted(INPUT_DIR.glob("*.png"))

print("\nEFA - SECOND ENCOUNTER REGION EXTRACTION")
print("=" * 45)

if not image_paths:
    print("ERROR: No input images found.")
    raise SystemExit

successful = 0

for index, image_path in enumerate(image_paths, start=1):
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"FAILED: {image_path.name}")
        continue

    height, width = image.shape[:2]

    x1 = int(width * 0.20)
    x2 = int(width * 0.80)
    y1 = int(height * 0.20)
    y2 = int(height * 0.80)

    region = image[y1:y2, x1:x2]

    output_path = OUTPUT_DIR / f"encounter_region_{index:02d}.png"

    if cv2.imwrite(str(output_path), region):
        successful += 1
        print(
            f"OK: {image_path.name} -> "
            f"{region.shape[1]}x{region.shape[0]}"
        )

print("\n" + "=" * 45)
print(f"Frames processed: {len(image_paths)}")
print(f"Successful crops: {successful}")
print(f"Output folder: {OUTPUT_DIR}")
