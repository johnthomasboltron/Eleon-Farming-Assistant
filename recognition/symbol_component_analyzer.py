import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = (
    ROOT / "screenshots" / "samples"
    / "encounter_regions"
)

OUTPUT_DIR = (
    ROOT / "screenshots" / "samples"
    / "symbol_crops" / "batch_test"
)

# Coordinates measured from encounter_region_07.
CENTER_X = 528
CENTER_Y = 321
CROP_SIZE = 600


def batch_extract():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    image_files = sorted(INPUT_DIR.glob("*.png"))

    if not image_files:
        print("No encounter samples found.")
        return

    print("\nEFA - BATCH EMBLEM CROP TEST")
    print("--------------------------------")

    successful = 0

    for image_path in image_files:

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"FAILED: {image_path.name}")
            continue

        height, width = image.shape[:2]

        half = CROP_SIZE // 2

        left = CENTER_X - half
        top = CENTER_Y - half
        right = left + CROP_SIZE
        bottom = top + CROP_SIZE

        # Prevent invalid crop coordinates.
        if (
            left < 0 or top < 0
            or right > width or bottom > height
        ):
            print(f"OUT OF BOUNDS: {image_path.name}")
            continue

        crop = image[top:bottom, left:right]

        output_path = (
            OUTPUT_DIR / f"{image_path.stem}_crop.png"
        )

        if cv2.imwrite(str(output_path), crop):
            successful += 1
            print(
                f"OK: {image_path.name} "
                f"-> {crop.shape[1]}x{crop.shape[0]}"
            )
        else:
            print(f"SAVE FAILED: {image_path.name}")

    print("--------------------------------")
    print(f"Total samples: {len(image_files)}")
    print(f"Successful crops: {successful}")
    print(f"Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    batch_extract()
