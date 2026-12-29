import cv2
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REGION_DIR = (
    PROJECT_ROOT
    / "screenshots"
    / "samples"
    / "encounter_regions"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "screenshots"
    / "samples"
    / "symbol_debug"
)

CROP_DIR = (
    PROJECT_ROOT
    / "screenshots"
    / "samples"
    / "symbol_crops"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CROP_DIR.mkdir(parents=True, exist_ok=True)


def inspect_symbols():

    image_files = sorted(REGION_DIR.glob("*.png"))

    if not image_files:
        print("No encounter regions found.")
        return

    print("\n================================")
    print(" EFA - MAIN SYMBOL DETECTOR")
    print("================================")

    for index, image_path in enumerate(image_files, start=1):

        frame = cv2.imread(str(image_path))

        if frame is None:
            print(f"Could not load: {image_path.name}")
            continue

        height, width = frame.shape[:2]

        # Restrict detection to the central emblem area.
        left = int(width * 0.15)
        right = int(width * 0.72)
        top = int(height * 0.10)
        bottom = int(height * 0.90)

        roi = frame[top:bottom, left:right]

        gray = cv2.cvtColor(
            roi,
            cv2.COLOR_BGR2GRAY
        )

        _, mask = cv2.threshold(
            gray,
            100,
            255,
            cv2.THRESH_BINARY
        )

        # Connect nearby bright parts of the emblem.
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (45, 45)
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel
        )

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        debug = frame.copy()

        if not contours:
            print(f"Image {index}: No symbol detected.")
            continue

        # Select the largest connected bright region.
        largest_contour = max(
            contours,
            key=cv2.contourArea
        )

        area = cv2.contourArea(largest_contour)

        if area < 300:
            print(f"Image {index}: No valid symbol found.")
            continue

        x, y, w, h = cv2.boundingRect(largest_contour)

        # Convert ROI coordinates back to full-image coordinates.
        x += left
        y += top

        cv2.rectangle(
            debug,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        # Save the detected emblem crop.
        symbol_crop = frame[y:y + h, x:x + w]

        crop_path = (
            CROP_DIR
            / f"symbol_{index:02d}.png"
        )

        debug_path = (
            OUTPUT_DIR
            / f"symbol_debug_{index:02d}.png"
        )

        cv2.imwrite(str(crop_path), symbol_crop)
        cv2.imwrite(str(debug_path), debug)

        print(
            f"Image {index}: "
            f"Symbol candidate detected | "
            f"Area: {area:.0f} | "
            f"Size: {w}x{h}"
        )

    print("\n================================")
    print(" DETECTION COMPLETED")
    print("================================")
    print(f"Debug images: {OUTPUT_DIR}")
    print(f"Symbol crops: {CROP_DIR}")


if __name__ == "__main__":
    inspect_symbols()
