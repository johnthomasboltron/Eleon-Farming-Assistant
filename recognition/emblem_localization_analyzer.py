import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = (
    ROOT / "screenshots" / "samples"
    / "symbol_crops" / "batch_test"
)

THRESHOLDS = [40, 60, 80, 100, 120]

def analyze_localization():

    image_path = INPUT_DIR / "encounter_region_07_crop.png"

    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not load sample crop.")
        return

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    print("\n================================")
    print(" EFA - EMBLEM LOCALIZATION TEST")
    print("================================")
    print(f"Image: {image_path.name}")
    print(f"Resolution: {image.shape[1]}x{image.shape[0]}")

    for threshold in THRESHOLDS:

        _, mask = cv2.threshold(
            gray,
            threshold,
            255,
            cv2.THRESH_BINARY
        )

        # Connect only nearby bright regions.
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (9, 9)
        )

        closed = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel
        )

        contours, _ = cv2.findContours(
            closed,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        candidates = []

        for contour in contours:

            area = cv2.contourArea(contour)

            if area < 500:
                continue

            x, y, w, h = cv2.boundingRect(contour)

            candidates.append({
                "area": area,
                "x": x,
                "y": y,
                "w": w,
                "h": h
            })

        candidates.sort(
            key=lambda item: item["area"],
            reverse=True
        )

        print(f"\nTHRESHOLD: {threshold}")
        print(f"Detected components: {len(candidates)}")

        for index, item in enumerate(candidates[:5], start=1):

            print(
                f"  Candidate {index}: "
                f"Area={item['area']:.0f} | "
                f"Position=({item['x']}, {item['y']}) | "
                f"Size={item['w']}x{item['h']}"
            )

        if not candidates:
            print("  No significant components found.")

    print("\n================================")
    print(" LOCALIZATION TEST COMPLETED")
    print("================================")


if __name__ == "__main__":
    analyze_localization()
