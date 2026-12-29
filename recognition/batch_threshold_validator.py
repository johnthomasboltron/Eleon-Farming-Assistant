import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = (
    ROOT / "screenshots" / "samples"
    / "symbol_crops" / "batch_test"
)

THRESHOLD = 120
MIN_AREA = 100


def analyze_frame(path):

    image = cv2.imread(str(path))

    if image is None:
        print(f"ERROR: {path.name}")
        return

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    _, binary = cv2.threshold(
        blurred,
        THRESHOLD,
        255,
        cv2.THRESH_BINARY
    )

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    components = []

    for index in range(1, count):

        x, y, w, h, area = stats[index]

        if area < MIN_AREA:
            continue

        center_x, center_y = centroids[index]

        components.append({
            "area": area,
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "center_x": center_x,
            "center_y": center_y
        })

    components.sort(
        key=lambda item: item["area"],
        reverse=True
    )

    large_regions = [
        item for item in components
        if item["width"] >= image.shape[1] * 0.9
        or item["height"] >= image.shape[0] * 0.9
    ]

    print(f"\nIMAGE: {path.name}")
    print("--------------------------------")

    print(f"Components: {len(components)}")
    print(f"Large regions: {len(large_regions)}")

    for index, item in enumerate(components[:6], 1):

        print(
            f"#{index}: "
            f"Area={item['area']}, "
            f"Box={item['width']}x{item['height']}, "
            f"Center=({item['center_x']:.1f},"
            f"{item['center_y']:.1f})"
        )

    if large_regions:
        print("WARNING: Possible background/glow merge.")

    return len(components), len(large_regions)


def main():

    paths = sorted(INPUT_DIR.glob("*_crop.png"))

    print("\nEFA - BATCH THRESHOLD VALIDATOR")
    print("================================")
    print(f"Threshold: {THRESHOLD}")
    print(f"Frames: {len(paths)}")

    results = []

    for path in paths:

        result = analyze_frame(path)

        if result is not None:
            results.append(result)

    print("\n================================")
    print("BATCH SUMMARY")
    print("--------------------------------")

    print(f"Frames analyzed: {len(results)}")
    print(
        "Frames with large regions:",
        sum(result[1] > 0 for result in results)
    )

    print(
        "Average component count:",
        round(
            sum(result[0] for result in results) / len(results),
            2
        ) if results else 0
    )

    print("\nVALIDATION COMPLETED")


if __name__ == "__main__":
    main()
