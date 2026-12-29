import cv2
import numpy as np
import math
from pathlib import Path

INPUT_DIR = Path("screenshots/samples/symbol_crops/batch_test")

THRESHOLD = 120
MIN_AREA = 1000
MAX_AREA = 20000
EXPECTED_COMPONENTS = 5

print("\nEFA - EMBLEM SPATIAL ANALYZER")
print("=" * 40)

image_paths = sorted(INPUT_DIR.glob("*_crop.png"))

if not image_paths:
    print("No crop images found.")
    raise SystemExit

for image_path in image_paths:
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"\nCould not read: {image_path.name}")
        continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    _, binary = cv2.threshold(
        blurred, THRESHOLD, 255, cv2.THRESH_BINARY
    )

    count, labels, stats, centers = (
        cv2.connectedComponentsWithStats(binary, 8)
    )

    components = []

    for i in range(1, count):
        area = stats[i, cv2.CC_STAT_AREA]

        if MIN_AREA <= area <= MAX_AREA:
            components.append({
                "area": int(area),
                "center_x": float(centers[i][0]),
                "center_y": float(centers[i][1]),
                "width": int(stats[i, cv2.CC_STAT_WIDTH]),
                "height": int(stats[i, cv2.CC_STAT_HEIGHT])
            })

    components.sort(key=lambda item: item["area"], reverse=True)

    print(f"\nIMAGE: {image_path.name}")
    print("-" * 40)

    print(f"Filtered components: {len(components)}")

    if len(components) != EXPECTED_COMPONENTS:
        print("WARNING: Expected five components.")
        continue

    center_x = np.mean([c["center_x"] for c in components])
    center_y = np.mean([c["center_y"] for c in components])

    print(f"Average center: ({center_x:.1f}, {center_y:.1f})")

    positioned = []

    for component in components:
        dx = component["center_x"] - center_x
        dy = component["center_y"] - center_y

        distance = math.sqrt(dx ** 2 + dy ** 2)
        angle = math.degrees(math.atan2(dy, dx))

        positioned.append({
            **component,
            "dx": dx,
            "dy": dy,
            "distance": distance,
            "angle": angle
        })

    positioned.sort(key=lambda item: item["angle"])

    for index, component in enumerate(positioned, start=1):
        print(
            f"Component {index}: "
            f"Area={component['area']}, "
            f"Offset=({component['dx']:.1f}, "
            f"{component['dy']:.1f}), "
            f"Distance={component['distance']:.1f}, "
            f"Angle={component['angle']:.1f}"
        )

print("\n" + "=" * 40)
print("SPATIAL ANALYSIS COMPLETED")
