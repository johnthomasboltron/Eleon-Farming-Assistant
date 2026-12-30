from pathlib import Path
import cv2
import numpy as np

SOURCE_DIR = Path(
    "screenshots/samples/reference_templates/source_images"
)

OUTPUT_DIR = Path(
    "screenshots/samples/reference_templates/isolated"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REFERENCES = {
    "COMMON": "common_source.jpeg",
    "RARE": "rare_source.jpeg",
    "LEGENDARY": "legendary_source.jpeg",
    "MYTHIC": "mythic_source.jpeg",
}


def create_color_mask(name, image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    if name == "COMMON":
        return ((s < 45) & (v >= 55)).astype(np.uint8) * 255

    if name == "RARE":
        return (
            (h >= 90) & (h <= 135) &
            (s >= 60) & (v >= 40)
        ).astype(np.uint8) * 255

    if name == "LEGENDARY":
        return (
            (h >= 15) & (h <= 38) &
            (s >= 60) & (v >= 40)
        ).astype(np.uint8) * 255

    if name == "MYTHIC":
        return (
            (((h >= 75) & (h <= 89)) |
             ((h >= 136) & (h <= 169))) &
            (s >= 60) & (v >= 40)
        ).astype(np.uint8) * 255


def isolate_central_component(mask):
    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(mask, 8)
    )

    if count <= 1:
        return None

    height, width = mask.shape
    center_x = width / 2
    center_y = height / 2

    candidates = []

    for index in range(1, count):
        area = stats[index, cv2.CC_STAT_AREA]

        if area < 100:
            continue

        cx, cy = centroids[index]

        distance = np.sqrt(
            ((cx - center_x) / width) ** 2 +
            ((cy - center_y) / height) ** 2
        )

        candidates.append((distance, -area, index))

    if not candidates:
        return None

    # Prefer a large component close to the image center.
    _, _, selected = min(candidates)

    return (labels == selected).astype(np.uint8) * 255


def main():
    for name, filename in REFERENCES.items():
        image = cv2.imread(str(SOURCE_DIR / filename))

        if image is None:
            print("Could not load:", filename)
            continue

        mask = create_color_mask(name, image)
        isolated = isolate_central_component(mask)

        if isolated is None:
            print(name, "- No suitable component found")
            continue

        ys, xs = np.where(isolated > 0)

        if len(xs) == 0:
            print(name, "- Empty component")
            continue

        x1, x2 = xs.min(), xs.max() + 1
        y1, y2 = ys.min(), ys.max() + 1

        crop = isolated[y1:y2, x1:x2]

        output_path = OUTPUT_DIR / f"{name.lower()}_isolated.png"
        cv2.imwrite(str(output_path), crop)

        print(
            f"{name}: saved {output_path.name} | "
            f"Bounds: ({x1}, {y1}) to ({x2}, {y2})"
        )

    print("\nIsolation preview generation complete.")


if __name__ == "__main__":
    main()
