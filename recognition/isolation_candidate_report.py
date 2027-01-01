import cv2
from pathlib import Path

SOURCE_DIR = Path(
    "screenshots/samples/reference_templates/source_images"
)

REFERENCES = {
    "COMMON": "common_source.jpeg",
    "RARE": "rare_source.jpeg",
    "LEGENDARY": "legendary_source.jpeg",
    "MYTHIC": "mythic_source.jpeg",
}


def create_mask(name, image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    if name == "COMMON":
        selected = (s < 45) & (v >= 55)

    elif name == "RARE":
        selected = (
            (h >= 90) & (h <= 135) &
            (s >= 60) & (v >= 40)
        )

    elif name == "LEGENDARY":
        selected = (
            (h >= 15) & (h <= 38) &
            (s >= 60) & (v >= 40)
        )

    else:
        selected = (
            (
                ((h >= 75) & (h <= 89)) |
                ((h >= 136) & (h <= 169))
            ) &
            (s >= 60) & (v >= 40)
        )

    return selected.astype("uint8") * 255


def main():
    print("\nEFA - ISOLATION CANDIDATE REPORT")
    print("=" * 55)

    for name, filename in REFERENCES.items():
        image = cv2.imread(str(SOURCE_DIR / filename))

        if image is None:
            print(f"{name}: IMAGE NOT FOUND")
            continue

        mask = create_mask(name, image)

        count, labels, stats, centroids = (
            cv2.connectedComponentsWithStats(
                mask,
                connectivity=8
            )
        )

        candidates = []

        for i in range(1, count):
            area = int(stats[i, cv2.CC_STAT_AREA])

            if area < 100:
                continue

            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])

            candidates.append({
                "area": area,
                "center": (
                    round(float(centroids[i][0]), 1),
                    round(float(centroids[i][1]), 1)
                ),
                "bbox": (x, y, w, h)
            })

        candidates.sort(
            key=lambda item: item["area"],
            reverse=True
        )

        print(f"\n{name}")
        print(f"Source dimensions: {image.shape[1]}x{image.shape[0]}")
        print(f"Candidates: {len(candidates)}")

        for item in candidates[:8]:
            print(
                f"Area: {item['area']:>7} | "
                f"Center: {item['center']} | "
                f"BBox: {item['bbox']}"
            )

    print("\nREPORT COMPLETE")


if __name__ == "__main__":
    main()