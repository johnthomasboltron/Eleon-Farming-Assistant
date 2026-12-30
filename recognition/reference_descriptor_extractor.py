from pathlib import Path
import json
import cv2
import numpy as np

BASE_DIR = Path("screenshots/samples/reference_templates")

ROI_DIR = BASE_DIR / "roi_previews"
SOURCE_DIR = BASE_DIR / "source_images"
OUTPUT_DIR = BASE_DIR / "descriptor_results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REFERENCES = {
    "COMMON": "common_source.jpeg",
    "RARE": "rare_source.jpeg",
    "LEGENDARY": "legendary_source.jpeg",
    "MYTHIC": "mythic_source.jpeg",
}


def extract_color_features(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    visible = v >= 40
    colored = visible & (s >= 45)

    total = max(int(np.count_nonzero(visible)), 1)

    return {
        "visible_pixels": int(np.count_nonzero(visible)),
        "colored_percentage": round(
            np.count_nonzero(colored) / total * 100, 2
        ),
        "median_hue": round(float(np.median(h[colored])), 2)
            if np.any(colored) else None,
        "median_saturation": round(float(np.median(s[visible])), 2),
        "median_brightness": round(float(np.median(v[visible])), 2),
    }


def extract_shape_features(mask):
    height, width = mask.shape

    binary = (mask > 0).astype(np.uint8)

    area = int(np.count_nonzero(binary))
    total_pixels = width * height

    if area == 0:
        return {"status": "EMPTY_MASK"}

    ys, xs = np.where(binary > 0)

    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1

    bbox_width = x2 - x1
    bbox_height = y2 - y1

    moments = cv2.moments(binary)
    hu = cv2.HuMoments(moments).flatten()

    hu_features = [
        round(
            float(-np.sign(value) * np.log10(abs(value)))
            if value != 0 else 0.0,
            6
        )
        for value in hu
    ]

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(binary, 8)
    )

    component_areas = sorted(
        [
            int(stats[i, cv2.CC_STAT_AREA])
            for i in range(1, count)
        ],
        reverse=True
    )

    contours, hierarchy = cv2.findContours(
        binary * 255,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contour_areas = sorted(
        [round(float(cv2.contourArea(c)), 2) for c in contours],
        reverse=True
    )

    return {
        "status": "COMPLETE",
        "mask_dimensions": [width, height],
        "foreground_pixels": area,
        "area_percentage": round(area / total_pixels * 100, 3),
        "bounding_box": [x1, y1, bbox_width, bbox_height],
        "aspect_ratio": round(bbox_width / bbox_height, 4),
        "normalized_center": [
            round(float(np.mean(xs)) / width, 4),
            round(float(np.mean(ys)) / height, 4),
        ],
        "component_count": len(component_areas),
        "component_areas": component_areas,
        "contour_count": len(contours),
        "contour_areas": contour_areas,
        "hu_moments": hu_features,
    }


def main():
    results = {}

    print("=" * 55)
    print("EFA - MULTI-FEATURE REFERENCE DESCRIPTOR")
    print("=" * 55)

    for rarity, filename in REFERENCES.items():
        mask_path = ROI_DIR / f"{rarity.lower()}_roi_mask.png"
        source_path = SOURCE_DIR / filename

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        source = cv2.imread(str(source_path))

        if mask is None or source is None:
            print(f"\n{rarity}: MISSING INPUT")
            print("Mask:", mask_path)
            print("Source:", source_path)
            continue

        # Match the source image to the ROI used for its mask.
        height, width = source.shape[:2]

        x1 = int(width * 0.30)
        x2 = int(width * 0.70)
        y1 = int(height * 0.15)
        y2 = int(height * 0.85)

        roi = source[y1:y2, x1:x2]

        if roi.shape[:2] != mask.shape:
            print(f"\n{rarity}: DIMENSION MISMATCH")
            continue

        result = {
            "rarity_reference": rarity,
            "shape": extract_shape_features(mask),
            "color": extract_color_features(roi),
        }

        results[rarity] = result

        print(f"\n--- {rarity} ---")
        print("Shape status:", result["shape"]["status"])

        if result["shape"]["status"] == "COMPLETE":
            shape = result["shape"]

            print("Aspect ratio:", shape["aspect_ratio"])
            print("Area percentage:", shape["area_percentage"])
            print("Components:", shape["component_count"])
            print("Contours:", shape["contour_count"])
            print("Hu moments:", shape["hu_moments"])

        print("Color evidence:", result["color"])

    output_path = OUTPUT_DIR / "reference_descriptors.json"

    output_path.write_text(
        json.dumps(results, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 55)
    print("Descriptor extraction complete.")
    print("Saved:", output_path)
    print("=" * 55)


if __name__ == "__main__":
    main()
