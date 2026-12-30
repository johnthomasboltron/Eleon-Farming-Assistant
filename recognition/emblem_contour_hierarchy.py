"""
EFA - EMBLEM CONTOUR HIERARCHY ANALYZER

Phase 3: Inspect nested contour relationships.

Uses grayscale edge evidence and RETR_TREE.

Does not:
- Use rarity-specific colors.
- Classify rarity.
- Generate production masks.
- Modify existing classifiers.
"""

from pathlib import Path

import cv2
import numpy as np


SOURCE_DIR = Path(
    "screenshots/samples/reference_templates/source_images"
)

OUTPUT_DIR = Path(
    "screenshots/samples/reference_templates/"
    "contour_hierarchy_previews"
)

REFERENCES = {
    "COMMON": "common_source.jpeg",
    "RARE": "rare_source.jpeg",
    "LEGENDARY": "legendary_source.jpeg",
    "MYTHIC": "mythic_source.jpeg",
}

ROI_X1 = 0.30
ROI_X2 = 0.70
ROI_Y1 = 0.15
ROI_Y2 = 0.85

CANNY_SETTINGS = [
    (30, 90),
    (50, 150),
    (70, 210),
]

MIN_CONTOUR_AREA = 80


def load_roi(path):

    image = cv2.imread(str(path))

    if image is None:
        raise FileNotFoundError(
            f"Could not load image: {path}"
        )

    height, width = image.shape[:2]

    x1 = int(width * ROI_X1)
    x2 = int(width * ROI_X2)

    y1 = int(height * ROI_Y1)
    y2 = int(height * ROI_Y2)

    return image[y1:y2, x1:x2].copy()


def build_edge_map(gray, lower, upper):

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        blurred,
        lower,
        upper
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    closed = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    return edges, closed


def contour_depth(index, hierarchy):

    depth = 0

    parent = int(
        hierarchy[index][3]
    )

    while parent != -1:

        depth += 1

        parent = int(
            hierarchy[parent][3]
        )

    return depth


def inspect_contours(contours, hierarchy):

    records = []

    for index, contour in enumerate(contours):

        area = cv2.contourArea(contour)

        if area < MIN_CONTOUR_AREA:
            continue

        x, y, width, height = (
            cv2.boundingRect(contour)
        )

        next_sibling = int(
            hierarchy[index][0]
        )

        previous_sibling = int(
            hierarchy[index][1]
        )

        first_child = int(
            hierarchy[index][2]
        )

        parent = int(
            hierarchy[index][3]
        )

        records.append({
            "index": index,
            "area": area,
            "bbox": (
                x,
                y,
                width,
                height
            ),
            "depth": contour_depth(
                index,
                hierarchy
            ),
            "parent": parent,
            "child": first_child,
            "next": next_sibling,
            "previous": previous_sibling,
        })

    records.sort(
        key=lambda item: item["area"],
        reverse=True
    )

    return records


def draw_hierarchy_preview(
    roi,
    contours,
    records,
    name,
    settings
):

    preview = roi.copy()

    depth_colors = {
        0: (0, 255, 0),
        1: (0, 255, 255),
        2: (255, 255, 0),
        3: (255, 0, 255),
    }

    # Draw significant contours, largest first.
    for record in records:

        index = record["index"]
        depth = record["depth"]

        color = depth_colors.get(
            min(depth, 3),
            (255, 255, 255)
        )

        cv2.drawContours(
            preview,
            contours,
            index,
            color,
            2
        )

        x, y, width, height = record["bbox"]

        cv2.putText(
            preview,
            str(index),
            (x, max(y - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1
        )

    filename = (
        f"{name.lower()}_"
        f"hierarchy_{settings[0]}_{settings[1]}.png"
    )

    output_path = OUTPUT_DIR / filename

    cv2.imwrite(
        str(output_path),
        preview
    )


def analyze_setting(name, roi, settings):

    lower, upper = settings

    gray = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2GRAY
    )

    edges, closed = build_edge_map(
        gray,
        lower,
        upper
    )

    contours, hierarchy = cv2.findContours(
        closed,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE
    )

    print(
        f"\nCANNY {lower}/{upper}"
    )

    if hierarchy is None or not contours:

        print("No contours detected.")
        return

    hierarchy = hierarchy[0]

    records = inspect_contours(
        contours,
        hierarchy
    )

    print(f"Total contours: {len(contours)}")
    print(
        f"Significant contours: {len(records)}"
    )

    print("\nLargest contour relationships:")

    for record in records[:20]:

        print(
            f"  ID={record['index']:4d} "
            f"Area={record['area']:9.1f} "
            f"Depth={record['depth']:2d} "
            f"Parent={record['parent']:4d} "
            f"Child={record['child']:4d} "
            f"Next={record['next']:4d} "
            f"BBox={record['bbox']}"
        )

    draw_hierarchy_preview(
        roi,
        contours,
        records,
        name,
        settings
    )

    edge_path = OUTPUT_DIR / (
        f"{name.lower()}_"
        f"hierarchy_edges_{lower}_{upper}.png"
    )

    cv2.imwrite(
        str(edge_path),
        edges
    )


def analyze_reference(name, filename):

    roi = load_roi(
        SOURCE_DIR / filename
    )

    print()
    print("=" * 75)
    print(f"REFERENCE: {name}")
    print("=" * 75)

    for settings in CANNY_SETTINGS:

        analyze_setting(
            name,
            roi,
            settings
        )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("EFA - EMBLEM CONTOUR HIERARCHY ANALYZER")
    print("=" * 75)

    print("Retrieval mode: RETR_TREE")
    print("Color segmentation: DISABLED")
    print("Production masks: NOT GENERATED")
    print("Existing classifiers modified: NO")

    for name, filename in REFERENCES.items():

        analyze_reference(
            name,
            filename
        )

    print()
    print("=" * 75)
    print("CONTOUR HIERARCHY ANALYSIS COMPLETE")
    print(f"Previews: {OUTPUT_DIR}")
    print("=" * 75)


if __name__ == "__main__":
    main()
