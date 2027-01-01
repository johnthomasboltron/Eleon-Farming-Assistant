
"""
EFA - EMBLEM CONTOUR GROUPING

Phase 4: Spatial relationship analysis.

Analyzes relationships between grayscale contour
candidates without assuming that one contour is
the complete emblem.

Does not:
- Use rarity-specific color segmentation.
- Classify rarity.
- Modify production masks.
- Treat contour groups as actual emblem points.
- Automatically approve a production boundary.
"""

from pathlib import Path

import cv2
import numpy as np


SOURCE_DIR = Path(
    "screenshots/samples/reference_templates/source_images"
)

OUTPUT_DIR = Path(
    "screenshots/samples/reference_templates/"
    "contour_grouping_previews"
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

CANNY_LOWER = 50
CANNY_UPPER = 150

CLOSING_KERNEL = 5

MIN_CANDIDATE_AREA = 300
MIN_BBOX_DIMENSION = 20

# Maximum permitted gap between candidate bounding boxes.
MAX_BBOX_GAP_RATIO = 0.035

# Broad candidates are reported separately so they
# cannot connect unrelated candidates in a group.
MAX_BBOX_COVERAGE = 0.42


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


def create_edges(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    return cv2.Canny(
        blurred,
        CANNY_LOWER,
        CANNY_UPPER
    )


def create_candidates(edges, image_shape):

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (CLOSING_KERNEL, CLOSING_KERNEL)
    )

    closed = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    contours, _ = cv2.findContours(
        closed,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    height, width = image_shape[:2]

    image_area = width * height

    candidates = []

    for contour in contours:

        area = float(
            cv2.contourArea(contour)
        )

        if area < MIN_CANDIDATE_AREA:
            continue

        x, y, box_width, box_height = (
            cv2.boundingRect(contour)
        )

        if (
            box_width < MIN_BBOX_DIMENSION
            or box_height < MIN_BBOX_DIMENSION
        ):
            continue

        moments = cv2.moments(contour)

        if moments["m00"] != 0:

            cx = (
                moments["m10"] /
                moments["m00"]
            )

            cy = (
                moments["m01"] /
                moments["m00"]
            )

        else:

            cx = x + box_width / 2
            cy = y + box_height / 2

        bbox_area = box_width * box_height

        candidates.append({
            "contour": contour,
            "area": area,
            "bbox": (
                x,
                y,
                box_width,
                box_height
            ),
            "center": (
                float(cx),
                float(cy)
            ),
            "aspect_ratio": (
                box_width / box_height
            ),
            "bbox_coverage": (
                bbox_area / image_area
            )
        })

    candidates.sort(
        key=lambda item: item["area"],
        reverse=True
    )

    for index, candidate in enumerate(
        candidates,
        start=1
    ):
        candidate["id"] = index

    return closed, candidates


def calculate_bbox_gap(first, second):

    ax, ay, aw, ah = first["bbox"]
    bx, by, bw, bh = second["bbox"]

    a_right = ax + aw
    a_bottom = ay + ah

    b_right = bx + bw
    b_bottom = by + bh

    gap_x = max(
        0,
        bx - a_right,
        ax - b_right
    )

    gap_y = max(
        0,
        by - a_bottom,
        ay - b_bottom
    )

    return float(
        np.hypot(gap_x, gap_y)
    )


def calculate_center_distance(first, second):

    ax, ay = first["center"]
    bx, by = second["center"]

    return float(
        np.hypot(
            ax - bx,
            ay - by
        )
    )


def build_spatial_groups(candidates, max_gap):

    usable = [
        candidate
        for candidate in candidates
        if candidate["bbox_coverage"] < MAX_BBOX_COVERAGE
    ]

    broad = [
        candidate
        for candidate in candidates
        if candidate["bbox_coverage"] >= MAX_BBOX_COVERAGE
    ]

    parent = {
        candidate["id"]: candidate["id"]
        for candidate in usable
    }

    def find(item):

        while parent[item] != item:

            parent[item] = parent[parent[item]]
            item = parent[item]

        return item

    def union(first, second):

        root_a = find(first)
        root_b = find(second)

        if root_a != root_b:
            parent[root_b] = root_a

    relationships = []

    for index, first in enumerate(usable):

        for second in usable[index + 1:]:

            gap = calculate_bbox_gap(
                first,
                second
            )

            center_distance = calculate_center_distance(
                first,
                second
            )

            connected = gap <= max_gap

            relationships.append({
                "first": first["id"],
                "second": second["id"],
                "bbox_gap": gap,
                "center_distance": center_distance,
                "connected": connected
            })

            if connected:

                union(
                    first["id"],
                    second["id"]
                )

    grouped = {}

    for candidate in usable:

        root = find(
            candidate["id"]
        )

        grouped.setdefault(
            root,
            []
        ).append(candidate)

    groups = []

    for members in grouped.values():

        members.sort(
            key=lambda item: item["id"]
        )

        groups.append(members)

    groups.sort(
        key=lambda group: (
            -len(group),
            group[0]["id"]
        )
    )

    return groups, broad, relationships


def calculate_group_bbox(group):

    boxes = [
        candidate["bbox"]
        for candidate in group
    ]

    left = min(
        box[0]
        for box in boxes
    )

    top = min(
        box[1]
        for box in boxes
    )

    right = max(
        box[0] + box[2]
        for box in boxes
    )

    bottom = max(
        box[1] + box[3]
        for box in boxes
    )

    return (
        left,
        top,
        right - left,
        bottom - top
    )


def save_overlay(name, image, groups, broad):

    preview = image.copy()

    for group_index, group in enumerate(
        groups,
        start=1
    ):

        bbox = calculate_group_bbox(group)

        x, y, width, height = bbox

        # Candidate outlines.
        for candidate in group:

            cv2.drawContours(
                preview,
                [candidate["contour"]],
                -1,
                (0, 255, 0),
                2
            )

            cx, cy = candidate["center"]

            cv2.putText(
                preview,
                str(candidate["id"]),
                (
                    int(cx),
                    int(cy)
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1
            )

        # Group bounding box.
        cv2.rectangle(
            preview,
            (x, y),
            (x + width, y + height),
            (0, 255, 255),
            2
        )

        cv2.putText(
            preview,
            f"G{group_index}",
            (x, max(y - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

    # Broad candidates are displayed separately.
    for candidate in broad:

        cv2.drawContours(
            preview,
            [candidate["contour"]],
            -1,
            (0, 0, 255),
            2
        )

        x, y, width, height = candidate["bbox"]

        cv2.putText(
            preview,
            f"B{candidate['id']}",
            (x, max(y - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1
        )

    output_path = (
        OUTPUT_DIR /
        f"{name.lower()}_spatial_groups.png"
    )

    cv2.imwrite(
        str(output_path),
        preview
    )


def analyze_reference(name, filename):

    image = load_roi(
        SOURCE_DIR / filename
    )

    edges = create_edges(image)

    closed, candidates = create_candidates(
        edges,
        image.shape
    )

    height, width = image.shape[:2]

    max_gap = (
        np.hypot(width, height) *
        MAX_BBOX_GAP_RATIO
    )

    groups, broad, relationships = (
        build_spatial_groups(
            candidates,
            max_gap
        )
    )

    save_overlay(
        name,
        image,
        groups,
        broad
    )

    print()
    print("=" * 68)
    print(f"REFERENCE: {name}")
    print("=" * 68)

    print(
        f"ROI dimensions: {width} x {height}"
    )

    print(
        f"Total candidates: {len(candidates)}"
    )

    print(
        f"Usable candidates: "
        f"{len(candidates) - len(broad)}"
    )

    print(
        f"Broad candidates: {len(broad)}"
    )

    print(
        f"Maximum bounding-box gap: "
        f"{max_gap:.2f}"
    )

    print("\nCANDIDATES")

    for candidate in candidates:

        x, y, box_width, box_height = (
            candidate["bbox"]
        )

        print(
            f"  #{candidate['id']:02d} "
            f"Area={candidate['area']:.1f} "
            f"BBox=({x},{y},{box_width},{box_height}) "
            f"Coverage={candidate['bbox_coverage']:.3f}"
        )

    print("\nSPATIAL GROUPS")

    for index, group in enumerate(
        groups,
        start=1
    ):

        bbox = calculate_group_bbox(group)

        members = [
            candidate["id"]
            for candidate in group
        ]

        print(
            f"  Group {index}: "
            f"Members={members} "
            f"Count={len(group)} "
            f"BBox={bbox}"
        )

    print("\nBROAD CANDIDATES")

    if not broad:
        print("  None")

    for candidate in broad:

        print(
            f"  #{candidate['id']:02d} "
            f"Area={candidate['area']:.1f} "
            f"Coverage={candidate['bbox_coverage']:.3f} "
            f"BBox={candidate['bbox']}"
        )

    connected_pairs = [
        item
        for item in relationships
        if item["connected"]
    ]

    print("\nSPATIAL RELATIONSHIPS")

    print(
        f"  Connected candidate pairs: "
        f"{len(connected_pairs)}"
    )

    print(
        f"  Total candidate pairs examined: "
        f"{len(relationships)}"
    )

    print(
        f"\nSaved overlay: "
        f"{name.lower()}_spatial_groups.png"
    )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("EFA - SPATIAL EMBLEM GROUPING")
    print("=" * 68)

    print("Evidence: grayscale Canny edges")
    print(f"Canny: {CANNY_LOWER}/{CANNY_UPPER}")
    print(f"Closing kernel: {CLOSING_KERNEL}")
    print(f"Minimum candidate area: {MIN_CANDIDATE_AREA}")
    print(f"Maximum bbox gap ratio: {MAX_BBOX_GAP_RATIO}")
    print(f"Broad candidate threshold: {MAX_BBOX_COVERAGE}")

    print("\nClassification: DISABLED")
    print("Production masks: NOT GENERATED")
    print("Production classifiers: NOT MODIFIED")

    for name, filename in REFERENCES.items():

        analyze_reference(
            name,
            filename
        )

    print()
    print("=" * 68)
    print("SPATIAL GROUPING ANALYSIS COMPLETE")
    print(f"Output: {OUTPUT_DIR}")
    print("=" * 68)


if __name__ == "__main__":
    main()
