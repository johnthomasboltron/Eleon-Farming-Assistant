import cv2
import numpy as np

path = "screenshots/live_candidates/event_20270102_201515_461796/detected_emblem_crop.png"

image = cv2.imread(path)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

height, width = gray.shape
cx, cy = width // 2, height // 2

print("CENTER GRAY:", int(gray[cy, cx]))
print("THRESHOLD | AREA | BBOX")

for threshold in [55, 65, 75, 85, 95, 105]:
    mask = (gray <= threshold).astype(np.uint8)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)

    component = labels[cy, cx]

    if component:
        area = stats[component, cv2.CC_STAT_AREA]
        bbox = tuple(stats[component, :4])
    else:
        area = 0
        bbox = None

    print(threshold, "|", area, "|", bbox)
