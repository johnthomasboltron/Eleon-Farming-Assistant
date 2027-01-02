import cv2
import numpy as np

path = "screenshots/reference_events/encounter_emblem_template.png"
image = cv2.imread(path)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

print("TEMPLATE PIXEL DISTRIBUTION")

for threshold in [60, 80, 100, 120, 140, 160, 180, 200]:
    count = np.count_nonzero(gray <= threshold)
    percentage = count / gray.size * 100

    print(
        f"Below {threshold}: "
        f"{count} pixels ({percentage:.2f}%)"
    )
