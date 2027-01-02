import cv2

path = "screenshots/reference_events/encounter_emblem_template.png"
image = cv2.imread(path)

if image is None:
    print("TEMPLATE NOT FOUND")
else:
    print("Template dimensions:", image.shape)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    print("Grayscale min:", gray.min())
    print("Grayscale max:", gray.max())
    print("Grayscale mean:", round(float(gray.mean()), 2))
