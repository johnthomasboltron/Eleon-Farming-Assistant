import cv2
import numpy as np
from PIL import ImageGrab

print("================================")
print(" ELEON FARMING ASSISTANT")
print("================================")

print(f"OpenCV version: {cv2.__version__}")
print(f"NumPy version: {np.__version__}")

# Capture a screenshot of the desktop
screenshot = ImageGrab.grab()

width, height = screenshot.size

print(f"Screen resolution: {width} x {height}")

# Convert screenshot into OpenCV format
frame = cv2.cvtColor(
    np.array(screenshot),
    cv2.COLOR_RGB2BGR
)

print("Screenshot captured successfully!")
print("System initialization complete.")
