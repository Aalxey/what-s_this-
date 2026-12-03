import cv2
from pathlib import Path

output_path = Path(__file__).resolve().parent / "calibration_marker.png"

dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

marker = cv2.aruco.generateImageMarker(
    dictionary,
    0,
    600
)

cv2.imwrite(str(output_path), marker)

print(f"Marker created: {output_path}")
print("Print this marker at exactly 5 cm x 5 cm.")
