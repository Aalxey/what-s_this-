
from flask import Flask, render_template, request, jsonify
from pathlib import Path
from datetime import datetime, timezone
import sqlite3
import uuid

import cv2
import numpy as np

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
DATABASE = BASE_DIR / "cozy_together.db"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

MARKER_SIZE_CM = 5.0
ARUCO_DICTIONARY = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)


def get_db():
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    with get_db() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS gifts (
                gift_id TEXT PRIMARY KEY,
                receiver_name TEXT NOT NULL,
                clothing_type TEXT NOT NULL,
                image_filename TEXT NOT NULL,
                processed_filename TEXT NOT NULL,
                measurements TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        connection.commit()


def detect_calibration_marker(image):
    detector_parameters = cv2.aruco.DetectorParameters()

    detector = cv2.aruco.ArucoDetector(
        ARUCO_DICTIONARY,
        detector_parameters
    )

    corners, ids, _ = detector.detectMarkers(image)

    if ids is None or len(ids) == 0:
        raise ValueError(
            "Calibration marker not detected. "
            "Place the printed 5 cm marker beside your garment."
        )

    # Use the first detected marker.
    points = corners[0][0]

    side_lengths = [
        np.linalg.norm(points[0] - points[1]),
        np.linalg.norm(points[1] - points[2]),
        np.linalg.norm(points[2] - points[3]),
        np.linalg.norm(points[3] - points[0])
    ]

    marker_pixels = float(np.mean(side_lengths))

    if marker_pixels <= 0:
        raise ValueError("Invalid calibration marker.")

    pixels_per_cm = marker_pixels / MARKER_SIZE_CM

    return pixels_per_cm, points


def segment_garment(image, marker_points):
    height, width = image.shape[:2]

    # GrabCut requires a rectangle containing the garment.
    margin_x = int(width * 0.025)
    margin_y = int(height * 0.025)

    rectangle = (
        margin_x,
        margin_y,
        width - 2 * margin_x,
        height - 2 * margin_y
    )

    mask = np.zeros((height, width), np.uint8)

    background_model = np.zeros((1, 65), np.float64)
    foreground_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(
        image,
        mask,
        rectangle,
        background_model,
        foreground_model,
        6,
        cv2.GC_INIT_WITH_RECT
    )

    foreground = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
        255,
        0
    ).astype(np.uint8)

    # Remove the calibration marker from the garment mask.
    marker_polygon = marker_points.astype(np.int32)
    cv2.fillConvexPoly(foreground, marker_polygon, 0)

    kernel = np.ones((7, 7), np.uint8)

    foreground = cv2.morphologyEx(
        foreground,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    foreground = cv2.morphologyEx(
        foreground,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    contours, _ = cv2.findContours(
        foreground,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        raise ValueError(
            "Could not detect the garment. "
            "Use a plain contrasting background and try again."
        )

    garment_contour = max(contours, key=cv2.contourArea)

    if cv2.contourArea(garment_contour) < width * height * 0.03:
        raise ValueError("Detected garment area is too small.")

    garment_mask = np.zeros_like(foreground)

    cv2.drawContours(
        garment_mask,
        [garment_contour],
        -1,
        255,
        thickness=cv2.FILLED
    )

    return garment_mask, garment_contour


def central_width_at(mask, y):
    height, width = mask.shape
    y = max(0, min(height - 1, int(y)))

    row = mask[y] > 0
    center = width // 2

    if not row[center]:
        nearby = np.where(row)[0]

        if len(nearby) == 0:
            return None

        center = int(nearby[np.argmin(np.abs(nearby - center))])

    left = center
    right = center

    while left > 0 and row[left - 1]:
        left -= 1

    while right < width - 1 and row[right + 1]:
        right += 1

    return right - left + 1


def vertical_width_at(mask, x):
    height, width = mask.shape
    x = max(0, min(width - 1, int(x)))

    column = mask[:, x] > 0
    positions = np.where(column)[0]

    if len(positions) == 0:
        return None

    return int(positions[-1] - positions[0] + 1)


def measure_garment(mask, contour, pixels_per_cm):
    x, y, width, height = cv2.boundingRect(contour)

    cropped = mask[y:y + height, x:x + width]

    # The garment should be laid flat, upright, and approximately centered.
    # These measurements are silhouette-based estimates.
    shoulder_pixels = central_width_at(cropped, height * 0.20)
    chest_pixels = central_width_at(cropped, height * 0.42)

    if shoulder_pixels is None:
        shoulder_pixels = width * 0.55

    if chest_pixels is None:
        chest_pixels = width * 0.45

    # Estimate body length from neckline area to bottom hem.
    body_pixels = height * 0.82

    # Estimate sleeve length from the shoulder region toward the cuff.
    # This is an approximation from the complete garment silhouette.
    sleeve_pixels = width * 0.30

    # Sample a vertical cross-section in the outer sleeve region.
    left_sleeve = vertical_width_at(cropped, width * 0.12)
    right_sleeve = vertical_width_at(cropped, width * 0.88)

    available_sleeves = [
        value for value in (left_sleeve, right_sleeve)
        if value is not None and value > 0
    ]

    if available_sleeves:
        sleeve_width_pixels = float(np.mean(available_sleeves))
    else:
        sleeve_width_pixels = width * 0.10

    def cm(pixels):
        return round(float(pixels) / pixels_per_cm, 1)

    return {
        "shoulder_width_cm": cm(shoulder_pixels),
        "chest_width_cm": cm(chest_pixels),
        "body_length_cm": cm(body_pixels),
        "sleeve_length_cm": cm(sleeve_pixels),
        "sleeve_width_cm": cm(sleeve_width_pixels),
        "overall_width_cm": cm(width),
        "overall_height_cm": cm(height),
        "measurement_note": (
            "Approximate silhouette-based estimates. "
            "Shoulder, chest, body, and sleeve landmarks are not "
            "individually recognized yet."
        )
    }


def process_garment(image):
    pixels_per_cm, marker_points = detect_calibration_marker(image)

    garment_mask, contour = segment_garment(
        image,
        marker_points
    )

    measurements = measure_garment(
        garment_mask,
        contour,
        pixels_per_cm
    )

    x, y, width, height = cv2.boundingRect(contour)

    # Crop the garment and preserve transparency.
    cropped_image = image[y:y + height, x:x + width]
    cropped_mask = garment_mask[y:y + height, x:x + width]

    transparent = cv2.cvtColor(
        cropped_image,
        cv2.COLOR_BGR2BGRA
    )

    transparent[:, :, 3] = cropped_mask

    success, encoded = cv2.imencode(".png", transparent)

    if not success:
        raise ValueError("Could not create the processed garment image.")

    return encoded.tobytes(), measurements


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/gifts", methods=["POST"])
def create_gift():
    receiver_name = request.form.get("receiver_name", "").strip()
    clothing_type = request.form.get("clothing_type", "").strip().lower()
    image_file = request.files.get("image")

    if not receiver_name:
        return jsonify({"error": "Enter the receiver's name."}), 400

    if clothing_type not in ("hoodie", "sweater"):
        return jsonify({"error": "Choose a hoodie or sweater."}), 400

    if not image_file:
        return jsonify({"error": "Capture a garment image first."}), 400

    raw_image = image_file.read()

    if len(raw_image) < 4 or len(raw_image) > 10 * 1024 * 1024:
        return jsonify({"error": "Invalid image size."}), 400

    image_array = np.frombuffer(raw_image, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        return jsonify({"error": "Could not read the uploaded image."}), 400

    try:
        processed_bytes, measurements = process_garment(image)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    except cv2.error:
        app.logger.exception("OpenCV processing failed")
        return jsonify({
            "error": "Image processing failed. Try a clearer photo."
        }), 400

    gift_id = uuid.uuid4().hex[:12]
    original_filename = f"{gift_id}_original.jpg"
    processed_filename = f"{gift_id}_garment.png"

    original_path = UPLOAD_FOLDER / original_filename
    processed_path = UPLOAD_FOLDER / processed_filename

    success, original_encoded = cv2.imencode(".jpg", image)

    if not success:
        return jsonify({"error": "Could not save the original image."}), 500

    try:
        original_path.write_bytes(original_encoded.tobytes())
        processed_path.write_bytes(processed_bytes)

        with get_db() as connection:
            connection.execute("""
                INSERT INTO gifts (
                    gift_id,
                    receiver_name,
                    clothing_type,
                    image_filename,
                    processed_filename,
                    measurements,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                gift_id,
                receiver_name,
                clothing_type,
                original_filename,
                processed_filename,
                __import__("json").dumps(measurements),
                datetime.now(timezone.utc).isoformat()
            ))
            connection.commit()

    except Exception:
        original_path.unlink(missing_ok=True)
        processed_path.unlink(missing_ok=True)
        app.logger.exception("Could not save gift")
        return jsonify({"error": "Could not save the gift."}), 500

    return jsonify({
        "success": True,
        "gift_id": gift_id,
        "receiver_name": receiver_name,
        "clothing_type": clothing_type,
        "measurements": measurements,
        "original_image": f"/static/uploads/{original_filename}",
        "processed_image": f"/static/uploads/{processed_filename}"
    }), 201


@app.route("/api/gifts/<gift_id>")
def get_gift(gift_id):
    with get_db() as connection:
        gift = connection.execute(
            "SELECT * FROM gifts WHERE gift_id = ?",
            (gift_id,)
        ).fetchone()

    if gift is None:
        return jsonify({"error": "Gift not found."}), 404

    import json

    return jsonify({
        "gift_id": gift["gift_id"],
        "receiver_name": gift["receiver_name"],
        "clothing_type": gift["clothing_type"],
        "original_image": f"/static/uploads/{gift['image_filename']}",
        "processed_image": f"/static/uploads/{gift['processed_filename']}",
        "measurements": json.loads(gift["measurements"]),
        "created_at": gift["created_at"]
    })


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({"error": "Image is too large."}), 413



def initialize_database():
    with get_db() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS gifts (
                gift_id TEXT PRIMARY KEY,
                receiver_name TEXT NOT NULL,
                clothing_type TEXT NOT NULL,
                image_filename TEXT NOT NULL,
                processed_filename TEXT NOT NULL DEFAULT '',
                measurements TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            )
        """)

        existing_columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(gifts)"
            ).fetchall()
        }

        if "processed_filename" not in existing_columns:
            connection.execute("""
                ALTER TABLE gifts
                ADD COLUMN processed_filename TEXT NOT NULL DEFAULT ''
            """)

        if "measurements" not in existing_columns:
            connection.execute("""
                ALTER TABLE gifts
                ADD COLUMN measurements TEXT NOT NULL DEFAULT '{}'
            """)

        connection.commit()


if __name__ == "__main__":
    app.run(debug=True)
