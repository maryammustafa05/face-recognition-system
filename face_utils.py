"""
face_utils.py - Face processing using DeepFace + ArcFace

Flow:
  1. DETECT   - Find faces in frame
  2. EMBED    - Convert face to 512 numbers (embedding)
  3. COMPARE  - Cosine similarity against stored embeddings
"""

import cv2
import numpy as np
import os
from datetime import datetime
from deepface import DeepFace

from config import (
    FACE_IMAGES_DIR, COLOR_KNOWN, COLOR_UNKNOWN, COLOR_TEXT,
    EMBEDDING_MODEL, DETECTOR_BACKEND, COSINE_THRESHOLD, MIN_FACE_SIZE
)


# ═══════════════════════════════════════════════════════════════════════════════
# ENCODING
# ═══════════════════════════════════════════════════════════════════════════════

def get_face_encoding_from_image(image_path):
    """Extract face embedding from an image file."""
    try:
        results = DeepFace.represent(
            img_path=image_path,
            model_name=EMBEDDING_MODEL,
            detector_backend="opencv",
            enforce_detection=True,
            align=True,
        )
        if not results:
            return None, "No face detected. Use a clear front-facing photo."
        if len(results) > 1:
            return None, "Multiple faces detected. Only one person per photo."
        return np.array(results[0]["embedding"]), "Success"
    except ValueError:
        return None, "No face detected. Use a clear, well-lit front-facing photo."
    except Exception as e:
        return None, f"Error: {str(e)}"


def get_face_encoding_from_frame(frame):
    """Extract face embedding from a live camera frame."""
    try:
        results = DeepFace.represent(
            img_path=frame,
            model_name=EMBEDDING_MODEL,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=True,
            align=True,
        )
        if not results:
            return None, "No face detected. Look directly at camera."
        if len(results) > 1:
            return None, "Multiple faces detected. One person only."
        return np.array(results[0]["embedding"]), "Success"
    except ValueError:
        return None, "No face detected. Look directly at camera with good lighting."
    except Exception as e:
        return None, f"Error: {str(e)}"


# ═══════════════════════════════════════════════════════════════════════════════
# RECOGNITION
# ═══════════════════════════════════════════════════════════════════════════════

def recognize_faces_in_frame(frame, known_encodings, known_metadata, scale=0.5):
    """
    Process one video frame — detect and recognize all faces.
    Returns results list and annotated frame.
    """
    results = []
    small_frame = cv2.resize(frame, (0, 0), fx=scale, fy=scale)

    try:
        df_results = DeepFace.represent(
            img_path=small_frame,
            model_name=EMBEDDING_MODEL,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=False,
            align=True,
        )
    except Exception:
        df_results = []

    for face_data in df_results:
        embedding = np.array(face_data["embedding"])
        area      = face_data.get("facial_area", {})

        x = area.get("x", 0)
        y = area.get("y", 0)
        w = area.get("w", 0)
        h = area.get("h", 0)

        # With enforce_detection=False, DeepFace returns the WHOLE frame as a
        # "face" (confidence 0) when nothing is detected — skip those so an
        # empty scene doesn't produce phantom "Unknown" detections.
        if face_data.get("face_confidence", 1) == 0:
            continue
        if w >= small_frame.shape[1] and h >= small_frame.shape[0]:
            continue

        if h < MIN_FACE_SIZE * scale:
            continue

        left   = int(x / scale)
        top    = int(y / scale)
        right  = int((x + w) / scale)
        bottom = int((y + h) / scale)

        identity          = _match_embedding(embedding, known_encodings, known_metadata)
        identity["location"] = (top, right, bottom, left)
        results.append(identity)

    annotated_frame = _draw_annotations(frame.copy(), results)
    return results, annotated_frame


def _match_embedding(embedding, known_encodings, known_metadata):
    """Compare embedding against all known faces using cosine similarity."""
    unknown_result = {
        "person_id":  "UNKNOWN",
        "name":       "Unknown Person",
        "department": "",
        "status":     "Unknown",
        "confidence": 0.0,
        "embedding":  embedding,
    }

    if not known_encodings:
        return unknown_result

    similarities = [_cosine_similarity(embedding, enc) for enc in known_encodings]
    best_idx     = int(np.argmax(similarities))
    best_score   = similarities[best_idx]

    if best_score >= COSINE_THRESHOLD:
        person = known_metadata[best_idx]
        return {
            "person_id":  person["person_id"],
            "name":       person["name"],
            "department": person["department"],
            "status":     "Known",
            "confidence": round(best_score * 100, 1),
            "embedding":  None,
        }

    unknown_result["embedding"] = embedding
    return unknown_result


def _cosine_similarity(a, b):
    """Cosine similarity between two vectors. Returns 0.0 to 1.0."""
    a = np.array(a, dtype=np.float64)
    b = np.array(b, dtype=np.float64)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm == 0:
        return 0.0
    return float(np.dot(a, b) / norm)


# ═══════════════════════════════════════════════════════════════════════════════
# DRAWING
# ═══════════════════════════════════════════════════════════════════════════════

def _draw_annotations(frame, results):
    """Draw bounding boxes and name labels on frame."""
    for result in results:
        top, right, bottom, left = result["location"]
        is_known = result["status"] == "Known"
        color    = COLOR_KNOWN if is_known else COLOR_UNKNOWN

        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

        label      = result["name"]
        if is_known:
            label += f"  {result['confidence']}%"

        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(frame,
                      (left, bottom - 30),
                      (left + label_size[0] + 10, bottom),
                      color, cv2.FILLED)
        cv2.putText(frame, label,
                    (left + 5, bottom - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    COLOR_TEXT, 1, cv2.LINE_AA)

    # Timestamp
    ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    cv2.putText(frame, ts, (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    return frame


# ═══════════════════════════════════════════════════════════════════════════════
# IMAGE UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def save_face_image(image_source, person_id, is_file=True):
    """Save face image to face_images directory."""
    filename  = f"{person_id}_{datetime.now().strftime('%Y%m%d%H%M%S')}.jpg"
    save_path = os.path.join(FACE_IMAGES_DIR, filename)
    try:
        if is_file:
            import shutil
            shutil.copy(image_source, save_path)
        else:
            cv2.imwrite(save_path, image_source)
        return save_path
    except Exception as e:
        print(f"[face_utils] Image save error: {e}")
        return ""


def save_snapshot(frame, label="unknown"):
    """Save snapshot of unknown person."""
    snapshots_dir = os.path.join(FACE_IMAGES_DIR, "snapshots")
    os.makedirs(snapshots_dir, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(snapshots_dir, f"{label}_{ts}.jpg")
    cv2.imwrite(path, frame)
    return path


def validate_image_has_face(image_path):
    """Check if image contains exactly one face."""
    encoding, message = get_face_encoding_from_image(image_path)
    return encoding is not None, message
