"""
camera.py - Multi-Camera Recognition Engine
Each camera runs in its own background thread.
CameraManager handles all cameras across companies.
"""

import cv2
import threading
import time
from datetime import datetime

from config import FRAME_SKIP, DUPLICATE_LOG_INTERVAL_SECONDS, COSINE_THRESHOLD
from database import (
    load_company_face_encodings,
    add_recognition_log,
    get_recent_log_time,
    add_pending_approval,
)
from face_utils import save_snapshot, recognize_faces_in_frame, _cosine_similarity


class FaceRecognitionCamera:
    def __init__(self, source, camera_id, camera_name, camera_location, company_id):
        self.source          = source
        self.camera_id       = camera_id
        self.camera_name     = camera_name
        self.camera_location = camera_location
        self.company_id      = company_id

        self._lock           = threading.Lock()
        self._running        = False
        self._current_frame  = None
        self._current_results = []
        self._thread         = None
        self._last_logged    = {}
        self._recent_unknowns = []  # list of (embedding, datetime)

        self.fps         = 0
        self.frame_count = 0
        self.last_error  = None

        self.known_encodings = []
        self.known_metadata  = []

    def start(self):
        if self._running:
            return
        self._reload_faces()
        self._running = True
        self._thread  = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print(f"[Camera:{self.camera_name}] Started")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        print(f"[Camera:{self.camera_name}] Stopped")

    def is_running(self):
        return self._running

    def get_current_frame(self):
        with self._lock:
            return self._current_frame.copy() if self._current_frame is not None else None

    def get_current_results(self):
        with self._lock:
            return list(self._current_results)

    def reload_faces(self):
        self._reload_faces()

    def _reload_faces(self):
        self.known_encodings, self.known_metadata = load_company_face_encodings(self.company_id)

    def _loop(self):
        if isinstance(self.source, int):
            cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(self.source)

        if not cap.isOpened():
            self.last_error = f"Cannot open camera source '{self.source}'"
            self._running = False
            return

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        frame_idx = 0
        fps_start = time.time()

        while self._running:
            ret, frame = cap.read()
            if not ret:
                self.last_error = "Feed lost. Retrying..."
                time.sleep(2)
                cap.release()
                if isinstance(self.source, int):
                    cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
                else:
                    cap = cv2.VideoCapture(self.source)
                continue

            self.last_error = None
            frame_idx += 1

            if frame_idx % FRAME_SKIP == 0:
                results, annotated = recognize_faces_in_frame(
                    frame, self.known_encodings, self.known_metadata
                )
                for result in results:
                    self._handle(result, frame)
                with self._lock:
                    self._current_frame   = annotated
                    self._current_results = results
            else:
                with self._lock:
                    if self._current_frame is None:
                        self._current_frame = frame

            self.frame_count += 1
            elapsed = time.time() - fps_start
            if elapsed >= 1.0:
                self.fps         = round(self.frame_count / elapsed, 1)
                self.frame_count = 0
                fps_start        = time.time()

        cap.release()

    def _is_recent_unknown(self, embedding, now):
        """True if this unknown face was already logged within the interval."""
        self._recent_unknowns = [
            (emb, t) for emb, t in self._recent_unknowns
            if (now - t).total_seconds() < DUPLICATE_LOG_INTERVAL_SECONDS
        ]
        if embedding is None:
            return bool(self._recent_unknowns)
        for emb, _ in self._recent_unknowns:
            if _cosine_similarity(embedding, emb) >= COSINE_THRESHOLD:
                return True
        return False

    def _handle(self, result, frame):
        person_id = result["person_id"]
        now       = datetime.now()

        if result["status"] == "Unknown":
            # All unknowns share person_id "UNKNOWN", so de-duplicate by face
            # similarity instead — a different stranger still gets logged.
            if self._is_recent_unknown(result.get("embedding"), now):
                return
        else:
            last_time = self._last_logged.get(person_id)
            if last_time:
                if (now - last_time).total_seconds() < DUPLICATE_LOG_INTERVAL_SECONDS:
                    return

        snapshot_path = ""
        if result["status"] == "Unknown":
            try:
                top, right, bottom, left = result["location"]
                crop = frame[top:bottom, left:right]
                if crop.size > 0:
                    snapshot_path = save_snapshot(crop, label="unknown")
                    if result.get("embedding") is not None:
                        add_pending_approval(
                            company_id=self.company_id,
                            snapshot_path=snapshot_path,
                            face_encoding=result["embedding"],
                            camera_name=self.camera_name,
                            camera_location=self.camera_location
                        )
            except Exception as e:
                print(f"[Camera] Snapshot error: {e}")

        add_recognition_log(
            company_id=self.company_id,
            person_id=result["person_id"],
            person_name=result["name"],
            department=result.get("department", ""),
            camera_id=self.camera_id,
            camera_name=self.camera_name,
            camera_location=self.camera_location,
            status=result["status"],
            confidence=result.get("confidence", 0.0),
            snapshot_path=snapshot_path,
        )

        if result["status"] == "Unknown":
            if result.get("embedding") is not None:
                self._recent_unknowns.append((result["embedding"], now))
        else:
            self._last_logged[person_id] = now
        print(f"[{self.camera_name}] {result['name']} at {self.camera_location} — {result['status']}")


class CameraManager:
    """Manages all cameras across all companies."""

    def __init__(self):
        self._cameras = {}  # key: f"{company_id}_{camera_id}"

    def _key(self, company_id, camera_id):
        return f"{company_id}_{camera_id}"

    def start_camera(self, company_id, camera_id, source, name, location):
        key = self._key(company_id, camera_id)
        if key in self._cameras and self._cameras[key].is_running():
            return
        cam = FaceRecognitionCamera(
            source=source, camera_id=camera_id,
            camera_name=name, camera_location=location,
            company_id=company_id
        )
        cam.start()
        self._cameras[key] = cam

    def stop_camera(self, company_id, camera_id):
        key = self._key(company_id, camera_id)
        if key in self._cameras:
            self._cameras[key].stop()
            del self._cameras[key]

    def stop_all_company(self, company_id):
        keys = [k for k in self._cameras if k.startswith(f"{company_id}_")]
        for key in keys:
            self._cameras[key].stop()
            del self._cameras[key]

    def stop_all(self):
        for cam in self._cameras.values():
            cam.stop()
        self._cameras.clear()

    def get_camera(self, company_id, camera_id):
        return self._cameras.get(self._key(company_id, camera_id))

    def get_company_cameras(self, company_id):
        return {
            k: v for k, v in self._cameras.items()
            if k.startswith(f"{company_id}_")
        }

    def reload_faces_company(self, company_id):
        for key, cam in self._cameras.items():
            if key.startswith(f"{company_id}_"):
                cam.reload_faces()

    def running_count(self, company_id=None):
        if company_id:
            return sum(1 for k, c in self._cameras.items()
                       if k.startswith(f"{company_id}_") and c.is_running())
        return sum(1 for c in self._cameras.values() if c.is_running())
