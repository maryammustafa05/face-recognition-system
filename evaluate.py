"""
evaluate.py - Evaluation of the face recognition system (proposal Week 13)

Compares:
  1. BASELINE : OpenCV Haar Cascade detector, no recognition -> every face "Unknown"
  2. ARCFACE  : DeepFace ArcFace embeddings + cosine similarity vs registered persons

Metrics (as in the proposal):
  Accuracy, Precision, Recall, F1, Confusion Matrix, per-detection confidence
  (cosine similarity), plus a threshold sweep to choose the best threshold.

Test dataset layout (stays LOCAL — never uploaded anywhere):

    dataset/test/
        <person_id>/      images of a REGISTERED person (folder name = person_id in DB)
            img1.jpg ...
        unknown/          images of people who are NOT registered
            img1.jpg ...

  Use test images that are DIFFERENT from the ones used for registration,
  otherwise the results are inflated.

Usage:
    python evaluate.py --company <company_id> --setup     # create the test folders
    python evaluate.py --company <company_id>
    python evaluate.py --company <company_id> --dataset dataset/test --threshold 0.5

Outputs go to logs/evaluation/<timestamp>/ (logs/ is gitignored):
    metrics.json, predictions.csv, confusion_matrix_arcface.png,
    confusion_matrix_baseline.png, threshold_sweep.png
"""

# TensorFlow MUST be imported before pandas/pyarrow on Windows: pyarrow ships its
# own msvcp140.dll, and if that loads first TensorFlow fails with
# "DLL load failed while importing _pywrap_tensorflow_internal".
import os as _os
_os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")  # DeepFace/ArcFace needs tf-keras, not Keras 3
import tensorflow  # noqa: F401,E402  (import order matters, keep first)

import argparse
import csv
import json
import os
from datetime import datetime

import cv2
import numpy as np

from config import BASE_DIR, EMBEDDING_MODEL, DETECTOR_BACKEND, COSINE_THRESHOLD

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
UNKNOWN = "unknown"


# ═══════════════════════════════════════════════════════════════════════════════
# DATA
# ═══════════════════════════════════════════════════════════════════════════════

def load_test_set(dataset_dir):
    """Return list of (image_path, true_label). true_label = person_id or 'unknown'."""
    samples = []
    for label in sorted(os.listdir(dataset_dir)):
        folder = os.path.join(dataset_dir, label)
        if not os.path.isdir(folder):
            continue
        for fname in sorted(os.listdir(folder)):
            if os.path.splitext(fname)[1].lower() in IMAGE_EXTS:
                true = UNKNOWN if label.lower() == UNKNOWN else label
                samples.append((os.path.join(folder, fname), true))
    return samples


# ═══════════════════════════════════════════════════════════════════════════════
# BASELINE — Haar Cascade, no recognition
# ═══════════════════════════════════════════════════════════════════════════════

_haar = None


def baseline_predict(image_path):
    """Detect with Haar Cascade. Always predicts 'unknown' (no recognition)."""
    global _haar
    if _haar is None:
        _haar = cv2.CascadeClassifier(
            os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        )
    img = cv2.imread(image_path)
    if img is None:
        return UNKNOWN, False
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = _haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    return UNKNOWN, len(faces) > 0


# ═══════════════════════════════════════════════════════════════════════════════
# ARCFACE
# ═══════════════════════════════════════════════════════════════════════════════

def _cos(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / n) if n else 0.0


def arcface_score(image_path, known_encodings, known_metadata):
    """
    Embed the largest face in the image and find the closest registered person.
    Returns (best_person_id, best_similarity, face_detected).
    Thresholding is applied later so the sweep can reuse these scores.
    """
    from deepface import DeepFace
    try:
        reps = DeepFace.represent(
            img_path=image_path,
            model_name=EMBEDDING_MODEL,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=False,
            align=True,
        )
    except Exception as e:
        print(f"  [warn] {os.path.basename(image_path)}: {e}")
        return None, 0.0, False

    reps = [r for r in reps if r.get("face_confidence", 1) > 0]
    if not reps:
        return None, 0.0, False

    face = max(reps, key=lambda r: r["facial_area"]["w"] * r["facial_area"]["h"])
    if not known_encodings:
        return None, 0.0, True

    sims = [_cos(face["embedding"], enc) for enc in known_encodings]
    i = int(np.argmax(sims))
    return known_metadata[i]["person_id"], sims[i], True


def apply_threshold(best_id, sim, threshold):
    return best_id if (best_id is not None and sim >= threshold) else UNKNOWN


# ═══════════════════════════════════════════════════════════════════════════════
# METRICS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_metrics(y_true, y_pred):
    """
    Positive class = Known Person.
      TP: known person, predicted with the CORRECT identity
      FP: predicted Known but wrong (an unknown person, or the wrong identity)
      FN: known person not correctly identified (said Unknown or wrong identity)
      TN: unknown person predicted Unknown
    A wrong identity counts as both a FP (bad "Known" claim) and a FN (missed person).
    """
    tp = fp = fn = tn = misid = 0
    for t, p in zip(y_true, y_pred):
        if t != UNKNOWN:
            if p == t:
                tp += 1
            else:
                fn += 1
                if p != UNKNOWN:
                    fp += 1
                    misid += 1
        else:
            if p == UNKNOWN:
                tn += 1
            else:
                fp += 1

    total = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "total": total,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "misidentified": misid,
    }


def binary_confusion(y_true, y_pred):
    """2x2 matrix [[known->known_correct, known->not], [unknown->known, unknown->unknown]]."""
    m = np.zeros((2, 2), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t != UNKNOWN:
            m[0, 0 if p == t else 1] += 1
        else:
            m[1, 0 if p != UNKNOWN else 1] += 1
    return m


# ═══════════════════════════════════════════════════════════════════════════════
# PLOTS
# ═══════════════════════════════════════════════════════════════════════════════

def plot_confusion(matrix, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(matrix, cmap="Blues")
    labels = ["Known", "Unknown"]
    ax.set_xticks([0, 1], labels=["Known (correct ID)", "Unknown / wrong"])
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    vmax = matrix.max() or 1
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > vmax / 2 else "black", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sweep(sweep, chosen, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    th = [s["threshold"] for s in sweep]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for key in ("accuracy", "precision", "recall", "f1"):
        ax.plot(th, [s[key] for s in sweep], label=key.capitalize())
    ax.axvline(chosen, color="gray", linestyle="--", label=f"Used threshold ({chosen})")
    ax.set_xlabel("Cosine similarity threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title("ArcFace — metrics vs threshold")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="Evaluate baseline vs ArcFace recognition.")
    ap.add_argument("--company", required=True, help="company_id whose registered persons to match against")
    ap.add_argument("--dataset", default=os.path.join(BASE_DIR, "dataset", "test"))
    ap.add_argument("--threshold", type=float, default=COSINE_THRESHOLD)
    ap.add_argument("--setup", action="store_true",
                    help="create dataset/test/<person_id>/ and unknown/ folders for registered persons, then exit")
    args = ap.parse_args()

    from database import load_company_face_encodings
    known_encodings, known_metadata = load_company_face_encodings(args.company)
    registered_ids = {m["person_id"] for m in known_metadata}

    if args.setup:
        os.makedirs(os.path.join(args.dataset, UNKNOWN), exist_ok=True)
        for pid in sorted(registered_ids):
            os.makedirs(os.path.join(args.dataset, pid), exist_ok=True)
        print(f"Created test folders in {args.dataset}:")
        for pid in sorted(registered_ids):
            name = next(m["name"] for m in known_metadata if m["person_id"] == pid)
            print(f"  {pid}/   <- test photos of {name}")
        print(f"  {UNKNOWN}/   <- photos of people who are NOT registered")
        if not registered_ids:
            print(f"[warn] No registered persons found for company '{args.company}'. "
                  "Register people in the app first, then run --setup again.")
        print("\nAdd the photos, then run without --setup to evaluate.")
        return

    samples = load_test_set(args.dataset) if os.path.isdir(args.dataset) else []
    if not samples:
        print(f"No test images found in: {args.dataset}\n")
        print("Create the folders automatically with:")
        print(f"    python evaluate.py --company {args.company} --setup\n")
        print("Then put photos in them:")
        print("    dataset/test/<person_id>/   photos of registered people "
              "(different from the registration photos)")
        print("    dataset/test/unknown/       photos of people who are NOT registered")
        return

    n_known = sum(1 for _, t in samples if t != UNKNOWN)
    print(f"Test images: {len(samples)}  (known: {n_known}, unknown: {len(samples) - n_known})")
    print(f"Registered persons: {len(registered_ids)}  ({len(known_encodings)} embeddings)")
    missing = {t for _, t in samples if t != UNKNOWN} - registered_ids
    if missing:
        print(f"[warn] Test folders not registered in DB (will always count as misses): {sorted(missing)}")

    rows = []
    for idx, (path, true) in enumerate(samples, 1):
        print(f"[{idx}/{len(samples)}] {os.path.relpath(path, args.dataset)}")
        _, haar_detected = baseline_predict(path)
        best_id, sim, detected = arcface_score(path, known_encodings, known_metadata)
        rows.append({
            "image": os.path.relpath(path, args.dataset),
            "true": true,
            "baseline_pred": UNKNOWN,
            "baseline_face_detected": haar_detected,
            "arcface_face_detected": detected,
            "best_match": best_id or "",
            "similarity": round(sim, 4),
            "arcface_pred": apply_threshold(best_id, sim, args.threshold),
        })

    y_true = [r["true"] for r in rows]
    base_pred = [r["baseline_pred"] for r in rows]
    arc_pred = [r["arcface_pred"] for r in rows]

    base_m = compute_metrics(y_true, base_pred)
    base_m["face_detection_rate"] = round(np.mean([r["baseline_face_detected"] for r in rows]), 4)
    arc_m = compute_metrics(y_true, arc_pred)
    arc_m["face_detection_rate"] = round(np.mean([r["arcface_face_detected"] for r in rows]), 4)

    known_sims = [r["similarity"] for r in rows if r["true"] != UNKNOWN and r["arcface_face_detected"]]
    unk_sims = [r["similarity"] for r in rows if r["true"] == UNKNOWN and r["arcface_face_detected"]]
    arc_m["mean_similarity_known"] = round(float(np.mean(known_sims)), 4) if known_sims else None
    arc_m["mean_similarity_unknown"] = round(float(np.mean(unk_sims)), 4) if unk_sims else None

    sweep = []
    for th in np.round(np.arange(0.20, 0.91, 0.02), 2):
        preds = [apply_threshold(r["best_match"] or None, r["similarity"], th) for r in rows]
        m = compute_metrics(y_true, preds)
        m["threshold"] = float(th)
        sweep.append(m)
    best = max(sweep, key=lambda s: (s["f1"], s["accuracy"]))

    out_dir = os.path.join(BASE_DIR, "logs", "evaluation", datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, "predictions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({
            "company": args.company,
            "threshold": args.threshold,
            "model": EMBEDDING_MODEL,
            "detector": DETECTOR_BACKEND,
            "baseline_haar": base_m,
            "arcface": arc_m,
            "best_threshold_by_f1": best,
            "threshold_sweep": sweep,
        }, f, indent=2)

    plot_confusion(binary_confusion(y_true, base_pred), "Baseline (Haar, no recognition)",
                   os.path.join(out_dir, "confusion_matrix_baseline.png"))
    plot_confusion(binary_confusion(y_true, arc_pred), f"ArcFace (threshold {args.threshold})",
                   os.path.join(out_dir, "confusion_matrix_arcface.png"))
    plot_sweep(sweep, args.threshold, os.path.join(out_dir, "threshold_sweep.png"))

    print("\n" + "=" * 62)
    print(f"{'Metric':<22}{'Baseline (Haar)':>18}{'ArcFace':>18}")
    print("-" * 62)
    for k in ("accuracy", "precision", "recall", "f1", "face_detection_rate"):
        print(f"{k:<22}{base_m[k]:>18}{arc_m[k]:>18}")
    for k in ("TP", "FP", "FN", "TN", "misidentified"):
        print(f"{k:<22}{base_m[k]:>18}{arc_m[k]:>18}")
    print("-" * 62)
    print(f"Mean similarity  known: {arc_m['mean_similarity_known']}   unknown: {arc_m['mean_similarity_unknown']}")
    print(f"Best threshold by F1: {best['threshold']}  (F1={best['f1']}, accuracy={best['accuracy']})")
    print(f"\nResults saved to: {out_dir}")


if __name__ == "__main__":
    main()
