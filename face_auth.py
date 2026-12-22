#!/usr/bin/env python3
"""Owner-only webcam face verification using OpenCV YuNet + SFace.

Examples:
  python face_auth.py --mode enroll
  python face_auth.py --mode verify
  python face_auth.py --mode verify --threshold 0.55
"""

import argparse
import os
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
DETECTOR_FILE = MODELS / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_FILE = MODELS / "face_recognition_sface_2021dec.onnx"
PROFILE_FILE = ROOT / "data" / "owner.npz"
SAMPLE_COUNT = 15
MIN_FACE_SIZE = 100  # Min width and height in pixels
REQUIRED_MATCH_FRAMES = 5


def load_models():
    for filename in (DETECTOR_FILE, RECOGNIZER_FILE):
        if not filename.is_file():
            raise FileNotFoundError(
                f"Missing model: {filename}\nRun: bash download_models.sh"
            )
    detector = cv2.FaceDetectorYN.create(
        str(DETECTOR_FILE), "", (320, 320), 0.85, 0.3, 5000
    )
    recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER_FILE), "")
    return detector, recognizer


def open_camera(index):
    # V4L2 is the normal webcam backend on Ubuntu.
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open webcam index {index}. Try --camera 1.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def find_single_face(detector, frame):
    height, width = frame.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)
    if faces is None or len(faces) == 0:
        return None, "NO FACE"
    if len(faces) > 1:
        return None, "MULTIPLE FACES - DENIED"
    face = faces[0]
    if min(float(face[2]), float(face[3])) < MIN_FACE_SIZE:
        return None, "MOVE CLOSER"
    return face, None


def make_embedding(recognizer, frame, face):
    aligned = recognizer.alignCrop(frame, face)
    feature = np.asarray(recognizer.feature(aligned), dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(feature))
    if not np.isfinite(norm) or norm < 1e-8:
        raise RuntimeError("Invalid face feature; retry with better lighting.")
    return feature / norm


def display(frame, face, status, detail, color):
    if face is not None:
        x, y, w, h = (int(v) for v in face[:4])
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 90), (20, 20, 20), -1)
    cv2.putText(frame, status, (15, 32), cv2.FONT_HERSHEY_SIMPLEX,
                0.73, color, 2, cv2.LINE_AA)
    cv2.putText(frame, detail, (15, 64), cv2.FONT_HERSHEY_SIMPLEX,
                0.54, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.imshow("Owner Face Authentication", frame)


def enroll(detector, recognizer, cap):
    samples = []
    print("[ENROLL] Sit alone in front of the camera.")
    print("[ENROLL] Press SPACE 15 times, varying head direction and lighting.")
    print("[ENROLL] Press Q/ESC to cancel. No partial profile is saved.")
    if PROFILE_FILE.exists():
        print("[ENROLL] An existing profile will be REPLACED after 15 captures.")

    while True:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Webcam stopped returning frames.")
        frame = cv2.flip(frame, 1)
        face, problem = find_single_face(detector, frame)
        status = problem or "READY - PRESS SPACE"
        color = (0, 0, 255) if problem else (0, 200, 255)
        display(frame, face, status,
                f"Samples: {len(samples)}/{SAMPLE_COUNT} | SPACE capture | Q quit",
                color)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            print("[ENROLL] Cancelled. Existing profile unchanged.")
            return
        if key == 32:  # Space
            if face is None:
                print(f"[ENROLL] Not captured: {problem}")
                continue
            samples.append(make_embedding(recognizer, frame, face))
            print(f"[ENROLL] Captured {len(samples)}/{SAMPLE_COUNT}")
            if len(samples) == SAMPLE_COUNT:
                stacked = np.stack(samples).astype(np.float32)
                centroid = stacked.mean(axis=0)
                centroid /= np.linalg.norm(centroid)
                PROFILE_FILE.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(PROFILE_FILE, centroid=centroid,
                                    samples=stacked)
                os.chmod(PROFILE_FILE, 0o600)
                print("[ENROLL] Profile saved locally.")
                print("[ENROLL] Now run: python face_auth.py --mode verify")
                return


def verify(detector, recognizer, cap, threshold, frames):
    if not PROFILE_FILE.is_file():
        raise FileNotFoundError("No owner profile. Run --mode enroll first.")
    with np.load(PROFILE_FILE, allow_pickle=False) as profile:
        centroid = np.asarray(profile["centroid"], dtype=np.float32).reshape(-1)
    centroid_norm = float(np.linalg.norm(centroid))
    if not np.isfinite(centroid_norm) or centroid_norm < 1e-8:
        raise ValueError("Owner profile is invalid. Enroll again.")
    centroid /= centroid_norm
    consecutive_matches = 0
    last_status = None
    print(f"[VERIFY] Threshold={threshold:.2f}, consecutive frames={frames}")
    print("[VERIFY] Press Q/ESC to close the camera window.")

    while True:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Webcam stopped returning frames.")
        frame = cv2.flip(frame, 1)
        face, problem = find_single_face(detector, frame)
        score = None
        if face is None:
            consecutive_matches = 0
            status = problem
            color = (0, 0, 255)
        else:
            vector = make_embedding(recognizer, frame, face)
            score = float(np.dot(centroid, vector))  # Cosine similarity
            if score >= threshold:
                consecutive_matches = min(consecutive_matches + 1, frames)
                if consecutive_matches == frames:
                    status = "ACCESS GRANTED"
                    color = (0, 220, 0)
                else:
                    status = "VERIFYING"
                    color = (0, 200, 255)
            else:
                consecutive_matches = 0
                status = "ACCESS DENIED"
                color = (0, 0, 255)

        detail = (f"Score: {score:.3f} | Limit: {threshold:.2f} | "
                  f"Match: {consecutive_matches}/{frames} | Q quit"
                  if score is not None else "No verified owner | Q quit")
        display(frame, face, status, detail, color)
        if status != last_status:
            print(f"[VERIFY] {status}" + (f" (score={score:.3f})" if score is not None else ""))
            last_status = status
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
            return


def main():
    parser = argparse.ArgumentParser(description="Owner-only webcam facial verification")
    parser.add_argument("--mode", choices=("enroll", "verify"), default="verify")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.50,
                        help="Cosine similarity threshold; default 0.50")
    parser.add_argument("--frames", type=int, default=REQUIRED_MATCH_FRAMES,
                        help="Consecutive matching frames required; default 5")
    args = parser.parse_args()
    if not (-1.0 <= args.threshold <= 1.0):
        parser.error("--threshold must be between -1 and 1")
    if args.frames < 1:
        parser.error("--frames must be >= 1")
    cap = None
    try:
        detector, recognizer = load_models()
        if args.mode == "verify" and not PROFILE_FILE.is_file():
            raise FileNotFoundError("No owner profile. Run --mode enroll first.")
        cap = open_camera(args.camera)
        if args.mode == "enroll":
            enroll(detector, recognizer, cap)
        else:
            verify(detector, recognizer, cap, args.threshold, args.frames)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        sys.exit(1)
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
