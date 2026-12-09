"""
Extracts and preprocesses facial frames from DAiSEE videos.
Sampling rate: 0.5 FPS.
Output resolution: 112x112.
Face detector: OpenCV Haar Cascade.
"""

import argparse
import os
import cv2

FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


def load_face_detector():
    detector = cv2.CascadeClassifier(FACE_CASCADE_PATH)
    if detector.empty():
        raise RuntimeError(f"Failed to load cascade: {FACE_CASCADE_PATH}")
    return detector


def detect_largest_face(gray_frame, detector):
    faces = detector.detectMultiScale(
        gray_frame, scaleFactor=1.15, minNeighbors=5, minSize=(60, 60)
    )
    if len(faces) == 0:
        return None
    return max(faces, key=lambda f: f[2] * f[3])


def crop_and_resize_face(frame, box, out_size, margin=0.25):
    x, y, w, h = box
    mx, my = int(w * margin), int(h * margin)
    H, W = frame.shape[:2]
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(W, x + w + mx), min(H, y + h + my)
    face = frame[y0:y1, x0:x1]
    face = cv2.resize(face, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return face


def extract_faces_from_video(video_path, out_dir, detector, fps_sample=0.5, face_size=112):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Failed to open video: {video_path}")
        return 0

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(native_fps / fps_sample)))

    os.makedirs(out_dir, exist_ok=True)
    video_id = os.path.splitext(os.path.basename(video_path))[0]

    frame_idx, saved = 0, 0

    while True:
        ok, frame = cap.read()

        if not ok:
            break

        if frame_idx % step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            box = detect_largest_face(gray, detector)

            if box is not None:
                face = crop_and_resize_face(frame, box, face_size)
                out_path = os.path.join(out_dir, f"{video_id}_f{frame_idx:06d}.png")
                cv2.imwrite(out_path, face)
                saved += 1

        frame_idx += 1

    cap.release()
    return saved


def run(videos_dir, out_dir, fps_sample, face_size):
    detector = load_face_detector()

    video_files = [
        f for f in os.listdir(videos_dir)
        if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
    ]

    if not video_files:
        print(f"No video files found in {videos_dir}")
        return

    print(f"Processing {len(video_files)} videos at {fps_sample} FPS")

    total_saved = 0

    for i, vf in enumerate(video_files, 1):
        video_path = os.path.join(videos_dir, vf)

        saved = extract_faces_from_video(
            video_path, out_dir, detector,
            fps_sample=fps_sample, face_size=face_size
        )

        total_saved += saved
        print(f"[{i}/{len(video_files)}] {vf}: {saved} frames saved")

    print(f"Total frames saved: {total_saved} -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DAiSEE facial frame extraction")

    parser.add_argument("--videos_dir", required=True, help="Video directory")
    parser.add_argument("--out_dir", required=True, help="Output directory")
    parser.add_argument("--fps", type=float, default=0.5, help="Sampling rate")
    parser.add_argument("--face_size", type=int, default=112, help="Face image size")

    args = parser.parse_args()

    run(args.videos_dir, args.out_dir, args.fps, args.face_size)