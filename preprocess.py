"""
preprocess.py
-------------
Извлекает кадры из видео DAiSEE, находит лицо, вырезает и приводит
к единому размеру. Результат — папка с готовыми PNG-кадрами лиц,
которые дальше читает dataset.py.

Использование:
    python preprocess.py \
        --videos_dir /path/to/DAiSEE/DataSet/Train \
        --out_dir data/faces/train \
        --fps 0.5 \
        --face_size 112

--fps 0.5 значит "1 кадр каждые 2 секунды" — этого достаточно для
задачи вовлечённости (состояние меняется медленно) и сильно сокращает
объём данных и время предобработки по сравнению с использованием
каждого кадра видео.

Детектор лица — Haar Cascade из OpenCV: не требует скачивания весов,
работает офлайн из коробки. Для продакшена (см. архитектуру Köz)
позже можно заменить на MediaPipe Face Detector или RetinaFace —
интерфейс extract_faces_from_video ниже спроектирован так, чтобы
детектор было легко подменить.
"""

import argparse
import os
import cv2
import numpy as np

FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


def load_face_detector():
    detector = cv2.CascadeClassifier(FACE_CASCADE_PATH)
    if detector.empty():
        raise RuntimeError(f"Не удалось загрузить каскад из {FACE_CASCADE_PATH}")
    return detector


def detect_largest_face(gray_frame, detector):
    """Возвращает (x, y, w, h) самого крупного найденного лица, либо None."""
    faces = detector.detectMultiScale(
        gray_frame, scaleFactor=1.15, minNeighbors=5, minSize=(60, 60)
    )
    if len(faces) == 0:
        return None
    # берём самое крупное лицо на кадре (на случай если в кадре несколько человек)
    return max(faces, key=lambda f: f[2] * f[3])


def crop_and_resize_face(frame, box, out_size, margin=0.25):
    """Вырезает лицо с небольшим отступом (margin) и масштабирует до out_size x out_size."""
    x, y, w, h = box
    mx, my = int(w * margin), int(h * margin)
    H, W = frame.shape[:2]
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(W, x + w + mx), min(H, y + h + my)
    face = frame[y0:y1, x0:x1]
    face = cv2.resize(face, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return face


def extract_faces_from_video(video_path, out_dir, detector, fps_sample=0.5, face_size=112):
    """
    Проходит по видео, берёт по одному кадру каждые (1/fps_sample) секунд,
    детектирует и сохраняет лицо. Возвращает число сохранённых кадров.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [!] Не удалось открыть видео: {video_path}")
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
        print(f"В {videos_dir} не найдено видеофайлов. "
              f"Проверьте путь после скачивания DAiSEE.")
        return

    print(f"Найдено {len(video_files)} видео. Начинаю извлечение лиц "
          f"(≈{fps_sample} кадр/сек, размер {face_size}x{face_size})...")

    total_saved = 0
    for i, vf in enumerate(video_files, 1):
        video_path = os.path.join(videos_dir, vf)
        saved = extract_faces_from_video(
            video_path, out_dir, detector, fps_sample=fps_sample, face_size=face_size
        )
        total_saved += saved
        print(f"  [{i}/{len(video_files)}] {vf}: сохранено {saved} кадров")

    print(f"Готово. Всего сохранено кадров с лицами: {total_saved} -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Извлечение лиц из видео DAiSEE")
    parser.add_argument("--videos_dir", required=True, help="Папка с видео (train/val/test)")
    parser.add_argument("--out_dir", required=True, help="Куда сохранять вырезанные лица")
    parser.add_argument("--fps", type=float, default=0.5, help="Сколько кадров в секунду брать")
    parser.add_argument("--face_size", type=int, default=112, help="Размер вырезанного лица (px)")
    args = parser.parse_args()
    run(args.videos_dir, args.out_dir, args.fps, args.face_size)
