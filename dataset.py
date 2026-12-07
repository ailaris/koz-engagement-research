"""
dataset.py
----------
PyTorch Dataset для уже предобработанных лиц DAiSEE (см. preprocess.py).

Ожидаемая структура на диске после preprocess.py:
    data/faces/train/110001_f000000.png
    data/faces/train/110001_f000030.png
    data/faces/train/110002_f000000.png
    ...

Метки читаются из labels.py (CSV DAiSEE) и сопоставляются с кадрами
по video_id, зашитому в имя файла.

Запускать этот файл нужно в окружении с установленным PyTorch
(например, Google Colab / Kaggle Notebook) — сам preprocess.py
от PyTorch не зависит и может запускаться где угодно.
"""

import os
from PIL import Image

import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

from labels import load_labels_csv, frame_path_to_video_id, build_consecutive_pairs

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class DaiseeEngagementDataset(Dataset):
    """
    target: "engagement" (по умолчанию) | "boredom" | "confusion" | "frustration"
    Каждая метка — уровень 0..3 (very low..very high), задача — 4-классовая
    классификация, как в большинстве рассмотренных в статье работ.
    """

    def __init__(self, faces_dir, labels_csv, target="engagement", face_size=112, train=True):
        self.faces_dir = faces_dir
        self.labels = load_labels_csv(labels_csv)
        self.target = target
        self.samples = self._build_index()

        aug = [T.RandomHorizontalFlip(p=0.5)] if train else []
        self.transform = T.Compose([
            T.Resize((face_size, face_size)),
            *aug,
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def _build_index(self):
        samples = []
        skipped = 0
        for fname in sorted(os.listdir(self.faces_dir)):
            if not fname.lower().endswith(".png"):
                continue
            video_id = frame_path_to_video_id(fname)
            label_row = self.labels.get(video_id)
            if label_row is None:
                skipped += 1
                continue
            samples.append((fname, getattr(label_row, self.target)))
        if skipped:
            print(f"[DaiseeEngagementDataset] предупреждение: {skipped} кадров "
                  f"пропущено — для них не найдена метка в CSV.")
        if not samples:
            raise RuntimeError(
                f"В {self.faces_dir} не найдено ни одного кадра с меткой. "
                f"Проверьте, что preprocess.py уже отработал и что labels_csv "
                f"соответствует этой же выборке (train/val/test)."
            )
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fname, label = self.samples[idx]
        img = Image.open(os.path.join(self.faces_dir, fname)).convert("RGB")
        img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.long)


class DaiseeFusionDataset(Dataset):
    """
    Датасет для FusionNet (model_fusion.py): для каждого кадра возвращает
    пару (текущий кадр, motion-кадр), где motion = текущий - предыдущий
    кадр ТОГО ЖЕ видео (если предыдущего нет — нулевой тензор).

    Использует те же предобработанные PNG-файлы, что и обычный датасет
    (preprocess.py менять не нужно) — пары строятся по именам файлов
    через build_consecutive_pairs() из labels.py.
    """

    def __init__(self, faces_dir, labels_csv, target="engagement", face_size=112, train=True):
        self.faces_dir = faces_dir
        self.labels = load_labels_csv(labels_csv)
        self.target = target
        self.samples = self._build_index()

        aug = [T.RandomHorizontalFlip(p=0.5)] if train else []
        # для motion-разницы горизонтальный флип применяем синхронно с face_img,
        # поэтому аугментацию делаем вручную в __getitem__, а не в Compose
        self.train = train
        self.face_size = face_size
        self.to_tensor_norm = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def _build_index(self):
        all_files = [f for f in os.listdir(self.faces_dir) if f.lower().endswith(".png")]
        pairs = build_consecutive_pairs(self.faces_dir, all_files)

        samples, skipped = [], 0
        for prev_fname, curr_fname in pairs:
            video_id = frame_path_to_video_id(curr_fname)
            label_row = self.labels.get(video_id)
            if label_row is None:
                skipped += 1
                continue
            samples.append((prev_fname, curr_fname, getattr(label_row, self.target)))
        if skipped:
            print(f"[DaiseeFusionDataset] предупреждение: {skipped} кадров "
                  f"пропущено — нет метки в CSV.")
        if not samples:
            raise RuntimeError(f"В {self.faces_dir} не найдено кадров с меткой для Fusion-датасета.")
        return samples

    def __len__(self):
        return len(self.samples)

    def _load_resized(self, fname):
        img = Image.open(os.path.join(self.faces_dir, fname)).convert("RGB")
        img = img.resize((self.face_size, self.face_size))
        return np.asarray(img).astype(np.float32)

    def __getitem__(self, idx):
        prev_fname, curr_fname, label = self.samples[idx]

        curr_arr = self._load_resized(curr_fname)
        if prev_fname is not None:
            prev_arr = self._load_resized(prev_fname)
            motion_arr = (curr_arr - prev_arr) / 255.0 + 0.5   # центрируем разницу вокруг 0.5
            motion_arr = np.clip(motion_arr, 0.0, 1.0)
        else:
            # нет предыдущего кадра (первый кадр видео) -> нейтрально-серый,
            # означает "данных о движении пока нет"
            motion_arr = np.full(curr_arr.shape, 0.5, dtype=np.float32)

        face_img = Image.fromarray(curr_arr.astype(np.uint8))
        motion_img = Image.fromarray((motion_arr * 255).astype(np.uint8))

        if self.train and torch.rand(1).item() < 0.5:
            face_img = face_img.transpose(Image.FLIP_LEFT_RIGHT)
            motion_img = motion_img.transpose(Image.FLIP_LEFT_RIGHT)

        face_t = self.to_tensor_norm(face_img)
        motion_t = self.to_tensor_norm(motion_img)
        return face_t, motion_t, torch.tensor(label, dtype=torch.long)
