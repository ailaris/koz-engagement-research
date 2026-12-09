"""
PyTorch datasets for preprocessed DAiSEE facial frames.
Supports single-frame and face-motion classification.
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
    Single-frame classification dataset.
    Targets: engagement, boredom, confusion, frustration.
    Classes: 0 (Very Low) to 3 (Very High).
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
            print(f"[DaiseeEngagementDataset] Skipped {skipped} unlabeled frames.")

        if not samples:
            raise RuntimeError(
                f"No labeled frames found in {self.faces_dir}. "
                "Check preprocessing and CSV labels."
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
    Fusion dataset combining facial appearance and motion.
    Motion is calculated from consecutive frames of the same video.
    """

    def __init__(self, faces_dir, labels_csv, target="engagement", face_size=112, train=True):
        self.faces_dir = faces_dir
        self.labels = load_labels_csv(labels_csv)
        self.target = target
        self.samples = self._build_index()

        self.train = train
        self.face_size = face_size

        self.to_tensor_norm = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def _build_index(self):
        all_files = [
            f for f in os.listdir(self.faces_dir)
            if f.lower().endswith(".png")
        ]

        pairs = build_consecutive_pairs(self.faces_dir, all_files)

        samples, skipped = [], 0

        for prev_fname, curr_fname in pairs:
            video_id = frame_path_to_video_id(curr_fname)
            label_row = self.labels.get(video_id)

            if label_row is None:
                skipped += 1
                continue

            samples.append(
                (prev_fname, curr_fname, getattr(label_row, self.target))
            )

        if skipped:
            print(f"[DaiseeFusionDataset] Skipped {skipped} unlabeled frames.")

        if not samples:
            raise RuntimeError(
                f"No labeled Fusion samples found in {self.faces_dir}."
            )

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
            motion_arr = (curr_arr - prev_arr) / 255.0 + 0.5
            motion_arr = np.clip(motion_arr, 0.0, 1.0)
        else:
            motion_arr = np.full(curr_arr.shape, 0.5, dtype=np.float32)

        face_img = Image.fromarray(curr_arr.astype(np.uint8))
        motion_img = Image.fromarray((motion_arr * 255).astype(np.uint8))

        if self.train and torch.rand(1).item() < 0.5:
            face_img = face_img.transpose(Image.FLIP_LEFT_RIGHT)
            motion_img = motion_img.transpose(Image.FLIP_LEFT_RIGHT)

        face_t = self.to_tensor_norm(face_img)
        motion_t = self.to_tensor_norm(motion_img)

        return face_t, motion_t, torch.tensor(label, dtype=torch.long)