"""
train_fusion.py
----------------
Обучение FusionNet (model_fusion.py) — единственной из четырёх моделей
с двумя входами (facial + motion), поэтому у неё отдельный от train.py
тренировочный цикл (сигнатура forward отличается).

Запуск:
    python train_fusion.py \
        --train_dir data/faces/train --train_csv DAiSEE/Labels/TrainLabels.csv \
        --val_dir   data/faces/val   --val_csv   DAiSEE/Labels/ValidationLabels.csv \
        --epochs 15 --batch_size 64 --lr 1e-3
"""

import argparse
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score

from dataset import DaiseeFusionDataset
from model_fusion import FusionNet, count_parameters


def run_epoch(model, loader, device, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss, all_preds, all_labels = 0.0, [], []
    criterion = nn.CrossEntropyLoss()

    with torch.set_grad_enabled(is_train):
        for face_imgs, motion_imgs, labels in loader:
            face_imgs = face_imgs.to(device)
            motion_imgs = motion_imgs.to(device)
            labels = labels.to(device)

            logits = model(face_imgs, motion_imgs)
            loss = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * face_imgs.size(0)
            all_preds.extend(logits.argmax(dim=1).cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return avg_loss, acc, f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_dir", required=True)
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--val_dir", required=True)
    parser.add_argument("--val_csv", required=True)
    parser.add_argument("--target", default="engagement",
                         choices=["engagement", "boredom", "confusion", "frustration"])
    parser.add_argument("--face_size", type=int, default=112)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--out", default="fusion_engagement.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}")

    train_ds = DaiseeFusionDataset(args.train_dir, args.train_csv, target=args.target,
                                    face_size=args.face_size, train=True)
    val_ds = DaiseeFusionDataset(args.val_dir, args.val_csv, target=args.target,
                                  face_size=args.face_size, train=False)
    print(f"train: {len(train_ds)} кадров, val: {len(val_ds)} кадров")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    model = FusionNet(num_classes=4).to(device)
    print(f"Параметров модели: {count_parameters(model):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_f1 = 0.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc, train_f1 = run_epoch(model, train_loader, device, optimizer)
        val_loss, val_acc, val_f1 = run_epoch(model, val_loader, device, optimizer=None)
        scheduler.step()
        dt = time.time() - t0

        print(f"[{epoch:02d}/{args.epochs}] "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} train_f1={train_f1:.3f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.3f} val_f1={val_f1:.3f} | {dt:.1f}s")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), args.out)
            print(f"  -> новый лучший val_f1={val_f1:.3f}, модель сохранена в {args.out}")

    print(f"Готово. Лучший val_f1={best_val_f1:.3f}. Веса: {args.out}")


if __name__ == "__main__":
    main()
