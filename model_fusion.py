"""
model_fusion.py
----------------
Третья модель статьи: гибридная мультимодальная (facial + behavioral
fusion) [7]. Объединяет два сигнала через лёгкий слой слияния:

  - facial-ветка   — статичное выражение лица текущего кадра
                      (переиспользует блоки в духе LightFerNet)
  - behavioral-ветка — разница между текущим и предыдущим кадром
                      того же видео (frame difference), т.е. движение:
                      наклоны головы, моргание, ёрзание — тот же принцип,
                      что использован в эвристике живого MVP-демо, только
                      здесь эта "поведенческая" информация подаётся уже
                      как обучаемый вход CNN, а не как ручная формула.

Оба сигнала объединяются (concat) и проходят через небольшой полносвязный
fusion-слой, как описано в разделе 1.3.3 статьи.

Использует DaiseeFusionDataset из dataset.py (нужны пары кадров) и
отдельный train_fusion.py (у модели два входа вместо одного).
"""

import torch
import torch.nn as nn


def dw_sep_conv(in_ch, out_ch, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
        nn.BatchNorm2d(in_ch),
        nn.ReLU6(inplace=True),
        nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU6(inplace=True),
    )


class _TinyBackbone(nn.Module):
    """Общий маленький backbone, переиспользуется для обеих веток (разные веса)."""

    def __init__(self, in_ch=3, width=12, out_dim=48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, width, kernel_size=3, stride=2, padding=1, bias=False),  # 112->56
            nn.BatchNorm2d(width), nn.ReLU6(inplace=True),
            dw_sep_conv(width, width * 2, stride=2),                                  # 56->28
            dw_sep_conv(width * 2, width * 3, stride=2),                              # 28->14
            dw_sep_conv(width * 3, out_dim, stride=2),                                # 14->7
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = out_dim

    def forward(self, x):
        x = self.net(x)
        return self.pool(x).flatten(1)  # (B, out_dim)


class FusionNet(nn.Module):
    """
    Вход:
        face_img   — (B, 3, 112, 112) текущий кадр лица (facial-ветка)
        motion_img — (B, 3, 112, 112) разница (current - previous frame),
                     если предыдущего кадра нет — тензор из нулей
                     (behavioral-ветка)
    Выход: (B, num_classes) — логиты уровня вовлечённости
    """

    def __init__(self, num_classes=4, feat_dim=48):
        super().__init__()
        self.facial_branch = _TinyBackbone(in_ch=3, width=12, out_dim=feat_dim)
        self.motion_branch = _TinyBackbone(in_ch=3, width=8, out_dim=feat_dim // 2)

        fusion_in = feat_dim + feat_dim // 2
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, 64),
            nn.ReLU6(inplace=True),
            nn.Dropout(0.2),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, face_img, motion_img):
        f_feat = self.facial_branch(face_img)
        m_feat = self.motion_branch(motion_img)
        fused = torch.cat([f_feat, m_feat], dim=1)
        fused = self.fusion(fused)
        return self.classifier(fused)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = FusionNet(num_classes=4)
    n_params = count_parameters(model)
    face = torch.randn(2, 3, 112, 112)
    motion = torch.randn(2, 3, 112, 112)
    out = model(face, motion)
    print(f"Параметров: {n_params:,} (~{n_params/1e6:.3f} млн)")
    print(f"Выход: {tuple(out.shape)}  (ожидается (2, 4))")
