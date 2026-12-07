"""
model_light_fer.py
-------------------
Лёгкая CNN-архитектура в духе Light_Fer [3] / MobileNet [5] из обзора
литературы статьи: глубинно-разделяемые свёртки (depthwise separable)
+ инвертированные bottleneck-блоки (как в MobileNetV2), без тяжёлых
полносвязных слоёв. Задача — классификация уровня вовлечённости
(4 класса: very low / low / high / very high).

Это первая из четырёх моделей, выбранных для сравнения в статье
проекта Köz. Три оставшиеся (Head Pose/Gaze, Fusion, CNN-ViT) можно
добавить по этому же шаблону — dataset.py и train.py их не касаются.
"""

import torch
import torch.nn as nn


def depthwise_separable_conv(in_ch, out_ch, stride=1):
    """Depthwise conv (по каналам) + Pointwise conv (1x1, смешивает каналы)."""
    return nn.Sequential(
        nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
        nn.BatchNorm2d(in_ch),
        nn.ReLU6(inplace=True),
        nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU6(inplace=True),
    )


class InvertedBottleneck(nn.Module):
    """Блок MobileNetV2: расширение -> depthwise -> сжатие, с residual-связью при возможности."""

    def __init__(self, in_ch, out_ch, stride=1, expand_ratio=4):
        super().__init__()
        hidden = in_ch * expand_ratio
        self.use_residual = stride == 1 and in_ch == out_ch

        self.block = nn.Sequential(
            # расширение (1x1)
            nn.Conv2d(in_ch, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU6(inplace=True),
            # depthwise (3x3, групповая свёртка по каналам)
            nn.Conv2d(hidden, hidden, kernel_size=3, stride=stride, padding=1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU6(inplace=True),
            # сжатие (1x1), без активации — линейный bottleneck
            nn.Conv2d(hidden, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x):
        out = self.block(x)
        if self.use_residual:
            out = out + x
        return out


class LightFerNet(nn.Module):
    """
    Вход:  (B, 3, 112, 112) — вырезанное и выровненное лицо
    Выход: (B, num_classes) — логиты уровня вовлечённости

    Число параметров ожидается в районе 0.2-0.3 млн — сопоставимо с
    показателями Light_Fer [3], упомянутыми в обзоре литературы.
    """

    def __init__(self, num_classes=4, width=16):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, kernel_size=3, stride=2, padding=1, bias=False),  # 112->56
            nn.BatchNorm2d(width),
            nn.ReLU6(inplace=True),
        )

        self.stage1 = depthwise_separable_conv(width, width * 2, stride=2)        # 56->28
        self.stage2 = InvertedBottleneck(width * 2, width * 3, stride=2)          # 28->14
        self.stage3 = InvertedBottleneck(width * 3, width * 3, stride=1)          # 14->14 (residual)
        self.stage4 = InvertedBottleneck(width * 3, width * 4, stride=2)          # 14->7

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(width * 4, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = LightFerNet(num_classes=4)
    n_params = count_parameters(model)
    dummy = torch.randn(2, 3, 112, 112)
    out = model(dummy)
    print(f"Параметров: {n_params:,} (~{n_params/1e6:.3f} млн)")
    print(f"Выход: {tuple(out.shape)}  (ожидается (2, 4))")
