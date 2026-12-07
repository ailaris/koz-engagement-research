"""
model_head_pose.py
-------------------
Вторая из четырёх моделей статьи: "Head Pose / Gaze Estimation" —
облегчённая архитектура в духе GADS [4], ориентированная на сигнал
положения головы/взгляда, а не на мелкую мимику.

Важное честное уточнение (для раздела "Методология" статьи):
в DAiSEE нет отдельных меток положения головы/угла взгляда — есть
только 4 аффективных состояния (в т.ч. Engagement). Поэтому эта
модель, как и в ряде рассмотренных работ, обучается НАПРЯМУЮ на
метку Engagement, но использует архитектуру, спроектированную под
сигнал geometric/pose-типа: более агрессивное раннее понижение
разрешения (внимание к общей геометрии лица и головы, а не к мелким
деталям текстуры кожи) и более простая, "широкая" голова классификатора.
Это стандартное инженерное упрощение, когда нет отдельного датасета
позы головы, размеченного вместе с вовлечённостью — его стоит явно
отметить как допущение в разделе "Ограничения" статьи.

Архитектура значительно легче Light_Fer-style модели по дизайну:
меньше слоёв, более широкие свёртки на входе (захват общей геометрии),
без inverted bottleneck — ближе к духу "сверхлёгких" (super lightweight)
моделей, упомянутых в обзоре литературы.
"""

import torch
import torch.nn as nn


class HeadPoseNet(nn.Module):
    """
    Вход:  (B, 3, 112, 112) — вырезанное лицо (с небольшим запасом вокруг,
            preprocess.py уже добавляет margin=0.25, что сохраняет часть
            контура головы/плеч — полезно именно для этой модели)
    Выход: (B, num_classes) — логиты уровня вовлечённости

    Дизайн специально проще и "шире", чем LightFerNet — меньше глубины,
    крупные ядра свёртки на первых слоях (лучше захватывают общую форму
    и ориентацию головы, а не мелкие детали мимики).
    """

    def __init__(self, num_classes=4, width=20):
        super().__init__()
        self.features = nn.Sequential(
            # крупное ядро 5x5 на входе — шире рецептивное поле сразу,
            # что лучше отражает идею "смотрим на положение головы целиком"
            nn.Conv2d(3, width, kernel_size=5, stride=2, padding=2, bias=False),   # 112->56
            nn.BatchNorm2d(width),
            nn.ReLU6(inplace=True),

            nn.Conv2d(width, width * 2, kernel_size=5, stride=2, padding=2, bias=False),  # 56->28
            nn.BatchNorm2d(width * 2),
            nn.ReLU6(inplace=True),

            nn.Conv2d(width * 2, width * 2, kernel_size=3, stride=2, padding=1,
                      groups=width * 2, bias=False),  # depthwise, 28->14
            nn.Conv2d(width * 2, width * 3, kernel_size=1, bias=False),            # pointwise
            nn.BatchNorm2d(width * 3),
            nn.ReLU6(inplace=True),

            nn.Conv2d(width * 3, width * 3, kernel_size=3, stride=2, padding=1,
                      groups=width * 3, bias=False),  # depthwise, 14->7
            nn.Conv2d(width * 3, width * 3, kernel_size=1, bias=False),
            nn.BatchNorm2d(width * 3),
            nn.ReLU6(inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(width * 3, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = HeadPoseNet(num_classes=4)
    n_params = count_parameters(model)
    dummy = torch.randn(2, 3, 112, 112)
    out = model(dummy)
    print(f"Параметров: {n_params:,} (~{n_params/1e6:.3f} млн)")
    print(f"Выход: {tuple(out.shape)}  (ожидается (2, 4))")
