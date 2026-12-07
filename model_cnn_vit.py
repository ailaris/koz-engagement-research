"""
model_cnn_vit.py
-----------------
Четвёртая модель статьи: CNN-ViT hybrid [6][8] — более тяжёлый baseline
для верхней границы качества. Свёрточный backbone извлекает карту
признаков, которая затем рассматривается как последовательность
токенов (патчей) и обрабатывается лёгким Transformer-энкодером
(self-attention), в духе MobileViT [6].

Использует только встроенный nn.TransformerEncoderLayer из PyTorch —
дополнительные библиотеки (timm и т.п.) не нужны.
"""

import torch
import torch.nn as nn


class CNNStem(nn.Module):
    """Свёрточная часть: уменьшает 112x112 до сетки токенов 7x7."""

    def __init__(self, embed_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False),   # 112->56
            nn.BatchNorm2d(24), nn.ReLU6(inplace=True),
            nn.Conv2d(24, 40, kernel_size=3, stride=2, padding=1, bias=False),  # 56->28
            nn.BatchNorm2d(40), nn.ReLU6(inplace=True),
            nn.Conv2d(40, embed_dim, kernel_size=3, stride=2, padding=1, bias=False),  # 28->14
            nn.BatchNorm2d(embed_dim), nn.ReLU6(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=2, padding=1,
                      groups=embed_dim, bias=False),  # depthwise, 14->7
            nn.BatchNorm2d(embed_dim), nn.ReLU6(inplace=True),
        )

    def forward(self, x):
        return self.net(x)  # (B, embed_dim, 7, 7)


class CnnViTHybrid(nn.Module):
    """
    Вход:  (B, 3, 112, 112)
    Выход: (B, num_classes)

    embed_dim=64, 2 слоя трансформера, 4 головы внимания — сознательно
    больше, чем у трёх других моделей (это здесь верхняя граница
    качества/затрат для сравнения, а не кандидат в лёгкий MVP).
    """

    def __init__(self, num_classes=4, embed_dim=64, depth=2, num_heads=4, mlp_ratio=2.0):
        super().__init__()
        self.stem = CNNStem(embed_dim=embed_dim)
        self.num_tokens = 7 * 7

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens + 1, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        feat = self.stem(x)                        # (B, C, 7, 7)
        B, C, H, W = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)    # (B, 49, C)

        cls = self.cls_token.expand(B, -1, -1)      # (B, 1, C)
        tokens = torch.cat([cls, tokens], dim=1)    # (B, 50, C)
        tokens = tokens + self.pos_embed

        encoded = self.transformer(tokens)          # (B, 50, C)
        cls_out = self.norm(encoded[:, 0])           # (B, C)
        return self.classifier(cls_out)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = CnnViTHybrid(num_classes=4)
    n_params = count_parameters(model)
    dummy = torch.randn(2, 3, 112, 112)
    out = model(dummy)
    print(f"Параметров: {n_params:,} (~{n_params/1e6:.3f} млн)")
    print(f"Выход: {tuple(out.shape)}  (ожидается (2, 4))")
