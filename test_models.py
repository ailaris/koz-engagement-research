import torch
from pathlib import Path

from model_cnn_vit import CnnViTHybrid
from model_fusion import FusionNet

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "weights"

device = torch.device("cpu")


cnn_vit = CnnViTHybrid(num_classes=4)

cnn_vit.load_state_dict(
    torch.load(
        WEIGHTS_DIR / "cnn_vit_engagement.pt",
        map_location=device,
        weights_only=True
    )
)

cnn_vit.to(device)
cnn_vit.eval()

print("CNN + ViT loaded successfully")


fusion = FusionNet(num_classes=4)

fusion.load_state_dict(
    torch.load(
        WEIGHTS_DIR / "fusion_engagement.pt",
        map_location=device,
        weights_only=True
    )
)

fusion.to(device)
fusion.eval()

print("Fusion loaded successfully")


face = torch.randn(1, 3, 112, 112)
motion = torch.full((1, 3, 112, 112), 0.5)


with torch.inference_mode():
    cnn_output = cnn_vit(face)
    fusion_output = fusion(face, motion)

    print("CNN + ViT:", cnn_output.shape)
    print("Fusion:", fusion_output.shape)

print("All tests passed!")