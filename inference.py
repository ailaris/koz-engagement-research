import time
from collections import deque
from pathlib import Path
import cv2
import numpy as np
import torch
from torchvision import transforms
from model_cnn_vit import CnnViTHybrid
from model_fusion import FusionNet
from preprocess import load_face_detector, detect_largest_face, crop_and_resize_face

CLASSES = ['Очень низкая', 'Низкая', 'Высокая', 'Очень высокая']
WEIGHTS = Path(__file__).resolve().parent / 'weights'

class EngagementPredictor:
    def __init__(self):
        self.detector = load_face_detector()
        self.models = {}
        for name, cls, filename in [
            ('CNN + ViT', CnnViTHybrid, 'cnn_vit_engagement.pt'),
            ('Fusion', FusionNet, 'fusion_engagement.pt'),
            ('Weighted Fusion', FusionNet, 'fusion_weighted_engagement.pt'),
        ]:
            model = cls(num_classes=4)
            model.load_state_dict(torch.load(WEIGHTS / filename, map_location='cpu', weights_only=True))
            self.models[name] = model.eval()
        self.params = {n: sum(p.numel() for p in m.parameters()) for n,m in self.models.items()}
        self.transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
        self.reset()

    def reset(self):
        self.previous = None
        self.last_time = None
        self.results = None
        self.motion_available = False
        self.history = {name: deque(maxlen=3) for name in self.models}

    @torch.inference_mode()
    def predict(self, frame):
        box = detect_largest_face(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), self.detector)
        if box is None:
            self.reset()
            return None, None, False
        now = time.monotonic()
        if self.last_time is not None and now-self.last_time < 2:
            return box, self.results, self.previous is not None and self.motion_available
        face = cv2.cvtColor(crop_and_resize_face(frame, box, 112), cv2.COLOR_BGR2RGB)
        self.motion_available = self.previous is not None and now-self.last_time < 3.5
        motion = np.clip((face.astype(np.float32)-self.previous.astype(np.float32))/255+.5,0,1) if self.motion_available else np.full(face.shape,.5,dtype=np.float32)
        x = self.transform(face).unsqueeze(0)
        m = self.transform((motion*255).astype(np.uint8)).unsqueeze(0)
        results = {}
        for name, model in self.models.items():
            start = time.perf_counter()
            logits = model(x) if name == 'CNN + ViT' else model(x,m)
            elapsed = (time.perf_counter()-start)*1000
            probs = logits.softmax(dim=1)[0].tolist()
            self.history[name].append(probs)
            smoothed = np.mean(self.history[name], axis=0).tolist()
            results[name] = (smoothed, elapsed)
        self.previous, self.last_time, self.results = face.copy(), now, results
        return box, results, self.motion_available
