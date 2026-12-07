"""
benchmark.py
------------
Измеряет метрики эффективности для Таблицы 2 статьи: число параметров,
приблизительные FLOPs и время инференса на CPU/GPU — для ЛЮБОЙ из
четырёх моделей.

Использование:
    python benchmark.py --model light_fer --weights light_fer_engagement.pt
    python benchmark.py --model head_pose --weights head_pose_engagement.pt
    python benchmark.py --model cnn_vit   --weights cnn_vit_engagement.pt
    python benchmark.py --model fusion    --weights fusion_engagement.pt

Если ptflops установлен (pip install ptflops), FLOPs считаются точно
для однoвходовых моделей (light_fer/head_pose/cnn_vit); для fusion
(два входа) автоматический расчёт не реализован — см. комментарий ниже.
"""

import argparse
import time

import torch

from model_light_fer import LightFerNet
from model_head_pose import HeadPoseNet
from model_cnn_vit import CnnViTHybrid
from model_fusion import FusionNet

MODEL_REGISTRY = {
    "light_fer": LightFerNet,
    "head_pose": HeadPoseNet,
    "cnn_vit": CnnViTHybrid,
    "fusion": FusionNet,
}


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def measure_inference_time_single(model, device, input_size=112, n_warmup=10, n_runs=50):
    model.eval().to(device)
    dummy = torch.randn(1, 3, input_size, input_size, device=device)
    with torch.no_grad():
        for _ in range(n_warmup):
            model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n_runs):
            model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.time()
    return (t1 - t0) / n_runs * 1000


def measure_inference_time_fusion(model, device, input_size=112, n_warmup=10, n_runs=50):
    model.eval().to(device)
    face = torch.randn(1, 3, input_size, input_size, device=device)
    motion = torch.randn(1, 3, input_size, input_size, device=device)
    with torch.no_grad():
        for _ in range(n_warmup):
            model(face, motion)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n_runs):
            model(face, motion)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.time()
    return (t1 - t0) / n_runs * 1000


def try_flops_single(model, input_size=112):
    try:
        from ptflops import get_model_complexity_info
        macs, _ = get_model_complexity_info(
            model, (3, input_size, input_size), as_strings=False, print_per_layer_stat=False
        )
        return macs * 2  # FLOPs ~= 2 * MACs
    except ImportError:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--weights", default=None, help="Опционально: путь к обученным весам .pt")
    parser.add_argument("--face_size", type=int, default=112)
    args = parser.parse_args()

    model_cls = MODEL_REGISTRY[args.model]
    model = model_cls(num_classes=4)
    if args.weights:
        model.load_state_dict(torch.load(args.weights, map_location="cpu"))
        print(f"Загружены веса: {args.weights}")

    n_params = count_parameters(model)
    print(f"Модель: {args.model}")
    print(f"Параметры: {n_params:,} (~{n_params/1e6:.3f} млн)")

    if args.model == "fusion":
        print("FLOPs: посчитайте отдельно как сумму FLOPs facial- и motion-веток "
              "(обе — облегчённые CNN, см. model_fusion.py); автоматический расчёт "
              "для двухвходовых моделей здесь не реализован.")
        cpu_ms = measure_inference_time_fusion(model, torch.device("cpu"), args.face_size)
    else:
        flops = try_flops_single(model, args.face_size)
        if flops is not None:
            print(f"FLOPs: ~{flops/1e6:.2f} млн")
        else:
            print("FLOPs: пропущено (установите `pip install ptflops` для точного расчёта)")
        cpu_ms = measure_inference_time_single(model, torch.device("cpu"), args.face_size)

    print(f"Время инференса на CPU: {cpu_ms:.2f} мс/кадр (~{1000/cpu_ms:.1f} FPS)")

    if torch.cuda.is_available():
        if args.model == "fusion":
            gpu_ms = measure_inference_time_fusion(model, torch.device("cuda"), args.face_size)
        else:
            gpu_ms = measure_inference_time_single(model, torch.device("cuda"), args.face_size)
        print(f"Время инференса на GPU: {gpu_ms:.2f} мс/кадр (~{1000/gpu_ms:.1f} FPS)")
    else:
        print("GPU недоступен в этой среде — измерьте на целевом edge-устройстве отдельно.")

    print(f"\nЭти числа -> строка '{args.model}' в Таблице 2 статьи.")


if __name__ == "__main__":
    main()
