import os
import torch
import torch.nn as nn
from datetime import datetime

from networks.RetrievalNet import SOLAR

# ===== 설정 =====
OUTPUT_DIM = 1024          # B안(임베딩 1024) 기준
NUM_CLASSES_HINT = 3576    # 모델이 classifier.out_features로 덮어씀
BATCH = 1
H, W = 1024, 1024
USE_FORWARD_TEST = False   # True면 추론 경로로 한 바퀴

# 로그 파일
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_TXT = f"shape_trace_{ts}.txt"

# ----- Hook 유틸 -----
def human_name(m): return m.__class__.__name__

def make_hook(name):
    def hook(module, inputs, output):
        in_shapes = [tuple(t.shape) for t in inputs if torch.is_tensor(t)]
        out_shapes = []
        if torch.is_tensor(output): out_shapes = [tuple(output.shape)]
        elif isinstance(output, (list, tuple)):
            out_shapes = [tuple(t.shape) for t in output if torch.is_tensor(t)]
        line = f"[{name:<60}] in={in_shapes} -> out={out_shapes}"
        print(line)
        with open(LOG_TXT, "a") as f: f.write(line + "\n")
    return hook

INTERESTING_TYPES = (nn.Conv2d, nn.BatchNorm2d, nn.ReLU, nn.GELU,
                     nn.AdaptiveAvgPool2d, nn.AvgPool2d, nn.MaxPool2d, nn.Linear)
NAME_KEYS = ("backbone", "layer", "SOA", "soa", "gem", "GeM", "whiten", "classifier")

def register_hooks(model):
    handles = []
    for name, m in model.named_modules():
        if isinstance(m, INTERESTING_TYPES) or any(k in name for k in NAME_KEYS):
            try: handles.append(m.register_forward_hook(make_hook(f"{name}::{human_name(m)}")))
            except: pass
    return handles

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SOLAR(outputdim=OUTPUT_DIM, classifier_num=NUM_CLASSES_HINT).to(device).eval()

    # 임베딩/whiten 채널 확인 메시지(모델이 내부에서 print 하는 것 외에 보강)
    if hasattr(model, "backbone") and hasattr(model, "whiten"):
        print(">>> sanity: backbone_out =", getattr(model.backbone, "outputdim_block5", "?."),
              "/ whiten_out =", getattr(model, "outputdim", "?."))
    else:
        print(">>> warning: cannot inspect backbone/whiten easily")

    # hook 등록
    handles = register_hooks(model)
    print(f">> hooks registered: {len(handles)} (log: {LOG_TXT})")

    # 입력/라벨 준비 (학습 경로는 label 필수)
    images = torch.randn(BATCH, 3, H, W, device=device)
    # classifier의 out_features를 신뢰
    num_classes = getattr(getattr(model, "classifier", None), "out_features", NUM_CLASSES_HINT)
    labels = torch.zeros(BATCH, dtype=torch.long, device=device) % num_classes  # 더미 라벨(0)

    with torch.no_grad():
        if USE_FORWARD_TEST:
            _ = model.forward_test(images)     # 특징 추출 경로
        else:
            _ = model(images, labels)          # 학습(ArcFace) 경로

    for h in handles: h.remove()
    print(">> done.")

if __name__ == "__main__":
    if os.path.exists(LOG_TXT):
        os.rename(LOG_TXT, LOG_TXT.replace(".txt", "_old.txt"))
    main()
