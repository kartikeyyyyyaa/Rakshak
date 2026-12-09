"""Load a third-party Ultralytics checkpoint WITHOUT running its pickle code.

torch.load(weights_only=True) uses PyTorch's restricted unpickler; only the classes listed in
ALLOW (standard YOLOv8 layers, verified with scan_pickle.py) may be rebuilt. The weights are then
copied into a fresh model built from Ultralytics' own yaml and re-saved as a clean checkpoint.
"""
import sys
import torch
from ultralytics.nn import tasks
from ultralytics.nn.modules import block, conv, head

ALLOW = [tasks.DetectionModel, block.Bottleneck, block.C2f, block.DFL, block.SPPF, conv.Concat, conv.Conv,
         head.Detect, set, torch.nn.modules.container.Sequential, torch.nn.modules.container.ModuleList,
         torch.nn.modules.conv.Conv2d, torch.nn.modules.batchnorm.BatchNorm2d, torch.nn.modules.activation.SiLU,
         torch.nn.modules.pooling.MaxPool2d, torch.nn.modules.upsampling.Upsample]


def safe_load(path):
    torch.serialization.add_safe_globals(ALLOW)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = ck.get("ema") or ck["model"]
    return dict(state=m.float().state_dict(), yaml=dict(m.yaml), names=dict(m.names),
                train_args=ck.get("train_args"))


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    c = safe_load(src)
    fresh = tasks.DetectionModel(c["yaml"], nc=len(c["names"]), verbose=False)
    missing, unexpected = fresh.load_state_dict(c["state"], strict=True), None
    fresh.names = c["names"]
    torch.save(dict(state=fresh.state_dict(), yaml=c["yaml"], names=c["names"], train_args=c["train_args"]), dst)
    ta = c["train_args"] or {}
    print(src, "->", dst, "| classes", c["names"], "| imgsz", ta.get("imgsz"), "| epochs", ta.get("epochs"), "| data", ta.get("data"))
