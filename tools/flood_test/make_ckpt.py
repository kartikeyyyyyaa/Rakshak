"""Turn a *_state.pt (weights only, from safe_load.py) back into a normal Ultralytics checkpoint WE wrote,
so rakshak-ml's runtime (which calls YOLO(path)) can load it."""
import sys, torch
from ultralytics.nn.tasks import DetectionModel
c = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
net = DetectionModel(c["yaml"], nc=len(c["names"]), verbose=False)
net.load_state_dict(c["state"])
net.names = c["names"]
net.args = dict(c["train_args"] or {}, task="detect")
torch.save({"model": net.half(), "ema": None, "updates": 0, "train_args": net.args, "date": "2026-12-09",
            "version": "rebuilt-from-weights"}, sys.argv[2])
print("wrote", sys.argv[2])
