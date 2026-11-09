"""Small camera-only STOP/yield classifier. Hidden seeds and exact RGBs stay out of training."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

torch.manual_seed(20261109)
np.random.seed(20261109)
torch.set_num_threads(4)
root = Path(__file__).parent
data = root / "data/road-signs-v2"
out = root / "../../_audit/jev/public/models/road-sign-v1"
out.mkdir(parents=True, exist_ok=True)
classes = ["other", "stop", "yield"]
seen, splits, audit, seed_sets = set(), {}, {}, []
for name in ("train", "val", "test"):
    directory = "final-test" if name == "test" else name
    index = json.loads((data / directory / "index.json").read_text())
    raw_bytes = (data / directory / "crops.bin").read_bytes()
    if name == "train":
        extra = json.loads((data / "train-extra/index.json").read_text())
        index["seeds"] += extra["seeds"]; index["frames"] += extra["frames"]
        raw_bytes += (data / "train-extra/crops.bin").read_bytes()
    seeds = set(index["seeds"])
    if any(seeds & previous for previous in seed_sets):
        raise ValueError("overlapping seeds")
    seed_sets.append(seeds)
    raw = np.frombuffer(raw_bytes, np.uint8).reshape(-1, 3072)
    if len(raw) != len(index["frames"]):
        raise ValueError("bad crop count")
    keep = []
    for i, image in enumerate(raw):
        key = hashlib.sha256(image.tobytes()).hexdigest()
        if key not in seen:
            seen.add(key)
            keep.append(i)
    x = torch.tensor(raw[keep].copy(), dtype=torch.float32) / 255 - 0.5
    y = torch.tensor([classes.index(index["frames"][i]["label"]) for i in keep])
    splits[name] = x, y
    audit[name] = {"seeds": sorted(seeds), "captured": len(raw), "unique_unseen": len(keep),
                   "sha256": hashlib.sha256(raw.tobytes()).hexdigest()}

device = "cuda" if torch.cuda.is_available() else "cpu"
net = nn.Sequential(nn.Conv2d(3, 12, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(12, 16, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(4), nn.Flatten(),
    nn.Linear(256, 48), nn.ReLU(), nn.Linear(48, 3)).to(device)
def image_tensor(flat):
    return flat.reshape(-1, 32, 32, 3).permute(0, 3, 1, 2).contiguous()
x, y = (v.to(device) for v in splits["train"])
counts = torch.bincount(y, minlength=3)
loss_fn = nn.CrossEntropyLoss(weight=len(y) / (3 * counts.float()))
optimizer = torch.optim.Adam(net.parameters(), lr=0.002)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)
best_score, best, best_epoch = None, None, 0
for epoch in range(200):
    net.train()
    for indices in torch.randperm(len(x), device=device).split(128):
        batch = x[indices].reshape(-1, 32, 32, 3) + 0.5
        # Per-image photometric variation; spatial position remains calibrated.
        gain = torch.rand(len(batch), 1, 1, 3, device=device) * 0.4 + 0.8
        batch = (batch * gain).clamp(0, 1) - 0.5
        logits = net(batch.permute(0, 3, 1, 2).contiguous())
        loss = loss_fn(logits, y[indices])
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    scheduler.step()
    net.eval()
    with torch.no_grad():
        vx, vy = (v.to(device) for v in splits["val"])
        val_logits = net(image_tensor(vx))
        val_loss = nn.functional.cross_entropy(val_logits, vy).item()
        probabilities = val_logits.softmax(1)
        confidence, predicted = probabilities.max(1)
        emitted = (predicted != 0) & (confidence >= 0.98)
        accuracy = (predicted == vy).float().mean().item()
        false_sign = (emitted & (predicted != vy)).sum().item()
        recall = min(((emitted & (predicted == k) & (vy == k)).sum() / (vy == k).sum()).item() for k in (1, 2))
        score = (accuracy >= 0.98 and false_sign == 0, recall, accuracy, -val_loss)
    # Choose for the actual display task on validation only, not CE alone:
    # no confident false sign, then the highest worst-class accepted recall.
    if best_score is None or score > best_score:
        best_score = score; best_epoch = epoch + 1
        best = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
net.load_state_dict(best)
net.cpu().eval()
report = {"splits": audit, "best_epoch": best_epoch, "threshold": 0.98,
    "selection": "validation zero false sign and accuracy>=0.98; maximize worst-class recall", "metrics": {}}
torch.save({"state": best, "architecture": "sign-cnn-v1"}, data / "development.pt")
with torch.no_grad():
    for name, (sx, sy) in splits.items():
        probabilities = net(image_tensor(sx)).softmax(1).numpy()
        predicted = probabilities.argmax(1)
        emitted = (predicted != 0) & (probabilities.max(1) >= 0.98)
        truth = sy.numpy()
        report["metrics"][name] = {"count": len(sx), "accuracy": float((predicted == truth).mean()),
            "false_sign": int((emitted & (predicted != truth)).sum()),
            "recall": {label: float((emitted & (predicted == i) & (truth == i)).sum() / max(1, (truth == i).sum()))
                       for i, label in enumerate(classes) if i}}
        if name == "val" and (report["metrics"][name]["accuracy"] < 0.98 or report["metrics"][name]["false_sign"] or min(report["metrics"][name]["recall"].values()) < 0.9):
            print(json.dumps(report, indent=2), flush=True)
            raise SystemExit("validation failed; hidden test not evaluated")
test = report["metrics"]["test"]
report["passed"] = test["accuracy"] >= 0.98 and test["false_sign"] == 0 and min(test["recall"].values()) >= 0.9
(data / "training-report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2), flush=True)
if not report["passed"]:
    raise SystemExit("road-sign acceptance failed; runtime weights not exported")
weights = np.concatenate([best[k].numpy().ravel() for k in ("0.weight", "0.bias", "3.weight", "3.bias", "7.weight", "7.bias", "9.weight", "9.bias")]).astype("<f4")
binary = weights.tobytes()
(out / "weights.bin").write_bytes(binary)
(out / "manifest.json").write_text(json.dumps({"architecture": "sign-cnn-v1", "crop": 32, "window_m": 1.2, "classes": classes,
    "parameters": len(weights), "sha256": hashlib.sha256(binary).hexdigest(), "threshold": 0.98,
    "purpose": "experimental camera sign display; static ROI proposal only", "validation": report}, indent=2))
torch.save({"state": best, "report": report}, data / "candidate.pt")
parity = []
with torch.no_grad():
    indices = [int(torch.where(splits["val"][1] == k)[0][i]) for k in range(3) for i in range(2)]
    for flat in splits["val"][0][indices]:
        rgb = ((flat + 0.5) * 255).round().to(torch.uint8)
        parity.append({"rgb": rgb.tolist(), "probabilities": net(image_tensor(flat[None])).softmax(1)[0].tolist()})
(out / "parity.json").write_text(json.dumps(parity))
