"""Train the segmentation model (floorplan.segment) on prepared CubiCasa5K pairs (tools/ml/cubicasa_prep.py).

    .venv/bin/python tools/ml/train_seg.py data/cc5k --out models/seg.pt
    .venv/bin/python tools/ml/train_seg.py data/cc5k --out models/seg.pt --groups high_quality colorful --epochs 30

CPU training: random crops at the plans' WALL_PX scale, flips and quarter turns, contrast, grey fills, blur and
noise, so the model doesn't learn one agency's look. Weighted cross-entropy, as doors and windows are under
2 % of pixels. After each epoch, IoU per class on the validation plans; the best epoch (mean IoU of wall, door
and window) is kept at --out, and every epoch's numbers go to <out>.log.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from floorplan.segment import BACKGROUND, CLASSES, DOOR, WALL, WINDOW, build_model, predict  # noqa: E402

WEIGHTS = [1.0, 1.0, 2.5, 8.0, 5.0]  # background, room, wall, door, window


def load_pairs(root: Path, split: str, groups: list[str] | None, limit: int | None = None):
    files = sorted((root / split).glob("*.npz"))
    if groups:
        files = [f for f in files if f.name.split("-")[0] in groups]
    if limit:
        files = files[:limit]
    out = []
    for f in files:
        d = np.load(f)
        out.append((d["image"], d["label"], f.stem))
    return out


def augment(img: np.ndarray, lab: np.ndarray, crop: int, rng: random.Random):
    s = rng.uniform(0.8, 1.25)
    if abs(s - 1) > 0.02:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
        lab = cv2.resize(lab, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    h, w = img.shape
    if h < crop or w < crop:  # pad with paper
        ph, pw = max(h, crop), max(w, crop)
        img = np.pad(img, ((0, ph - h), (0, pw - w)), constant_values=255)
        lab = np.pad(lab, ((0, ph - h), (0, pw - w)), constant_values=BACKGROUND)
        h, w = ph, pw
    # prefer crops that hold a door or window
    for _ in range(4):
        y, x = rng.randrange(h - crop + 1), rng.randrange(w - crop + 1)
        c = lab[y:y + crop, x:x + crop]
        if (c >= DOOR).any():
            break
    img, lab = img[y:y + crop, x:x + crop], lab[y:y + crop, x:x + crop]
    k = rng.randrange(4)
    img, lab = np.rot90(img, k), np.rot90(lab, k)
    if rng.random() < 0.5:
        img, lab = img[:, ::-1], lab[:, ::-1]
    img = img.astype(np.float32)
    if rng.random() < 0.4:  # grey room fills, as listing plans have
        room = lab == 1
        img[room & (img > 200)] = rng.uniform(190, 245)
    if rng.random() < 0.5:  # contrast and paper tone
        lo, hi = rng.uniform(0, 60), rng.uniform(200, 255)
        img = lo + img / 255 * (hi - lo)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.0))
    if rng.random() < 0.3:
        img = img + np.random.normal(0, rng.uniform(2, 10), img.shape)
    return np.clip(img, 0, 255) / 255, np.ascontiguousarray(lab)


def iou(model, pairs) -> list[float]:
    inter, union = np.zeros(len(CLASSES)), np.zeros(len(CLASSES))
    model.eval()
    for img, lab, _ in pairs:
        pred = predict(model, img).argmax(0)
        for c in range(len(CLASSES)):
            inter[c] += ((pred == c) & (lab == c)).sum()
            union[c] += ((pred == c) | (lab == c)).sum()
    model.train()
    return (inter / np.maximum(union, 1)).round(3).tolist()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data", type=Path)
    ap.add_argument("--out", type=Path, default=Path("models/seg.pt"))
    ap.add_argument("--groups", nargs="+", default=None, help="CubiCasa groups to train on (default: all)")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val", type=int, default=120, help="validation plans scored each epoch")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    rng = random.Random(0)
    train = load_pairs(a.data, "train", a.groups)
    val = load_pairs(a.data, "val", a.groups, a.val)
    print(f"{len(train)} training plans, {len(val)} validation plans", flush=True)
    model = build_model(pretrained=True)
    if a.resume and a.out.exists():
        model.load_state_dict(torch.load(a.out, weights_only=True))
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(train) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(WEIGHTS))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    log = a.out.with_suffix(".log")
    best = -1.0
    for epoch in range(a.epochs):
        t0, total = time.time(), 0.0
        order = list(range(len(train)))
        rng.shuffle(order)
        for b in range(len(train) // a.batch):
            xs, ys = zip(*(augment(train[i][0], train[i][1], a.crop, rng) for i in order[b * a.batch:(b + 1) * a.batch]))
            x = torch.from_numpy(np.stack(xs)).float()[:, None]
            y = torch.from_numpy(np.stack(ys)).long()
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        scores = iou(model, val)
        key = float(np.mean([scores[WALL], scores[DOOR], scores[WINDOW]]))
        row = {"epoch": epoch + 1, "loss": round(total / max(1, len(train) // a.batch), 4),
               "iou": dict(zip(CLASSES, scores)), "minutes": round((time.time() - t0) / 60, 1)}
        if key > best:
            best = key
            torch.save(model.state_dict(), a.out)
            row["saved"] = True
        print(json.dumps(row), flush=True)
        with log.open("a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
