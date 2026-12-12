"""Train a small CRNN plate recogniser on synthetic crops and export to ONNX.

Architecture: grayscale 32x128 input -> 4 stride-2 conv blocks -> height-collapsed
feature map -> BiLSTM -> CTC over a 36-character alphabet. ~2 M parameters, which
runs in ~10 ms per crop in the browser.

    python3 training/train_crnn.py --data training/data/za --epochs 12 --out training/out/crnn_za.pt
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

IMG_H, IMG_W = 32, 128
ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# index 0 is the CTC blank
CHAR_TO_IDX = {c: i + 1 for i, c in enumerate(ALPHABET)}
IDX_TO_CHAR = {i + 1: c for i, c in enumerate(ALPHABET)}
NUM_CLASSES = len(ALPHABET) + 1


class PlateDataset(Dataset):
    def __init__(self, root, split="train", val_frac=0.1, seed=0, limit=0):
        root = Path(root)
        lines = (root / "labels.txt").read_text().strip().splitlines()
        items = []
        for line in lines:
            name, text = line.split("\t")
            items.append((root / "images" / name, text))
        rng = random.Random(seed)
        rng.shuffle(items)
        if limit:
            items = items[:limit]
        cut = int(len(items) * (1 - val_frac))
        self.items = items[:cut] if split == "train" else items[cut:]

        # Decode and resize once: on CPU the PNG decode is a real slice of the
        # step time, and the network is small enough to keep in memory as uint8.
        self.cache = []
        for path, text in self.items:
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
            self.cache.append((img, text))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, text = self.cache[i]
        x = img.astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        target = [CHAR_TO_IDX[c] for c in text if c in CHAR_TO_IDX]
        return torch.from_numpy(x).unsqueeze(0), torch.tensor(target, dtype=torch.long), text


def collate(batch):
    xs, ys, texts = zip(*batch)
    x = torch.stack(xs)
    target_lengths = torch.tensor([len(y) for y in ys], dtype=torch.long)
    y = torch.cat(ys) if ys else torch.tensor([], dtype=torch.long)
    return x, y, target_lengths, texts


class CRNN(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True),
                nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True),
                nn.MaxPool2d(2, 2),
            )
        self.cnn = nn.Sequential(
            block(1, 32),    # 16 x 64
            block(32, 64),   # 8 x 32
            block(64, 128),  # 4 x 16
            nn.Conv2d(128, 128, (4, 1)), nn.BatchNorm2d(128), nn.ReLU(True),  # 1 x 16
        )
        self.rnn = nn.LSTM(128, hidden, bidirectional=True, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden * 2, NUM_CLASSES)

    def forward(self, x):
        f = self.cnn(x)                 # B,128,1,W
        f = f.squeeze(2).permute(0, 2, 1)  # B,W,128
        out, _ = self.rnn(f)
        return self.fc(out).log_softmax(2)  # B,W,C


def decode(logits):
    """Greedy CTC decode of one [T, C] tensor."""
    best = logits.argmax(1)
    out, prev = [], -1
    for idx in best.tolist():
        if idx != 0 and idx != prev:
            out.append(IDX_TO_CHAR.get(idx, ""))
        prev = idx
    return "".join(out)


def levenshtein(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    exact = total = 0
    cer_sum = 0.0
    examples = []
    for x, _, _, texts in loader:
        logits = model(x)
        preds = [decode(logits[i]) for i in range(logits.shape[0])]
        for pred, truth in zip(preds, texts):
            total += 1
            exact += int(pred == truth)
            cer_sum += levenshtein(pred, truth) / max(1, len(truth))
            if len(examples) < 12:
                examples.append((truth, pred))
    return exact / max(1, total), cer_sum / max(1, total), examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="training/data/za")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--out", default="training/out/crnn_za.pt")
    ap.add_argument("--onnx", default="vendor/models/crnn.onnx")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=8000, help="crops to use (0 = all)")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)

    train_ds = PlateDataset(args.data, "train", limit=args.limit)
    val_ds = PlateDataset(args.data, "val", limit=args.limit)
    print(f"train={len(train_ds)} val={len(val_ds)}", flush=True)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate,
        num_workers=0, drop_last=True,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch, collate_fn=collate, num_workers=0)

    model = CRNN()
    params = sum(p.numel() for p in model.parameters())
    print(f"parameters={params:,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * max(1, len(train_loader)),
    )
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    best = 0.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for step, (x, y, ylen, _) in enumerate(train_loader, 1):
            logits = model(x)                       # B,T,C
            log_probs = logits.permute(1, 0, 2)     # T,B,C
            in_len = torch.full((x.shape[0],), logits.shape[1], dtype=torch.long)
            loss = ctc(log_probs, y, in_len, ylen)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            running += loss.item()
            if step % 50 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss={running/step:.4f}", flush=True)

        acc, cer, examples = evaluate(model, val_loader)
        print(f"epoch {epoch}: loss={running/max(1,len(train_loader)):.4f} exact={acc:.3f} cer={cer:.3f}")
        for truth, pred in examples[:6]:
            print(f"    {truth:12s} -> {pred}")
        history.append({"epoch": epoch, "exact": acc, "cer": cer})
        if acc >= best:  # also saves on the first epoch, when acc is 0
            best = acc
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.out)

    model.load_state_dict(torch.load(args.out, map_location="cpu"))
    model.eval()
    dummy = torch.zeros(1, 1, IMG_H, IMG_W)
    Path(args.onnx).parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, dummy, args.onnx,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        # torch >= 2.9 defaults to the dynamo exporter, which needs the optional
        # onnxscript package; the TorchScript path needs nothing extra.
        dynamo=False,
    )
    n_bytes = Path(args.onnx).stat().st_size
    meta = {
        "alphabet": ALPHABET,
        "img_h": IMG_H,
        "img_w": IMG_W,
        "params": params,
        "onnx_bytes": n_bytes,
        "best_val_exact": best,
        "history": history,
        "synthetic_font_note": "Trained on synthetic renders using a bold sans substitute, "
                               "not the proprietary SANS 1116 GE plate typeface.",
    }
    Path(args.onnx).with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"saved {args.out} and {args.onnx} ({n_bytes/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
