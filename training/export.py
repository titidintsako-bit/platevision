"""Export a saved CRNN checkpoint to ONNX for the browser.

`train_crnn.py` does this at the end of a run; this script exists so a checkpoint
from an interrupted run can still be exported.

    python3 training/export.py --ckpt training/out/crnn_za.pt --onnx vendor/models/crnn.onnx
"""
import argparse
import json
from pathlib import Path

import torch

from train_crnn import ALPHABET, IMG_H, IMG_W, CRNN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--locale", default="za")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    model = CRNN()
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.eval()
    params = sum(p.numel() for p in model.parameters())

    Path(args.onnx).parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        torch.zeros(1, 1, IMG_H, IMG_W),
        args.onnx,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    size = Path(args.onnx).stat().st_size
    meta = {
        "alphabet": ALPHABET,
        "img_h": IMG_H,
        "img_w": IMG_W,
        "params": params,
        "onnx_bytes": size,
        "locale": args.locale,
        "note": args.note,
        "synthetic_font_note": "Trained on synthetic renders using a bold sans substitute, "
                               "not the proprietary SANS 1116 GE plate typeface.",
    }
    Path(args.onnx).with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {args.onnx} ({size / 1e6:.2f} MB) and metadata")


if __name__ == "__main__":
    main()
