"""Step 7: compare ways of feeding a frame to the detector, on the VAL part of the train clips only.

    python scripts/compare_inference.py                        # all modes + speed
    python scripts/compare_inference.py --modes full1280 --no-speed
    python scripts/compare_inference.py --modes full1920 --weights runs/train/v2_p2/weights/best.pt \\
        --out docs/logs/compare_inference_v2_p2.md

Eval clips are never read (task rule 1). Note that val ground truth is the automatic labels, not hand
checked: the numbers rank the modes, they are not the quality of the detector.

Reads  data/frames/index.csv (split == "val"), data/labels/final/<clip>.csv, weights/vehicle_det.pt
Writes docs/logs/compare_inference.md      accuracy per band, thresholds, FLOPs, measured FPS
"""
import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer import WEIGHTS, Detector, net_shapes  # noqa: E402
from metrics import (SCORED, at_threshold, average_precision, best_f1_threshold, match_frame,  # noqa: E402
                     pred_bands)


def load_val():
    with open(ROOT / "data" / "frames" / "index.csv", newline="") as f:
        frames = [r for r in csv.DictReader(f) if r["split"] == "val"]
    assert frames and all(r["role"] == "train" for r in frames)
    gt = defaultdict(list)
    for clip in sorted({r["clip"] for r in frames}):
        with open(ROOT / "data" / "labels" / "final" / f"{clip}.csv", newline="") as f:
            for r in csv.DictReader(f):
                gt[(clip, int(r["frame_idx"]))].append(([float(r[c]) for c in ("x1", "y1", "x2", "y2")], r["band"]))
    return frames, gt


def accuracy(det, mode, frames, gt):
    """matches[(band, iou)] and per clip, n_gt[band] and per clip."""
    matches, n_gt = defaultdict(list), defaultdict(int)
    for fr in frames:
        clip, k = fr["clip"], int(fr["frame_idx"])
        img = cv2.imread(str(ROOT / fr["path"]))
        H, W = img.shape[:2]
        pred = det(img, mode)
        boxes = np.array([g[0] for g in gt[(clip, k)]]).reshape(-1, 4)
        bands = [g[1] for g in gt[(clip, k)]]
        pb = pred_bands(pred, W, H)
        for band, wanted in SCORED.items():
            n = sum(b in wanted for b in bands)
            n_gt[band] += n
            n_gt[(clip, band)] += n
            for iou in (0.5, 0.3):
                m = match_frame(pred, boxes, bands, pb, band, iou)
                matches[(band, iou)] += m
                if iou == 0.5:
                    matches[(clip, band)] += m
    return matches, n_gt


def speed(det, mode, images, threads=None):
    """Mean seconds per frame (resize + network + NMS, without reading the file)."""
    for im in images[:2]:
        det(im, mode)  # warm-up
    if threads:  # after the warm-up: ultralytics sets its own thread count on the first CPU predict
        torch.set_num_threads(threads)
    t = time.perf_counter()
    for im in images:
        det(im, mode)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / len(images)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modes", nargs="+", default=["tiles", "full1920", "full1280", "full960"])
    ap.add_argument("--no-speed", action="store_true")
    ap.add_argument("--weights", default=str(WEIGHTS))
    ap.add_argument("--out", default="docs/logs/compare_inference.md")
    ap.add_argument("--speed-frames", type=int, default=20)
    ap.add_argument("--cpu-threads", type=int, default=4)
    a = ap.parse_args()

    from ultralytics.utils.torch_utils import get_flops
    frames, gt = load_val()
    det = Detector(a.weights)
    gf640 = get_flops(det.model.model, 640)  # GFLOPs of one 640x640 run
    n_par = sum(p.numel() for p in det.model.model.parameters())
    res = {}
    for mode in a.modes:
        res[mode] = accuracy(det, mode, frames, gt)
        print(mode, "AP50 0-400:", round(average_precision(res[mode][0][("0-400", 0.5)], res[mode][1]["0-400"]), 3),
              flush=True)

    sizes = {"4K 3840x2160": (3840, 2160), "1080p": (1920, 1080)}
    fps = {}
    if not a.no_speed:
        by_size = {name: [cv2.imread(str(ROOT / f["path"])) for f in frames
                          if (int(f["width"]), int(f["height"])) == wh][:a.speed_frames]
                   for name, wh in sizes.items()}
        for dev, label in ((det.device, "GPU"), ("cpu", "CPU")):
            d = Detector(a.weights, device=dev, conf=0.2)
            for mode in a.modes:
                for name, imgs in by_size.items():
                    n = imgs if label == "GPU" else imgs[:5]
                    fps[(label, mode, name)] = 1 / speed(d, mode, n, a.cpu_threads if label == "CPU" else None)
                    assert label == "GPU" or torch.get_num_threads() == a.cpu_threads
                    print(f"{label} {mode} {name}: {fps[(label, mode, name)]:.1f} FPS", flush=True)

    clips = sorted({f["clip"] for f in frames})
    n_gt = res[a.modes[0]][1]
    log = ["# Inference modes, compared on val (train clips only)", "",
           f"Weights: {Path(a.weights).name} ({Path(a.weights).parent.parent.name}). {len(frames)} val frames; GT = automatic labels (not hand checked). Detector: {n_par} parameters. "
           f"GT boxes: 0-200 m {n_gt['0-200']}, 200-400 m {n_gt['200-400']}; beyond 400 m ignored.", "",
           "## Accuracy", "",
           "One threshold per mode = best F1 on 0-400 m at IoU 0.5. R = recall, P = precision.", "",
           "| mode | AP50 0-200 | AP50 200-400 | AP50 0-400 | AP30 0-400 | threshold | R / P 0-200 | R / P 200-400 | R / P 0-400 |",
           "|" + "---|" * 9]
    thr = {}
    for mode in a.modes:
        m, n = res[mode]
        thr[mode] = best_f1_threshold(m[("0-400", 0.5)], n["0-400"])[0]
        rp = [at_threshold(m[(b, 0.5)], n[b], thr[mode]) for b in SCORED]
        log.append(f"| {mode} | " + " | ".join(f"{average_precision(m[(b, 0.5)], n[b]):.3f}" for b in SCORED)
                   + f" | {average_precision(m[('0-400', 0.3)], n['0-400']):.3f} | {thr[mode]} | "
                   + " | ".join(f"{r:.2f} / {p:.2f}" for r, p, _ in rp) + " |")
    log += ["", "AP50 0-400 per clip (GT boxes in brackets):", "",
            "| mode | " + " | ".join(f"{c} ({n_gt[(c, '0-400')]})" for c in clips) + " |",
            "|" + "---|" * (len(clips) + 1)]
    for mode in a.modes:
        m, n = res[mode]
        log.append(f"| {mode} | " + " | ".join(f"{average_precision(m[(c, '0-400')], n[(c, '0-400')]):.3f}"
                                               for c in clips) + " |")
    log += ["", "## Cost per frame", "",
            "FPS = resize + network + NMS on this PC (RTX 3050 Laptop, FP32, PyTorch; CPU with "
            f"{a.cpu_threads} threads). Not measured on a drone board.", "",
            "| mode | " + " | ".join(f"GFLOPs {s}" for s in sizes) + " | "
            + " | ".join(f"FPS {d} {s}" for d in ("GPU", "CPU") for s in sizes) + " |",
            "|" + "---|" * (1 + len(sizes) + 2 * len(sizes))]
    for mode in a.modes:
        gf = [sum(h * w for h, w in net_shapes(*wh, mode)) / 640 ** 2 * gf640 for wh in sizes.values()]
        speeds = [f"{fps[(d, mode, s)]:.1f}" if (d, mode, s) in fps else "-" for d in ("GPU", "CPU") for s in sizes]
        log.append(f"| {mode} | " + " | ".join(f"{v:.1f}" for v in gf) + " | " + " | ".join(speeds) + " |")
    (ROOT / a.out).write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
