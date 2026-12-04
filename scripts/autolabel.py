"""Step 3: raw auto-labels from two models, stored separately and never overwritten.

    python scripts/autolabel.py --model owlv2            # all clips in data/frames/index.csv
    python scripts/autolabel.py --model yolo --clips train_A eval

Output: data/labels/raw/<model>/<clip>.csv with columns
    clip, frame_idx, x1, y1, x2, y2, score, label        (pixels of the original frame)

These files are the "model output" of rule 2: the review step reads them and writes corrected
labels elsewhere, and the add/remove/fix counts are computed against them. A clip whose file
already exists is skipped (use --force to redo it), so the raw output is not lost by accident.
The score threshold here is deliberately low (0.1): what to keep is decided in the merge/review
step, not here.

owlv2  google/owlv2-base-patch16-ensemble, fp16, queries "a photo of a car/truck/bus/motorcycle".
       Tiled: tile = long side / 4 (960 px on 4K, 480 px on 1080p, i.e. 1080p tiles are upscaled 2x
       to OWLv2's 960 input so 14 px cars become ~28 px), 20 % overlap, plus one full-frame pass
       for vehicles larger than a tile overlap. Boxes cut by an inner tile edge are dropped
       (the neighbouring tile sees them whole), then class-agnostic NMS over all passes.
yolo   COCO YOLO11x through SAHI 640 px slices + full-frame pass, classes car/motorcycle/bus/truck.
"""
import argparse
import csv
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

ROOT = Path(__file__).resolve().parents[1]
# Model downloads (OWLv2 etc.) go next to the project, not to ~/.cache: the project drive has the space.
# Must be set before transformers / huggingface_hub are imported (they are imported lazily below).
os.environ.setdefault("HF_HUB_CACHE", str(ROOT / ".hf_cache"))
RAW_DIR = ROOT / "data" / "labels" / "raw"
COLS = ["clip", "frame_idx", "x1", "y1", "x2", "y2", "score", "label"]


def load_index(clips):
    with open(ROOT / "data" / "frames" / "index.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    by_clip = defaultdict(list)
    for r in rows:
        if not clips or r["clip"] in clips:
            by_clip[r["clip"]].append(r)
    return by_clip


def tile_origins(size: int, tile: int, overlap: float):
    if size <= tile:
        return [0]
    stride = int(tile * (1 - overlap))
    xs = list(range(0, size - tile, stride))
    return xs + [size - tile]


# ----------------------------------------------------------------------------------------- OWLv2
class OwlLabeller:
    QUERIES = ["a photo of a car", "a photo of a truck", "a photo of a bus", "a photo of a motorcycle"]
    NAMES = ["car", "truck", "bus", "motorcycle"]

    def __init__(self, conf: float, batch: int, overlap: float, tiles_per_side: int):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        name = "google/owlv2-base-patch16-ensemble"
        self.proc = Owlv2Processor.from_pretrained(name)
        self.model = Owlv2ForObjectDetection.from_pretrained(name, torch_dtype=torch.float16).cuda().eval()
        self.conf, self.batch, self.overlap, self.k = conf, batch, overlap, tiles_per_side

    @torch.inference_mode()
    def _run(self, crops):
        """crops: list of RGB arrays. Returns per crop an (N, 6) array x1,y1,x2,y2,score,cls in crop px."""
        out = []
        for i in range(0, len(crops), self.batch):
            chunk = crops[i:i + self.batch]
            inp = self.proc(text=[self.QUERIES] * len(chunk), images=chunk, return_tensors="pt").to("cuda")
            inp["pixel_values"] = inp["pixel_values"].half()
            res = self.model(**inp)
            # OWLv2 pads each image to a square at the bottom/right: boxes are relative to that square
            sizes = [(max(c.shape[:2]), max(c.shape[:2])) for c in chunk]
            dets = self.proc.post_process_grounded_object_detection(
                res, threshold=self.conf, target_sizes=sizes, text_labels=[self.QUERIES] * len(chunk))
            for d in dets:
                b = d["boxes"].float().cpu().numpy().reshape(-1, 4)
                s = d["scores"].float().cpu().numpy().reshape(-1, 1)
                lab = d["labels"].cpu().numpy().reshape(-1, 1).astype(np.float32)
                out.append(np.hstack([b, s, lab]))
        return out

    def __call__(self, rgb):
        H, W = rgb.shape[:2]
        tile = int(round(max(W, H) / self.k))
        crops, origins, inner = [], [], []
        for y0 in tile_origins(H, tile, self.overlap):
            for x0 in tile_origins(W, tile, self.overlap):
                crops.append(rgb[y0:y0 + tile, x0:x0 + tile])
                origins.append((x0, y0))
                inner.append((x0 > 0, y0 > 0, x0 + tile < W, y0 + tile < H))  # which edges are inside the frame
        crops.append(rgb)
        origins.append((0, 0))
        inner.append((False, False, False, False))
        dets = self._run(crops)

        boxes = []
        for d, (x0, y0), (il, it, ir, ib), crop in zip(dets, origins, inner, crops):
            if not len(d):
                continue
            ch, cw = crop.shape[:2]
            m = 2.0  # px margin: a box touching an inner tile edge is truncated
            keep = ~((il & (d[:, 0] <= m)) | (it & (d[:, 1] <= m)) | (ir & (d[:, 2] >= cw - m)) | (ib & (d[:, 3] >= ch - m)))
            d = d[keep].copy()
            d[:, [0, 2]] = np.clip(d[:, [0, 2]] + x0, 0, W)
            d[:, [1, 3]] = np.clip(d[:, [1, 3]] + y0, 0, H)
            boxes.append(d)
        if not boxes:
            return []
        b = np.vstack(boxes)
        keep = torchvision.ops.nms(torch.from_numpy(b[:, :4]), torch.from_numpy(b[:, 4]), 0.5).numpy()
        return [(*row[:5], self.NAMES[int(row[5])]) for row in b[keep]]


# ------------------------------------------------------------------------------------ YOLO + SAHI
class YoloLabeller:
    VEHICLE_COCO = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

    def __init__(self, conf: float, weights: str, slice_px: int):
        from sahi import AutoDetectionModel
        self.det = AutoDetectionModel.from_pretrained(
            model_type="ultralytics", model_path=weights, confidence_threshold=conf, device="cuda:0")
        self.slice = slice_px

    def __call__(self, rgb):
        from sahi.predict import get_sliced_prediction
        res = get_sliced_prediction(
            rgb, self.det, slice_height=self.slice, slice_width=self.slice,
            overlap_height_ratio=0.2, overlap_width_ratio=0.2, perform_standard_pred=True,
            postprocess_type="NMS", postprocess_match_metric="IOU", postprocess_match_threshold=0.5,
            postprocess_class_agnostic=True, verbose=0)
        out = []
        for p in res.object_prediction_list:
            if p.category.id in self.VEHICLE_COCO:
                x1, y1, x2, y2 = p.bbox.to_xyxy()
                out.append((x1, y1, x2, y2, p.score.value, self.VEHICLE_COCO[p.category.id]))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["owlv2", "yolo"], required=True)
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--force", action="store_true", help="redo clips whose raw file already exists")
    ap.add_argument("--limit", type=int, default=0, help="only the first N frames per clip (smoke test, not saved)")
    ap.add_argument("--owl-batch", type=int, default=4)
    ap.add_argument("--owl-tiles", type=int, default=4, help="tiles along the long side")
    ap.add_argument("--yolo-weights", default=str(ROOT / "yolo11x.pt"))
    ap.add_argument("--yolo-slice", type=int, default=640)
    args = ap.parse_args()

    by_clip = load_index(args.clips)
    out_dir = RAW_DIR / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = {c: r for c, r in by_clip.items() if args.force or args.limit or not (out_dir / f"{c}.csv").exists()}
    for c in sorted(set(by_clip) - set(todo)):
        print(f"skip {c}: {out_dir / (c + '.csv')} exists (use --force)")
    if not todo:
        return

    labeller = (OwlLabeller(args.conf, args.owl_batch, 0.2, args.owl_tiles) if args.model == "owlv2"
                else YoloLabeller(args.conf, args.yolo_weights, args.yolo_slice))

    for clip, frames in todo.items():
        if args.limit:
            frames = frames[:args.limit]
        rows, t0 = [], time.time()
        for i, fr in enumerate(frames):
            bgr = cv2.imread(str(ROOT / fr["path"]))
            dets = labeller(np.ascontiguousarray(bgr[:, :, ::-1]))
            rows += [dict(clip=clip, frame_idx=fr["frame_idx"], x1=f"{x1:.1f}", y1=f"{y1:.1f}", x2=f"{x2:.1f}",
                          y2=f"{y2:.1f}", score=f"{s:.4f}", label=lab) for x1, y1, x2, y2, s, lab in dets]
            if (i + 1) % 20 == 0 or i + 1 == len(frames):
                el = time.time() - t0
                print(f"  {clip} {i + 1}/{len(frames)}  {el / (i + 1):.2f} s/frame  boxes so far {len(rows)}",
                      flush=True)
        if args.limit:
            print(f"{clip}: smoke test, {len(rows)} boxes on {len(frames)} frames, not saved")
            continue
        tmp = out_dir / f"{clip}.csv.part"
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            w.writeheader()
            w.writerows(rows)
        tmp.replace(out_dir / f"{clip}.csv")
        print(f"{clip}: {len(rows)} boxes on {len(frames)} frames -> {out_dir / (clip + '.csv')}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
