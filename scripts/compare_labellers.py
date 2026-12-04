"""Side experiment: is OWLv2 the right auto-labeller? Compare it with OWLv2-large, LLMDet, Grounding DINO
and YOLO-World.

    python scripts/compare_labellers.py [--frames-per-clip 3] [--models owlv2 owlv2_large llmdet ...]

Not part of the pipeline: writes nothing to data/. Output:
  docs/logs/compare_labellers.md            table per model x clip x threshold
  runs/compare/frames/<clip>_<k>.jpg        same crop of a frame, one panel per model
  runs/compare/extra_<model>.jpg            gallery: boxes the model finds that the current labels lack
  runs/compare/missed_<model>.jpg           gallery: confirmed labels the model misses

Fairness: every model runs through the same tiler (OwlLabeller.__call__ from autolabel.py: tile =
long side / 4, 20 % overlap, + full-frame pass, NMS), on the same frames, prompts car/truck/bus/
motorcycle. Only the per-crop model call differs.

Reference = current labels, data/labels/tracked/<clip>.csv. It was built mostly from OWLv2, so it
favours OWLv2: "recall" is measured only against boxes of confirmed tracks (no review flag: long
tracks with two-model agreement or a high score), and boxes a challenger finds outside the labels
("extra") are put into a gallery to be judged by eye: real missed vehicle, or junk.
Matching: one-to-one Hungarian, IoU >= 0.3 (box styles differ between models; 0.5 would punish
looser boxes on 15 px cars).
Eval clips are used here to choose the labeller, not the detector: this is a labelling decision
(rule 1 is about the shipped model), and the README says so.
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
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from autolabel import OwlLabeller  # noqa: E402
from merge_labels import iou_matrix  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "compare"
NAMES = ["car", "truck", "bus", "motorcycle"]


class OwlLargeLabeller(OwlLabeller):
    """OWLv2 large (ViT-L/14, 1008 px input): same queries and tiler as the base model."""

    def __init__(self, conf, overlap=0.2, tiles_per_side=4):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        name = "google/owlv2-large-patch14-ensemble"
        self.proc = Owlv2Processor.from_pretrained(name)
        self.model = Owlv2ForObjectDetection.from_pretrained(name, torch_dtype=torch.float16).cuda().eval()
        self.conf, self.batch, self.overlap, self.k = conf, 2, overlap, tiles_per_side


class GDinoLabeller(OwlLabeller):
    """Grounding DINO through the same tiler. Prompt "car. truck. bus. motorcycle."."""

    def __init__(self, repo, conf, overlap=0.2, tiles_per_side=4, half=False, short_edge=None):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(repo)
        self.half = half  # fp16 weights: LLMDet-large (Swin-L) does not fit 4 GB in fp32
        # optional smaller model input (default processor: shortest edge 800); used with smaller tiles
        self.size = dict(shortest_edge=short_edge, longest_edge=int(short_edge * 1333 / 800)) if short_edge else None
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            repo, dtype=torch.float16 if half else torch.float32).cuda().eval()
        self.conf, self.batch, self.overlap, self.k = conf, 1, overlap, tiles_per_side
        self.NAMES = NAMES
        self.text = ". ".join(NAMES) + "."

    @torch.inference_mode()
    def _run(self, crops):
        out = []
        for c in crops:
            kw = dict(size=self.size) if self.size else {}
            inp = self.proc(images=c, text=self.text, return_tensors="pt", **kw).to("cuda")
            if self.half:
                inp["pixel_values"] = inp["pixel_values"].half()
            with torch.autocast("cuda", dtype=torch.float16):
                res = self.model(**inp)
            d = self.proc.post_process_grounded_object_detection(
                res, inp["input_ids"], threshold=self.conf, text_threshold=0.2, target_sizes=[c.shape[:2]])[0]
            labels = d.get("text_labels", d.get("labels"))
            cls = [next((i for i, n in enumerate(NAMES) if n in str(t)), 0) for t in labels]
            b = d["boxes"].float().cpu().numpy().reshape(-1, 4)
            s = d["scores"].float().cpu().numpy().reshape(-1, 1)
            out.append(np.hstack([b, s, np.array(cls, np.float32).reshape(-1, 1)]))
        return out


class YoloWorldLabeller(OwlLabeller):
    """YOLO-World v2 (x) through the same tiler; every crop is resized to 960 (like OWLv2's input)."""

    def __init__(self, weights, conf, overlap=0.2, tiles_per_side=4):
        from ultralytics import YOLOWorld
        self.model = YOLOWorld(weights)
        self.model.set_classes(NAMES)
        self.conf, self.batch, self.overlap, self.k = conf, 4, overlap, tiles_per_side
        self.NAMES = NAMES

    def _run(self, crops):
        out = []
        for i in range(0, len(crops), self.batch):
            res = self.model.predict([c[:, :, ::-1] for c in crops[i:i + self.batch]], imgsz=960, conf=self.conf,
                                     half=True, verbose=False, max_det=1000)
            for r in res:
                b = r.boxes
                out.append(np.hstack([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None],
                                      b.cls.cpu().numpy()[:, None]]).astype(np.float32))
        return out


def make(name, conf):
    if name == "owlv2":
        return OwlLabeller(conf, 4, 0.2, 4)
    if name == "gdino_base":
        return GDinoLabeller("IDEA-Research/grounding-dino-base", conf)
    if name == "gdino_tiny":
        return GDinoLabeller("IDEA-Research/grounding-dino-tiny", conf)
    if name == "owlv2_large":
        return OwlLargeLabeller(conf)
    if name == "llmdet":  # Grounding-DINO-family (MM-Grounding-DINO architecture), LLM-supervised training
        # does not fit 4 GB at the default 800 px input even in fp16 (peak: 480 px 2.0 GB, 640 px 3.05 GB,
        # 800 px OOM; the non-square full-frame pass is larger still): tiles of 1/8 of the long side
        # (480 px on 4K, native resolution kept; 240 px on 1080p, upscaled 2x like OWLv2) fed at 480 px
        return GDinoLabeller("iSEE-Laboratory/llmdet_large", conf, half=True, tiles_per_side=8, short_edge=480)
    if name == "yoloworld":
        return YoloWorldLabeller(str(ROOT / "yolov8x-worldv2.pt"), conf)
    raise ValueError(name)


def match(a, b, thr=0.3):
    iou = iou_matrix(a, b)
    if not iou.size:
        return []
    r, c = linear_sum_assignment(-iou)
    return [(i, j) for i, j in zip(r, c) if iou[i, j] >= thr]


def crop_tile(img, box, size=96, color=(0, 255, 255)):
    x1, y1, x2, y2 = box
    cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1, 12)
    M = np.float32([[size / (2 * half), 0, -(cx - half) * size / (2 * half)],
                    [0, size / (2 * half), -(cy - half) * size / (2 * half)]])
    t = cv2.warpAffine(img, M, (size, size))
    s = size / (2 * half)
    cv2.rectangle(t, (int((x1 - cx + half) * s), int((y1 - cy + half) * s)),
                  (int((x2 - cx + half) * s), int((y2 - cy + half) * s)), color, 1)
    return t


def gallery(tiles, path, cols=12):
    if not tiles:
        return
    rows = [np.hstack(tiles[i:i + cols] + [np.zeros_like(tiles[0])] * (cols - len(tiles[i:i + cols])))
            for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(path), np.vstack(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*",
                    default=["owlv2", "owlv2_large", "llmdet", "gdino_base", "gdino_tiny", "yoloworld"])
    ap.add_argument("--frames-per-clip", type=int, default=3)
    ap.add_argument("--low", type=float, default=0.05, help="run threshold; higher ones are applied afterwards")
    ap.add_argument("--gallery-thr", type=float, nargs="*", default=None,
                    help="per-model threshold for the galleries (same order as --models); default: middle of sweep")
    a = ap.parse_args()

    with open(ROOT / "data" / "frames" / "index.csv", newline="") as f:
        index = list(csv.DictReader(f))
    by_clip = defaultdict(list)
    for r in index:
        by_clip[r["clip"]].append(r)
    frames = []
    for clip, rs in by_clip.items():
        rs.sort(key=lambda r: int(r["frame_idx"]))
        n = a.frames_per_clip
        frames += [rs[int(len(rs) * (i + 1) / (n + 1))] for i in range(n)]

    ref = defaultdict(lambda: (np.zeros((0, 4)), np.zeros(0, bool)))
    for clip in by_clip:
        rows = defaultdict(list)
        with open(ROOT / "data" / "labels" / "tracked" / f"{clip}.csv", newline="") as f:
            for r in csv.DictReader(f):
                rows[int(r["frame_idx"])].append(r)
        for k, rs in rows.items():
            ref[(clip, k)] = (np.array([[float(r[c]) for c in ("x1", "y1", "x2", "y2")] for r in rs]),
                              np.array([not r["flags"] for r in rs]))

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "frames").mkdir(exist_ok=True)
    dets, speed = {}, {}
    for name in a.models:
        lab = make(name, a.low)
        torch.cuda.reset_peak_memory_stats()
        t0, n = time.time(), 0
        for fr in frames:
            img = cv2.imread(str(ROOT / fr["path"]))
            d = lab(np.ascontiguousarray(img[:, :, ::-1]))
            dets[(name, fr["clip"], int(fr["frame_idx"]))] = np.array([x[:5] for x in d], dtype=float).reshape(-1, 5)
            n += 1
        speed[name] = ((time.time() - t0) / n, torch.cuda.max_memory_allocated() / 2 ** 30)
        print(f"{name}: {speed[name][0]:.1f} s/frame, peak {speed[name][1]:.2f} GB", flush=True)
        del lab
        torch.cuda.empty_cache()

    sweeps = {"owlv2": [0.2, 0.3, 0.4], "owlv2_large": [0.2, 0.3, 0.4], "llmdet": [0.2, 0.3, 0.4], "gdino_base": [0.2, 0.3, 0.4], "gdino_tiny": [0.2, 0.3, 0.4],
              "yoloworld": [0.05, 0.1, 0.2]}
    lines = ["# Auto-labeller comparison (side experiment)", "",
             f"{a.frames_per_clip} frames per clip, same tiler for all models, IoU >= 0.3 one-to-one.",
             "recall = share of confirmed reference boxes found; extra = boxes not matching any reference box "
             "(real misses of the reference or junk: see galleries).", "",
             "| model | s/frame | peak GPU GB |", "|---|---|---|"]
    lines += [f"| {m} | {s:.1f} | {g:.2f} |" for m, (s, g) in speed.items()]
    clips = list(by_clip)
    lines += ["", "| model | thr | " + " | ".join(f"{c} recall / extra" for c in clips) + " | all recall / extra |",
              "|" + "---|" * (len(clips) + 3)]
    for name in a.models:
        for thr in sweeps[name]:
            cells, R, E, T = [], 0, 0, 0
            for clip in clips:
                r_n = e_n = t_n = 0
                for fr in (f for f in frames if f["clip"] == clip):
                    k = int(fr["frame_idx"])
                    d = dets[(name, clip, k)]
                    d = d[d[:, 4] >= thr][:, :4]
                    rb, conf = ref[(clip, k)]
                    m = match(rb, d)
                    mi = {i for i, _ in m}
                    r_n += sum(1 for i in mi if conf[i])
                    t_n += int(conf.sum())
                    e_n += len(d) - len(m)
                cells.append(f"{r_n / max(t_n, 1):.2f} / {e_n}")
                R, E, T = R + r_n, E + e_n, T + t_n
            lines.append(f"| {name} | {thr} | " + " | ".join(cells) + f" | {R / max(T, 1):.2f} / {E} |")
            print(lines[-1], flush=True)

    # galleries at one threshold per model, and side-by-side crops of every frame
    gthr = dict(zip(a.models, a.gallery_thr)) if a.gallery_thr else {m: sweeps[m][1] for m in a.models}
    colors = {"owlv2": (255, 160, 0), "owlv2_large": (255, 255, 255), "llmdet": (0, 0, 255), "gdino_base": (0, 200, 0), "gdino_tiny": (0, 255, 255), "yoloworld": (255, 0, 255)}
    extra, missed = defaultdict(list), defaultdict(list)
    rng = np.random.default_rng(0)
    for fr in frames:
        clip, k = fr["clip"], int(fr["frame_idx"])
        img = cv2.imread(str(ROOT / fr["path"]))
        H, W = img.shape[:2]
        x0, y0, cw, ch = W // 4, H // 4, W // 2, H // 2
        panels = []
        rb, conf = ref[(clip, k)]
        for name in a.models:
            d = dets[(name, clip, k)]
            d = d[d[:, 4] >= gthr[name]][:, :4]
            p = img[y0:y0 + ch, x0:x0 + cw].copy()
            for b in d:
                cv2.rectangle(p, (int(b[0] - x0), int(b[1] - y0)), (int(b[2] - x0), int(b[3] - y0)), colors[name], 2)
            s = 640 / max(p.shape[:2])
            p = cv2.resize(p, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            cv2.putText(p, f"{name} >= {gthr[name]}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            panels.append(p)
            m = match(rb, d)
            mi, mj = {i for i, _ in m}, {j for _, j in m}
            extra[name] += [crop_tile(img, d[j], color=colors[name]) for j in range(len(d)) if j not in mj]
            missed[name] += [crop_tile(img, rb[i]) for i in range(len(rb)) if conf[i] and i not in mi]
        cv2.imwrite(str(OUT / "frames" / f"{clip}_{k:06d}.jpg"), np.hstack(panels))
    for name in a.models:
        for tag, tiles in (("extra", extra[name]), ("missed", missed[name])):
            idx = rng.permutation(len(tiles))[:96]
            gallery([tiles[i] for i in sorted(idx)], OUT / f"{tag}_{name}.jpg")
        lines.append(f"\n{name} @ {gthr[name]}: extra {len(extra[name])}, missed confirmed {len(missed[name])} "
                     f"(galleries show a random 96)")
    (ROOT / "docs" / "logs" / "compare_labellers.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
