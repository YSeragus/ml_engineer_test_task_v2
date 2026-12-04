"""Step 8: final measurement on the eval clips. Nothing here chooses anything.

    python scripts/evaluate.py                      # the shipped model
    python scripts/evaluate.py --weights weights/vehicle_det_p2.pt --config configs/inference_p2.json --tag p2
                                                    # another model: files get the suffix _<tag>

All settings come from configs/inference.json, fixed on val before the first run
(README, Evaluation setup). Ground truth = data/labels/final/<clip>.csv on the human-reviewed frames only.

Per clip and range band (rules of matching: metrics.py; beyond 400 m ignored):
  detection rate   TP / (TP + FN), at match_iou; also at IoU 0.3
  precision        TP / (TP + FP)
  FP/min           FP * 60 / (N_frames / fps), fps = frame extraction rate of the clip (~5): per minute of video
  FP*60/N_frames   the task's formula as written (equals FP/min only at 1 frame/s)
  TTFD             per ground-truth track: from its first box closer than 400 m to the first reviewed
                   frame where that box track is matched; the track's band is the band of that first box.
                   Not computed if the reviewed frames are more than 1 s apart.
  AP@0.5           over all confidences >= 0.01

Reads  configs/inference.json, data/frames/index.csv, data/labels/final/{reviewed_frames,<clip>}.csv,
       weights/vehicle_det.pt
Writes results/predictions/<clip>.csv   all predictions with score >= 0.01
       results/metrics.csv              one row per clip (or pool) and band
       docs/logs/evaluate.md            the same as tables
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from distance import band_of, distance_m  # noqa: E402
from infer import WEIGHTS, Detector  # noqa: E402
from metrics import at_threshold, average_precision, match_frame, pred_bands  # noqa: E402

BANDS = ("0-200", "200-400")
MAX_GAP_S = 1.0


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def run_clip(det, cfg, clip, index, reviewed, suffix):
    """Per-clip raw material: matches per (band, iou), GT counts, TTFD per band, number of frames."""
    frames = {int(r["frame_idx"]): r for r in index if r["clip"] == clip}
    keys = sorted(int(r["frame_idx"]) for r in reviewed if r["clip"] == clip)
    times = np.array([float(frames[k]["time_s"]) for k in sorted(frames)])
    fps = 1.0 / float(np.median(np.diff(times)))
    gt = defaultdict(list)
    for r in read_csv(ROOT / "data" / "labels" / "final" / f"{clip}.csv"):
        gt[int(r["frame_idx"])].append(([float(r[c]) for c in ("x1", "y1", "x2", "y2")], r["band"], r["track_id"]))

    thr, iou = cfg["conf"], cfg["match_iou"]
    matches, n_gt = defaultdict(list), defaultdict(int)
    first_seen, first_hit, predictions = {}, {}, []
    for k in keys:
        img = cv2.imread(str(ROOT / frames[k]["path"]))
        H, W = img.shape[:2]
        pred = det(img, cfg["mode"])
        predictions += [(k, *p) for p in pred]
        boxes = np.array([g[0] for g in gt[k]]).reshape(-1, 4)
        bands = [g[1] for g in gt[k]]
        pb = pred_bands(pred, W, H)
        for band in BANDS:
            n_gt[band] += bands.count(band)
            for t in (iou, 0.3):
                matches[(band, t)] += match_frame(pred, boxes, bands, pb, band, t)
        # time to first detection: same matching on the predictions above the threshold
        n = int((pred[:, 4] >= thr).sum())
        t_now = float(frames[k]["time_s"])
        for _, b, tid in gt[k]:
            if b in BANDS:
                first_seen.setdefault(tid, (t_now, b))
        for _, tp, g in match_frame(pred[:n], boxes, bands, pb[:n], "0-400", iou):
            if tp:
                first_hit.setdefault(gt[k][g][2], t_now)

    gaps = np.diff([float(frames[k]["time_s"]) for k in keys])
    ttfd = None
    if len(gaps) and gaps.max() <= MAX_GAP_S:
        ttfd = {band: [first_hit[tid] - t0 if tid in first_hit else None
                       for tid, (t0, b) in first_seen.items() if b == band] for band in BANDS}

    out = ROOT / "results" / ("predictions" + suffix)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{clip}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip", "frame_idx", "x1", "y1", "x2", "y2", "score", "dist_m", "band"])
        for k, x1, y1, x2, y2, s in predictions:
            d = distance_m(x2 - x1, y2 - y1, int(frames[k]["width"]), int(frames[k]["height"]))
            w.writerow([clip, k, f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}", f"{s:.4f}", f"{d:.1f}", band_of(d)])
    return dict(matches=matches, n_gt=n_gt, ttfd=ttfd, n_frames=len(keys), seconds=len(keys) / fps)


def row(name, band, parts, cfg):
    """One table row from one or several clips (pooled)."""
    thr, iou = cfg["conf"], cfg["match_iou"]
    n_gt = sum(p["n_gt"][band] for p in parts)
    if not n_gt:
        return None
    m = [x for p in parts for x in p["matches"][(band, iou)]]
    recall, precision, fp = at_threshold(m, n_gt, thr)
    recall03 = at_threshold([x for p in parts for x in p["matches"][(band, 0.3)]], n_gt, thr)[0]
    r = dict(clip=name, band=band, frames=sum(p["n_frames"] for p in parts), gt=n_gt,
             detection_rate=round(recall, 3), precision=round(precision, 3), fp=fp,
             fp_per_min=round(fp * 60 / sum(p["seconds"] for p in parts), 1),
             fp_x60_per_frames=round(fp * 60 / sum(p["n_frames"] for p in parts), 1),
             ttfd_mean_s="", ttfd_median_s="", tracks_found="", tracks="",
             ap50=round(average_precision(m, n_gt), 3), detection_rate_iou03=round(recall03, 3))
    with_t = [p for p in parts if p["ttfd"] is not None]
    if with_t:  # only the clips whose reviewed frames are dense enough
        v = [x for p in with_t for x in p["ttfd"][band]]
        found = [x for x in v if x is not None]
        r.update(tracks=len(v), tracks_found=len(found))
        if found:
            r.update(ttfd_mean_s=round(float(np.mean(found)), 2), ttfd_median_s=round(float(np.median(found)), 2))
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=str(WEIGHTS), help=".pt or .onnx")
    ap.add_argument("--config", default="configs/inference.json")
    ap.add_argument("--tag", default="", help="suffix of the output files")
    a = ap.parse_args()
    suffix = "_" + a.tag if a.tag else ""
    cfg = json.loads((ROOT / a.config).read_text())
    index = read_csv(ROOT / "data" / "frames" / "index.csv")
    reviewed = read_csv(ROOT / "data" / "labels" / "final" / "reviewed_frames.csv")
    clips = sorted({r["clip"] for r in index if r["role"] == "eval"})
    det = Detector(a.weights, nms_iou=cfg["nms_iou"])
    if det.onnx:  # parameters are counted on the .pt the file was exported from
        size = f"{Path(a.weights).name} (onnxruntime, CPU)"
    else:
        n_par = sum(p.numel() for p in det.model.model.parameters())
        assert n_par < 500_000
        size = f"{Path(a.weights).name}, {n_par} parameters"
    res = {c: run_clip(det, cfg, c, index, reviewed, suffix) for c in clips}

    rows = [row(c, b, [res[c]], cfg) for b in BANDS for c in clips]
    rows.append(row("eval_far + eval_far_oblique", "200-400", [res["eval_far"], res["eval_far_oblique"]], cfg))
    rows = [r for r in rows if r]
    with open(ROOT / "results" / f"metrics{suffix}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    log = ["# Final measurement on the eval clips", "",
           f"Detector: {size}, mode {cfg['mode']}, confidence {cfg['conf']}, IoU {cfg['match_iou']}; "
           f"all fixed on val ({a.config}). "
           "Ground truth: human-reviewed frames.", ""]
    for band in BANDS:
        log += [f"## {band} m", "",
                "| clip | frames | GT boxes | detection rate | precision | FP*60/N_frames | FP/min | TTFD mean / median, s | "
                "tracks found | AP@0.5 | detection rate IoU 0.3 |", "|" + "---|" * 11]
        for r in (r for r in rows if r["band"] == band):
            ttfd = f"{r['ttfd_mean_s']} / {r['ttfd_median_s']}" if r["ttfd_mean_s"] != "" else "n/a"
            tracks = f"{r['tracks_found']} / {r['tracks']}" if r["tracks"] != "" else "n/a"
            log.append(f"| {r['clip']} | {r['frames']} | {r['gt']} | {r['detection_rate']:.2f} | {r['precision']:.2f} | "
                       f"{r['fp_x60_per_frames']} | {r['fp_per_min']} | {ttfd} | {tracks} | {r['ap50']:.2f} | {r['detection_rate_iou03']:.2f} |")
        log.append("")
    log.append("Pooled row: TTFD and tracks come from eval_far_oblique only (eval_far frames are 4 s apart).")
    (ROOT / "docs" / "logs" / f"evaluate{suffix}.md").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
