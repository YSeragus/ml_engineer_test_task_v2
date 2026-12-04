"""Step 3 (end): merge the two raw auto-labels into one candidate label set per clip.

    python scripts/merge_labels.py [--clips ...] [--vis 4]

Reads  data/labels/raw/{owlv2,yolo}/<clip>.csv   (never modified)
Writes data/labels/merged/<clip>.csv             one row per kept box, with provenance
       docs/logs/merge_labels.md                 per-clip counts
       runs/labeling/merge_vis/*.jpg             a few frames per clip (with --vis)

Rules, in order:
 1. Per-model operating threshold: OWLv2 >= --owl-conf, YOLO >= --yolo-conf. Below that a box only
    survives if the other model has a matching box (step 3): agreement of two different models
    is stronger evidence than one model's score.
 2. Shape: aspect (long/short side) <= --max-aspect. Kills long thin strips (lane markings,
    road edges) and the "row of cars" boxes OWLv2 puts on a lane.
 3. Match OWLv2 and YOLO boxes in each frame one-to-one (Hungarian on IoU, IoU >= --match-iou).
    Matched -> source "both", box = score-weighted mean of the two (a two-box WBF).
    Unmatched -> source "owlv2" or "yolo", kept only if above its own operating threshold.
 4. Size plausibility per clip, on the box size alone (every box read as a car; the per-box class is
    still noisy here and is settled by the track vote in step 4a): from the reliable boxes (source "both"; or OWLv2 >= 0.4 when a
    clip has fewer than 30 of those, e.g. nadir clips where YOLO is blind) take the 1st..99th
    percentile of the implied distance and widen it by --size-slack on both ends. Boxes whose
    distance falls outside are dropped as too big (region boxes) or too small (noise).
    This only removes boxes that are geometrically impossible for this clip; it is computed from
    the labels, not from any detector result.
 5. Group boxes: a box holding the centres of >= 2 smaller kept boxes is dropped (parking lot,
    queue of cars), see drop_group_boxes.

Every kept row carries source, both scores and the distance/band, so the review step (step 4)
can decide what to look at by hand: single-model boxes, scores near the threshold, outliers.
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from distance import TO_CLASS, band_of, distance_m  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "labels" / "raw"
OUT = ROOT / "data" / "labels" / "merged"
COLS = ["clip", "frame_idx", "x1", "y1", "x2", "y2", "label", "source", "score_owl", "score_yolo", "dist_m", "band"]
RAW_NAMES = ["car", "truck", "bus", "motorcycle"]  # names in the raw files; written out as TO_CLASS (bus -> truck)


def read_raw(model, clip):
    p = RAW / model / f"{clip}.csv"
    by_frame = defaultdict(list)
    if not p.exists():
        print(f"  warning: {p} missing, treating {model} as empty for {clip}")
        return by_frame
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            by_frame[int(r["frame_idx"])].append(
                [float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]), float(r["score"]),
                 RAW_NAMES.index(r["label"])])
    return {k: np.array(v, dtype=np.float64) for k, v in by_frame.items()}


def iou_matrix(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def aspect(b):
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    return np.maximum(w, h) / np.maximum(np.minimum(w, h), 1e-6)


def merge_frame(owl, yolo, a):
    """Returns list of (box[4], source, s_owl, s_yolo, label) before the size filter.
    Sub-class of a matched pair comes from YOLO (a closed-set COCO classifier separates car/truck/
    motorcycle better than OWLv2's argmax over text queries)."""
    low = 0.1  # raw files were written at 0.1; a matched box may be anything above that
    owl = owl[aspect(owl) <= a.max_aspect] if len(owl) else np.zeros((0, 6))
    yolo = yolo[aspect(yolo) <= a.max_aspect] if len(yolo) else np.zeros((0, 6))
    owl, yolo = owl[owl[:, 4] >= low], yolo[yolo[:, 4] >= low]
    out, mo, my = [], set(), set()
    iou = iou_matrix(owl[:, :4], yolo[:, :4])
    if iou.size:
        r, c = linear_sum_assignment(-iou)
        for i, j in zip(r, c):
            if iou[i, j] >= a.match_iou:
                w1, w2 = owl[i, 4], yolo[j, 4]
                box = (owl[i, :4] * w1 + yolo[j, :4] * w2) / (w1 + w2)
                out.append((box, "both", owl[i, 4], yolo[j, 4], TO_CLASS[RAW_NAMES[int(yolo[j, 5])]]))
                mo.add(i); my.add(j)
    for i in range(len(owl)):
        if i not in mo and owl[i, 4] >= a.owl_conf:
            out.append((owl[i, :4], "owlv2", owl[i, 4], np.nan, TO_CLASS[RAW_NAMES[int(owl[i, 5])]]))
    for j in range(len(yolo)):
        if j not in my and yolo[j, 4] >= a.yolo_conf:
            out.append((yolo[j, :4], "yolo", np.nan, yolo[j, 4], TO_CLASS[RAW_NAMES[int(yolo[j, 5])]]))
    return out


def drop_group_boxes(cands):
    """Rule 5: a box that holds the centres of >= 2 smaller kept boxes (each < half its area) is a
    "group of cars" box (a parking lot, a queue), not a vehicle. Returns (kept, n_dropped)."""
    by_frame = defaultdict(list)
    for c in cands:
        by_frame[c[0]].append(c)
    kept, dropped = [], 0
    for k, cs in by_frame.items():
        b = np.array([c[1] for c in cs]).reshape(-1, 4)
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
        for i, c in enumerate(cs):
            inside = ((cx >= b[i, 0]) & (cx <= b[i, 2]) & (cy >= b[i, 1]) & (cy <= b[i, 3])
                      & (area < 0.5 * area[i]))
            if inside.sum() >= 2:
                dropped += 1
            else:
                kept.append(c)
    kept.sort(key=lambda c: c[0])
    return kept, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--owl-conf", type=float, default=0.3)
    ap.add_argument("--yolo-conf", type=float, default=0.35)
    ap.add_argument("--match-iou", type=float, default=0.4)
    ap.add_argument("--max-aspect", type=float, default=4.5)
    ap.add_argument("--size-slack", type=float, default=1.5)
    ap.add_argument("--vis", type=int, default=0, help="frames per clip to draw into runs/labeling/merge_vis")
    a = ap.parse_args()

    with open(ROOT / "data" / "frames" / "index.csv", newline="") as f:
        index = [r for r in csv.DictReader(f) if not a.clips or r["clip"] in a.clips]
    frames = defaultdict(list)
    for r in index:
        frames[r["clip"]].append(r)

    OUT.mkdir(parents=True, exist_ok=True)
    log = [f"# Merge of raw auto-labels (owl>={a.owl_conf}, yolo>={a.yolo_conf}, match IoU>={a.match_iou}, "
           f"aspect<={a.max_aspect}, size slack x{a.size_slack})", "",
           "| clip | frames | raw owl>=thr | raw yolo>=thr | both | owl only | yolo only | size-dropped | group-dropped "
           "| kept | kept/frame | size range, m as car | 0-200 | 200-400 | >400 |",
           "|" + "---|" * 15]
    for clip, frs in frames.items():
        W, H = int(frs[0]["width"]), int(frs[0]["height"])
        owl, yolo = read_raw("owlv2", clip), read_raw("yolo", clip)
        cand = []  # (frame_idx, box, src, so, sy, d as a car (size filter), label)
        for fr in frs:
            k = int(fr["frame_idx"])
            for box, src, so, sy, lab in merge_frame(owl.get(k, np.zeros((0, 6))), yolo.get(k, np.zeros((0, 6))), a):
                cand.append((k, box, src, so, sy, distance_m(box[2] - box[0], box[3] - box[1], W, H), lab))

        ref = [c[5] for c in cand if c[2] == "both"]
        ref_name = "both"
        if len(ref) < 30:
            ref = [c[5] for c in cand if c[2] != "yolo" and c[3] >= 0.4]
            ref_name = "owl>=0.4"
        if len(ref) >= 5:
            dmin, dmax = np.percentile(ref, 1) / a.size_slack, np.percentile(ref, 99) * a.size_slack
        else:
            dmin, dmax = 0.0, np.inf
        sized = [c for c in cand if dmin <= c[5] <= dmax]
        kept, n_group = drop_group_boxes(sized)

        with open(OUT / f"{clip}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLS)
            for k, b, src, so, sy, _, lab in kept:
                d = distance_m(b[2] - b[0], b[3] - b[1], W, H, lab)
                w.writerow([clip, k, *(f"{v:.1f}" for v in b), lab, src,
                            "" if np.isnan(so) else f"{so:.4f}", "" if np.isnan(sy) else f"{sy:.4f}",
                            f"{d:.1f}", band_of(d)])

        n_owl = sum(int((v[:, 4] >= a.owl_conf).sum()) for v in owl.values())
        n_yolo = sum(int((v[:, 4] >= a.yolo_conf).sum()) for v in yolo.values())
        src_n = {s: sum(1 for c in kept if c[2] == s) for s in ("both", "owlv2", "yolo")}
        bands = [band_of(distance_m(c[1][2] - c[1][0], c[1][3] - c[1][1], W, H, c[6])) for c in kept]
        log.append(f"| {clip} | {len(frs)} | {n_owl} | {n_yolo} | {src_n['both']} | {src_n['owlv2']} | "
                   f"{src_n['yolo']} | {len(cand) - len(sized)} | {n_group} | {len(kept)} | {len(kept) / len(frs):.1f} | "
                   f"{dmin:.0f}-{dmax:.0f} ({ref_name}) | {bands.count('0-200')} | {bands.count('200-400')} | "
                   f"{bands.count('>400')} |")
        print(log[-1], flush=True)

        if a.vis:
            vis_dir = ROOT / "runs" / "labeling" / "merge_vis"
            vis_dir.mkdir(parents=True, exist_ok=True)
            color = {"both": (0, 220, 0), "owlv2": (255, 160, 0), "yolo": (0, 140, 255)}
            for fr in [frs[i] for i in np.linspace(0, len(frs) - 1, a.vis).astype(int)]:
                k = int(fr["frame_idx"])
                img = cv2.imread(str(ROOT / fr["path"]))
                for kk, b, src, so, sy, d, lab in kept:
                    if kk == k:
                        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), color[src], 2)
                s = 1920 / max(W, H)
                cv2.imwrite(str(vis_dir / f"{clip}_f{k:06d}.jpg"), cv2.resize(img, None, fx=s, fy=s))

    log += ["", "Colours in runs/labeling/merge_vis: green = both models, blue = OWLv2 only, orange = YOLO only."]
    (ROOT / "docs" / "logs" / "merge_labels.md").write_text("\n".join(log) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
