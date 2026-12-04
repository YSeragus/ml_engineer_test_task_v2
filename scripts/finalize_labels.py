"""Step 4c: final labels and the correction counts of rule 2.

    python scripts/finalize_labels.py [--clips ...]

Reads  data/labels/merged/<clip>.csv                 model output (step 3: OWLv2 + YOLO11x merged)
       data/labels/tracked/<clip>.csv                after automatic tracker cleaning (step 4a)
       data/labels/review/labelstudio/boxes.csv      human review in Label Studio (scripts/labelstudio.py pull)
       data/labels/review/labelstudio/reviewed_frames.csv
       data/labels/review/<clip>_edits.jsonl         old OpenCV review log, applied to train clips if present
Writes data/labels/final/<clip>.csv                  final labels
       data/labels/final/reviewed_frames.csv         eval frames with human-checked ground truth
       docs/logs/label_corrections.md                counts per clip and stage, and the train audit

Eval clips (role "eval"): the ground truth is the Label Studio result on the reviewed frames only;
frames nobody reviewed are left out (metrics are computed on reviewed frames). Track ids: a kept
model region is called "t<track_id>"; boxes drawn by hand are chained into tracks across consecutive
reviewed frames (nearest centre within 1.5 long sides, same class family) so that time to first
detection works for them too.
Train clips: the automatic labels (tracked, plus the old edit log if any) for every frame. The
Label Studio "train_audit" frames are not written into the training labels: they measure how wrong
the automatic training labels are (audit), reported separately.

Counts (one-to-one IoU matching per frame, Hungarian): IoU >= 0.9 unchanged, 0.5..0.9 fixed,
unmatched "after" = added, unmatched "before" = removed; matched pairs with another class = relabelled.
  automatic   merged -> tracked
  manual      tracked -> final (human review)
  total       merged -> final
Nobody types these numbers: they come from comparing model output with the reviewed labels.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from distance import band_of, distance_m  # noqa: E402
from merge_labels import iou_matrix  # noqa: E402
from review_labels import apply, load_base  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "data" / "labels"
COLS = ["clip", "frame_idx", "x1", "y1", "x2", "y2", "label", "track_id", "status", "dist_m", "band"]
NAMES = ["model", "ar", "aa", "af", "arl", "md", "ma", "mf", "rl", "acc", "final", "tr", "ta", "tf", "trl"]


def read_boxes(path):
    """frame_idx -> (boxes Nx4, labels N)"""
    by = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            by[int(r["frame_idx"])].append(([float(r[c]) for c in ("x1", "y1", "x2", "y2")], r["label"]))
    return {k: (np.array([b for b, _ in v]), [l for _, l in v]) for k, v in by.items()}


def diff(before, after, frames):
    """Box changes by IoU matching; "relabelled" = matched pairs whose class differs (counted on its own,
    a relabelled box is also unchanged or fixed)."""
    n = dict(unchanged=0, fixed=0, added=0, removed=0, relabelled=0)
    empty = (np.zeros((0, 4)), [])
    for k in frames:
        (a, la), (b, lb) = before.get(k, empty), after.get(k, empty)
        iou = iou_matrix(a, b)
        matched = []
        if iou.size:
            r, c = linear_sum_assignment(-iou)
            matched = [(i, j) for i, j in zip(r, c) if iou[i, j] >= 0.5]
        for i, j in matched:
            n["unchanged" if iou[i, j] >= 0.9 else "fixed"] += 1
            n["relabelled"] += la[i] != lb[j]
        n["removed"] += len(a) - len(matched)
        n["added"] += len(b) - len(matched)
    return n


LS = LAB / "review" / "labelstudio"


def load_ls():
    """Label Studio review: {clip: {frame_idx: [rows]}}, {clip: set(frame_idx)} (empty if not pulled)."""
    boxes, frames = defaultdict(lambda: defaultdict(list)), defaultdict(set)
    if (LS / "reviewed_frames.csv").exists():
        with open(LS / "reviewed_frames.csv", newline="") as f:
            for r in csv.DictReader(f):
                frames[(r["set"], r["clip"])].add(int(r["frame_idx"]))
        with open(LS / "boxes.csv", newline="") as f:
            for r in csv.DictReader(f):
                boxes[(r["set"], r["clip"])][int(r["frame_idx"])].append(r)
    return boxes, frames


def chain_manual(frames_boxes, keys):
    """Give hand-drawn boxes track ids. A hand-drawn box continues the nearest box of the previous
    reviewed frame whose track does not go on in this frame - a model track that the model lost (e.g.
    a truck whose roof starts to glare) or an earlier hand-drawn box - if the centres are within 1.5
    long sides; otherwise it starts a new track "m<n>". Returns {(frame_idx, row index): track id}."""
    def geom(r):
        b = np.array([float(r[c]) for c in ("x1", "y1", "x2", "y2")])
        return (b[:2] + b[2:]) / 2, max(b[2] - b[0], b[3] - b[1])

    ids, prev, n = {}, [], 0
    for k in keys:
        rows = frames_boxes.get(k, [])
        here = {r["region_id"][1:] for r in rows if r["region_id"].startswith("t")}
        free = [p for p in prev if p[0] not in here]
        cur = [(r["region_id"][1:], *geom(r)) for r in rows if r["region_id"].startswith("t")]
        for i, r in enumerate(rows):
            if r["region_id"].startswith("t"):
                continue
            c, L = geom(r)
            best = min(free, key=lambda p: np.linalg.norm(p[1] - c), default=None)
            if best is not None and np.linalg.norm(best[1] - c) <= 1.5 * max(L, best[2]):
                tid = best[0]
                free.remove(best)
            else:
                n += 1
                tid = f"m{n}"
            ids[(k, i)] = tid
            cur.append((tid, c, L))
        prev = cur
    return ids


def to_boxes(rows_by_frame):
    return {k: (np.array([[float(r[c]) for c in ("x1", "y1", "x2", "y2")] for r in v]).reshape(-1, 4),
                [r["label"] for r in v]) for k, v in rows_by_frame.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*")
    a = ap.parse_args()
    with open(ROOT / "data" / "frames" / "index.csv", newline="") as f:
        index = [r for r in csv.DictReader(f) if not a.clips or r["clip"] in a.clips]
    clips = defaultdict(list)
    for r in index:
        clips[r["clip"]].append(r)
    (LAB / "final").mkdir(parents=True, exist_ok=True)
    ls_boxes, ls_frames = load_ls()

    def cols(d):
        return f"{d['removed']} | {d['added']} | {d['fixed']} | {d['relabelled']}"

    head = ["# Label corrections (rule 2)", "",
            "Model output = step 3 merge of OWLv2 + YOLO11x. Automatic = tracker cleaning (step 4a). "
            "Manual = human review in Label Studio. Counted by one-to-one IoU matching per frame "
            "(IoU >= 0.9 unchanged, 0.5-0.9 fixed, unmatched = added / removed; relabelled = class changed).",
            "Eval clips: only the frames a human reviewed (they are the ground truth). Train clips: all frames, "
            "automatic stage only (training labels are not hand-corrected; see the audit below).", "",
            "| clip | frames | model output | auto removed / added / fixed / relabelled | manual removed / added / "
            "fixed / relabelled | final | total removed / added / fixed / relabelled |",
            "|---|---|---|---|---|---|---|"]
    audit = ["", "## Train label audit (Label Studio, random frames; the training labels are not changed)", "",
             "| clip | frames | automatic labels | wrong boxes (removed) | missed vehicles (added) | fixed | relabelled "
             "| reviewed |", "|---|---|---|---|---|---|---|---|"]
    tot, atot = defaultdict(int), defaultdict(int)
    reviewed_rows = []
    for clip, frs in clips.items():
        role = frs[0]["role"]
        keys_all = sorted(int(r["frame_idx"]) for r in frs)
        W, H = int(frs[0]["width"]), int(frs[0]["height"])
        merged = read_boxes(LAB / "merged" / f"{clip}.csv")
        tracked = read_boxes(LAB / "tracked" / f"{clip}.csv")
        trk_rows = defaultdict(dict)
        with open(LAB / "tracked" / f"{clip}.csv", newline="") as f:
            for r in csv.DictReader(f):
                trk_rows[int(r["frame_idx"])][str(r["track_id"])] = r

        rows = []
        rev = sorted(ls_frames.get((clip, clip), set()))
        if role == "eval":
            keys = rev
            fb = ls_boxes.get((clip, clip), {})
            man = chain_manual(fb, keys)
            for k in keys:
                for i, r in enumerate(fb.get(k, [])):
                    b = [float(r[c]) for c in ("x1", "y1", "x2", "y2")]
                    if r["region_id"].startswith("t"):
                        tid = r["region_id"][1:]
                        t = trk_rows[k].get(tid)
                        same = t is not None and all(abs(float(t[c]) - v) < 1.0 for c, v in zip(("x1", "y1", "x2", "y2"), b))
                        status = (t["status"] if same else "manual_fix") if t is not None else "manual_fix"
                    else:
                        tid, status = man[(k, i)], "manual"
                    d = distance_m(b[2] - b[0], b[3] - b[1], W, H, r["label"])
                    rows.append(dict(clip=clip, frame_idx=k, x1=f"{b[0]:.1f}", y1=f"{b[1]:.1f}", x2=f"{b[2]:.1f}",
                                     y2=f"{b[3]:.1f}", label=r["label"], track_id=tid, status=status,
                                     dist_m=f"{d:.1f}", band=band_of(d)))
            t_of = {int(r["frame_idx"]): float(r["time_s"]) for r in frs}
            reviewed_rows += [dict(clip=clip, frame_idx=k, time_s=t_of[k]) for k in keys]
        else:
            keys = keys_all
            base = load_base(clip)
            state, ok = {k: dict(base.get(k, {})) for k in keys}, set()
            log = LAB / "review" / f"{clip}_edits.jsonl"
            for op in ([json.loads(l) for l in open(log)] if log.exists() else []):
                apply(state, ok, op)
            for k in keys:
                for bid, b in state[k].items():
                    x1, y1, x2, y2 = b["box"]
                    d = distance_m(x2 - x1, y2 - y1, W, H, b["label"])
                    rows.append(dict(clip=clip, frame_idx=k, x1=f"{x1:.1f}", y1=f"{y1:.1f}", x2=f"{x2:.1f}",
                                     y2=f"{y2:.1f}", label=b["label"], track_id=bid, status=b["status"],
                                     dist_m=f"{d:.1f}", band=band_of(d)))
            ak = sorted(ls_frames.get(("train_audit", clip), set()))
            if ak:
                aud = diff(tracked, to_boxes(ls_boxes[("train_audit", clip)]), ak)
                n_auto = sum(len(tracked[k][1]) for k in ak if k in tracked)
                audit.append(f"| {clip} | {len(ak)} | {n_auto} | {aud['removed']} ({aud['removed'] / max(n_auto, 1):.0%}) | "
                             f"{aud['added']} | {aud['fixed']} | {aud['relabelled']} | {n_auto - aud['removed'] + aud['added']} |")
                for kk in ("removed", "added", "fixed", "relabelled"):
                    atot[kk] += aud[kk]
                atot["n"] += n_auto
                atot["frames"] += len(ak)

        with open(LAB / "final" / f"{clip}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            w.writeheader()
            w.writerows(rows)
        if role == "eval" and not keys:
            head.append(f"| {clip} | 0 reviewed | | | | | |")
            print(head[-1], flush=True)
            continue
        final = read_boxes(LAB / "final" / f"{clip}.csv")
        auto, total = diff(merged, tracked, keys), diff(merged, final, keys)
        manual = diff(tracked, final, keys) if role == "eval" else dict(removed=0, added=0, fixed=0, relabelled=0)
        n_model = sum(len(merged[k][1]) for k in keys if k in merged)
        head.append(f"| {clip} | {len(keys)}{' reviewed' if role == 'eval' else ''} | {n_model} | {cols(auto)} | "
                    f"{cols(manual)} | {len(rows)} | {cols(total)} |")
        print(head[-1], flush=True)
        tot["model"] += n_model
        tot["final"] += len(rows)
        for name, d in (("a", auto), ("m", manual), ("t", total)):
            for kk, v in d.items():
                tot[name + kk] += v
    sumd = lambda p: {kk: tot[p + kk] for kk in ("removed", "added", "fixed", "relabelled")}  # noqa: E731
    head.append(f"| **all** | | {tot['model']} | {cols(sumd('a'))} | {cols(sumd('m'))} | {tot['final']} | "
                f"{cols(sumd('t'))} |")
    print(head[-1])
    if atot["frames"]:
        audit.append(f"| **all** | {atot['frames']} | {atot['n']} | {atot['removed']} ({atot['removed'] / max(atot['n'], 1):.0%}) | "
                     f"{atot['added']} ({atot['added'] / max(atot['n'] - atot['removed'] + atot['added'], 1):.0%} of vehicles) | "
                     f"{atot['fixed']} | {atot['relabelled']} | {atot['n'] - atot['removed'] + atot['added']} |")
        head += audit
        print("\n".join(audit))
    with open(LAB / "final" / "reviewed_frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip", "frame_idx", "time_s"])
        w.writeheader()
        w.writerows(reviewed_rows)
    out = ROOT / "docs" / "logs" / "label_corrections.md"
    if a.clips:
        out = out.with_name("label_corrections_partial.md")
    out.write_text("\n".join(head) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
