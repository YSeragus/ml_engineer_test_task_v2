"""Step 4b helper: denser pre-annotation for the not-yet-reviewed frames of one Label Studio project.

    python scripts/preannotate_extra.py              # build the new boxes, change nothing in Label Studio
    python scripts/preannotate_extra.py --apply      # also replace the predictions of unreviewed tasks
    python scripts/preannotate_extra.py --restore    # put the backed-up predictions back

Why (docs/logs/ai_review_pilot.md): the pipeline pre-labels miss many
vehicles on eval_far_oblique, and vehicles under 12 px (> 400 m) are no longer labelled.
New pre-annotation of a frame = the current prediction boxes with long side >= --min-px
  + OWLv2 boxes from a second pass with finer tiles (long side / --tiles), score >= --conf, long side
    >= --min-px, not overlapping a current box (IoU < 0.3), not a group box.
The annotator still checks every frame and presses Submit: this is model output, not ground truth.

Only tasks without annotations and without drafts are touched; submitted work is never changed.
Region ids: current boxes keep "t<track_id>", added boxes are "x<frame>_<n>" (so that they can be told
apart when counting corrections).

Reads  Label Studio tasks of the project (server must be running), data/frames/
Writes data/labels/preannot/<clip>_backup.json   original predictions (written once, never overwritten)
       data/labels/preannot/<clip>.csv           the new boxes with their source and score
       docs/logs/preannotate_extra.md            per-frame counts
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import autolabel  # noqa: E402  (sets HF_HUB_CACHE to the project before transformers is imported)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import labelstudio as ls  # noqa: E402
from distance import TO_CLASS  # noqa: E402
from merge_labels import aspect, drop_group_boxes, iou_matrix  # noqa: E402

OUT = ROOT / "data" / "labels" / "preannot"


def xyxy(r):
    v, W, H = r["value"], r["original_width"], r["original_height"]
    x1, y1 = v["x"] * W / 100, v["y"] * H / 100
    return [x1, y1, x1 + v["width"] * W / 100, y1 + v["height"] * H / 100]


def region(rid, box, label, W, H):
    x1, y1, x2, y2 = box
    return dict(id=rid, from_name="label", to_name="image", type="rectanglelabels", original_width=W,
                original_height=H, image_rotation=0,
                value=dict(x=100 * x1 / W, y=100 * y1 / H, width=100 * (x2 - x1) / W,
                           height=100 * (y2 - y1) / H, rotation=0, rectanglelabels=[label]))


def project_tasks(name):
    pid = next(p for title, p in ls.projects().items() if title.split(" - ")[0] == name)["id"]
    t = ls.api("GET", f"/api/tasks?project={pid}&page_size=200")
    t = t["tasks"] if isinstance(t, dict) else t
    return sorted((x["id"] for x in t))


def untouched(task):
    return not task.get("annotations") and not task.get("drafts")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", default="eval_far_oblique", help="Label Studio set name")
    ap.add_argument("--min-px", type=float, default=12.0)
    ap.add_argument("--conf", type=float, default=0.2)
    ap.add_argument("--tiles", type=int, default=8, help="OWLv2 tiles along the long side (first pass used 4)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--apply", action="store_true")
    g.add_argument("--restore", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    backup_path = OUT / f"{a.clip}_backup.json"
    backup = json.loads(backup_path.read_text()) if backup_path.exists() else {}

    if a.restore:
        n = 0
        for tid, b in backup.items():
            if untouched(ls.api("GET", f"/api/tasks/{tid}/")):
                ls.api("PATCH", f"/api/predictions/{b['prediction']}/", dict(result=b["result"]))
                n += 1
        print(f"restored {n} of {len(backup)} predictions (reviewed tasks are left as they are)")
        return

    with open(ROOT / "data" / "frames" / "index.csv", newline="") as f:
        paths = {int(r["frame_idx"]): r["path"] for r in csv.DictReader(f) if r["clip"] == a.clip}
    todo = []
    for tid in project_tasks(a.clip):
        task = ls.api("GET", f"/api/tasks/{tid}/")
        if untouched(task):
            pred = task["predictions"][0]
            # always build from the original prediction, so that a re-run gives the same result
            backup.setdefault(str(tid), dict(prediction=pred["id"], frame_idx=int(task["data"]["frame_idx"]),
                                             result=pred["result"]))
            todo.append(str(tid))
    backup_path.write_text(json.dumps(backup), encoding="utf-8")
    print(f"{len(todo)} unreviewed tasks")

    labeller = autolabel.OwlLabeller(conf=a.conf, batch=4, overlap=0.2, tiles_per_side=a.tiles)
    rows, table, results = [], [], {}
    for tid in todo:
        k = backup[tid]["frame_idx"]
        img = cv2.imread(str(ROOT / paths[k]))
        H, W = img.shape[:2]
        old = backup[tid]["result"]
        P = np.array([xyxy(r) for r in old]).reshape(-1, 4)
        long_side = lambda b: np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])
        dets = labeller(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        F = np.array([d[:4] for d in dets]).reshape(-1, 4)
        ok = (aspect(F) <= 4.5) & (long_side(F) <= 130) & (iou_matrix(F, P).max(1, initial=0) < 0.3)
        # group boxes: judged among all new and current boxes, before the size rule
        boxes = np.vstack([F[ok], P])
        src = list(np.where(ok)[0]) + [-1] * len(P)
        kept, _ = drop_group_boxes([(0, boxes[i], src[i]) for i in range(len(boxes))])
        new = [c[2] for c in kept if c[2] >= 0 and long_side(F[c[2]:c[2] + 1])[0] >= a.min_px]
        big = long_side(P) >= a.min_px

        res = [r for r, keep in zip(old, big) if keep]
        for r in res:
            rows.append([a.clip, k, r["id"], *(f"{v:.1f}" for v in xyxy(r)), r["value"]["rectanglelabels"][0], "tracked", ""])
        for n, i in enumerate(new, 1):
            lab, rid = TO_CLASS[dets[i][5]], f"x{k}_{n}"
            res.append(region(rid, [float(v) for v in F[i]], lab, W, H))
            rows.append([a.clip, k, rid, *(f"{v:.1f}" for v in F[i]), lab, "owl_fine", f"{dets[i][4]:.4f}"])
        results[tid] = res
        table.append((tid, k, len(old), int((~big).sum()), len(new), len(res)))
        print(f"  task {tid} frame {k}: {len(old)} - {int((~big).sum())} tiny + {len(new)} new = {len(res)}", flush=True)

    with open(OUT / f"{a.clip}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip", "frame_idx", "region_id", "x1", "y1", "x2", "y2", "label", "source", "score"])
        w.writerows(rows)

    applied = skipped = 0
    if a.apply:
        for tid, res in results.items():
            if not untouched(ls.api("GET", f"/api/tasks/{tid}/")):  # someone started it meanwhile
                skipped += 1
                continue
            ls.api("PATCH", f"/api/predictions/{backup[tid]['prediction']}/", dict(result=res))
            applied += 1
        print(f"applied to {applied} tasks, skipped {skipped} (opened meanwhile)")

    log = [f"# Denser pre-annotation of unreviewed frames: {a.clip}", "",
           f"OWLv2 tiles 1/{a.tiles} of the long side, score >= {a.conf}, min long side {a.min_px} px. "
           + (f"Applied to {applied} tasks, skipped {skipped}." if a.apply else "Not applied."), "",
           "| task | frame | before | removed (< min px) | added | after |", "|" + "---|" * 6]
    log += ["| " + " | ".join(str(v) for v in row) + " |" for row in table]
    if table:
        s = np.array([row[2:] for row in table]).sum(0)
        log.append("| **all** | | " + " | ".join(str(v) for v in s) + " |")
        print(f"total: {s[0]} - {s[1]} tiny + {s[2]} new = {s[3]}")
    (ROOT / "docs" / "logs" / "preannotate_extra.md").write_text("\n".join(log) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
