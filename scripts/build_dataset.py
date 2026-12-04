"""Step 5: training dataset in YOLO format from the final labels of the train clips.

    python scripts/build_dataset.py                    # defaults below
    python scripts/build_dataset.py --tile 640 --overlap 160 --empty-keep 0.2

Reads  data/frames/index.csv, data/labels/final/<clip>.csv    (role == "train" clips only; eval never)
Writes data/dataset/images/{train,val}/*.jpg, data/dataset/labels/{train,val}/*.txt
       data/dataset/dataset.yaml                            ultralytics config, one class "vehicle"
       data/dataset/manifest.csv                            image -> clip, frame, view, offset, scale
       docs/logs/build_dataset.md                           counts and box sizes per clip / split / view
The output folder is deleted and rebuilt on every run.

Two views of every frame, because vehicle size spans 7 px (train_A, 1080p, ~400 m) to 600 px
(official eval, 25 m, 2160x3840):
  tile    native-resolution tiles of --tile px, --overlap px overlap, last tile flush with the edge.
          Keeps far vehicles at their real pixel size. A box cut by the tile edge is kept (clipped)
          if at least --min-visible of its area is inside, otherwise dropped.
  global  the whole frame resized to --tile px on the long side. Covers near vehicles that do not
          fit in a tile; at inference the detector runs on the same two views and the boxes are
          merged with NMS (see the evaluation step).
Boxes whose long side is below --min-px in a view are dropped from that view (they are a few
pixels of noise there). Tiles without boxes are kept with probability --empty-keep (deterministic,
seeded per tile) as background examples.
All label sub-classes (car/truck/motorcycle) become class 0 "vehicle": the detector is single-class,
the sub-class is only used for the range of ground-truth boxes (README, Data).
Split: "train" / "val" from index.csv (temporal: the last 20 % of each train clip is val).
"""
import argparse
import csv
import shutil
import zlib
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "dataset"


def starts(size, tile, stride):
    """Tile origins along one axis, the last one flush with the edge."""
    if size <= tile:
        return [0]
    s = list(range(0, size - tile, stride))
    return s + [size - tile]


def to_yolo(boxes, w, h):
    return [f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
            for x1, y1, x2, y2 in boxes]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--overlap", type=int, default=160)
    ap.add_argument("--min-visible", type=float, default=0.4, help="kept share of a box cut by a tile edge")
    ap.add_argument("--min-px", type=float, default=3.0, help="drop boxes shorter than this (long side) in a view")
    ap.add_argument("--empty-keep", type=float, default=0.2, help="share of empty tiles kept as background")
    ap.add_argument("--no-global", action="store_true", help="tiles only")
    ap.add_argument("--quality", type=int, default=95)
    a = ap.parse_args()

    with open(ROOT / "data" / "frames" / "index.csv", newline="") as f:
        frames = [r for r in csv.DictReader(f) if r["role"] == "train"]
    assert frames and all(r["split"] in ("train", "val") for r in frames)

    if OUT.exists():
        shutil.rmtree(OUT)
    for s in ("train", "val"):
        (OUT / "images" / s).mkdir(parents=True)
        (OUT / "labels" / s).mkdir(parents=True)

    labels = defaultdict(list)  # (clip, frame_idx) -> [[x1,y1,x2,y2], ...]
    for clip in sorted({r["clip"] for r in frames}):
        with open(ROOT / "data" / "labels" / "final" / f"{clip}.csv", newline="") as f:
            for r in csv.DictReader(f):
                labels[(clip, int(r["frame_idx"]))].append([float(r[c]) for c in ("x1", "y1", "x2", "y2")])

    T, stride = a.tile, a.tile - a.overlap
    manifest = []
    st = defaultdict(lambda: defaultdict(int))  # (clip, split) -> counters
    sizes = defaultdict(list)                   # (view, split) -> long sides in the view, px
    for fr in frames:
        clip, k, split = fr["clip"], int(fr["frame_idx"]), fr["split"]
        img = cv2.imread(str(ROOT / fr["path"]))
        H, W = img.shape[:2]
        b = np.array(labels.get((clip, k), []), dtype=np.float64).reshape(-1, 4)
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        c = st[(clip, split)]
        c["frames"] += 1
        c["boxes_in_frames"] += len(b)
        stem = f"{clip}_f{k:06d}"

        def write(name, im, boxes, view, x0, y0, scale):
            cv2.imwrite(str(OUT / "images" / split / f"{name}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
            (OUT / "labels" / split / f"{name}.txt").write_text(
                "\n".join(to_yolo(boxes, im.shape[1], im.shape[0])) + ("\n" if len(boxes) else ""))
            manifest.append(dict(image=f"images/{split}/{name}.jpg", split=split, clip=clip, frame_idx=k, view=view,
                                 x0=x0, y0=y0, scale=f"{scale:.6f}", width=im.shape[1], height=im.shape[0],
                                 n_boxes=len(boxes)))
            sizes[(view, split)] += [max(x2 - x1, y2 - y1) for x1, y1, x2, y2 in boxes]

        # --- tiles at native resolution
        for y0 in starts(H, T, stride):
            for x0 in starts(W, T, stride):
                tw, th = min(T, W - x0), min(T, H - y0)
                cb = b.copy()
                cb[:, [0, 2]] = np.clip(cb[:, [0, 2]] - x0, 0, tw)
                cb[:, [1, 3]] = np.clip(cb[:, [1, 3]] - y0, 0, th)
                vis = (cb[:, 2] - cb[:, 0]) * (cb[:, 3] - cb[:, 1])
                inside = vis > 0
                keep = inside & (vis >= a.min_visible * area) & \
                    (np.maximum(cb[:, 2] - cb[:, 0], cb[:, 3] - cb[:, 1]) >= a.min_px)
                c["cut_dropped"] += int((inside & ~keep).sum())
                if not keep.any():
                    # deterministic per tile, independent of run order
                    if zlib.crc32(f"{stem}_{x0}_{y0}".encode()) / 2 ** 32 >= a.empty_keep:
                        c["empty_skipped"] += 1
                        continue
                    c["empty_kept"] += 1
                c["tiles"] += 1
                c["tile_boxes"] += int(keep.sum())
                write(f"{stem}_t{x0}_{y0}", img[y0:y0 + th, x0:x0 + tw], cb[keep], "tile", x0, y0, 1.0)

        # --- whole frame, long side = T
        if not a.no_global:
            s = T / max(W, H)
            im = cv2.resize(img, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
            gb = b * s
            keep = np.maximum(gb[:, 2] - gb[:, 0], gb[:, 3] - gb[:, 1]) >= a.min_px
            c["global"] += 1
            c["global_boxes"] += int(keep.sum())
            c["global_small_dropped"] += int((~keep).sum())
            write(f"{stem}_g", im, gb[keep], "global", 0, 0, s)

    with open(OUT / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    (OUT / "dataset.yaml").write_text(
        f"# built by scripts/build_dataset.py; one class, see README\n"
        f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: vehicle\n", encoding="utf-8")

    # --- report
    cols = ["frames", "boxes_in_frames", "tiles", "empty_kept", "empty_skipped", "tile_boxes", "cut_dropped",
            "global", "global_boxes", "global_small_dropped"]
    log = ["# Training dataset (YOLO, one class vehicle)", "",
           f"tile {T}px, overlap {a.overlap}px, min visible {a.min_visible}, min long side {a.min_px}px, "
           f"empty tiles kept {a.empty_keep:.0%}, global view {'off' if a.no_global else 'on'}; "
           f"eval clips not used.", "",
           "| clip | split | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 2)]
    tot = defaultdict(lambda: defaultdict(int))
    for (clip, split), c in sorted(st.items()):
        log.append(f"| {clip} | {split} | " + " | ".join(str(c[x]) for x in cols) + " |")
        for x in cols:
            tot[split][x] += c[x]
    for split in ("train", "val"):
        log.append(f"| **all** | {split} | " + " | ".join(str(tot[split][x]) for x in cols) + " |")
    log += ["", "Box long side in the training images, px (p10 / p50 / p90 / max):", ""]
    for (view, split), v in sorted(sizes.items()):
        v = np.array(v)
        log.append(f"- {view} / {split}: n={len(v)}, " + " / ".join(f"{np.percentile(v, q):.0f}" for q in (10, 50, 90, 100)))
    n_img = {s: sum(1 for m in manifest if m["split"] == s) for s in ("train", "val")}
    log += ["", f"Images: train {n_img['train']}, val {n_img['val']}."]
    (ROOT / "docs" / "logs" / "build_dataset.md").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
