"""Step 2: pull frames from every clip at a fixed rate and write an index.

    python scripts/extract_frames.py                 # all clips, default rates
    python scripts/extract_frames.py --clips eval --eval-fps 10

Output:
  data/frames/<clip>/<clip>_f<frame_idx:06d>.jpg
  data/frames/index.csv   one row per saved frame: clip, role, split, frame_idx, time_s, W, H, path

Sampling is by timestamp, not every N-th frame, so clips with 23.98/24/25/29.97/30 fps all get the
same rate in seconds. The video is decoded sequentially (grab/retrieve): seeking in H.264 with
OpenCV can land on a neighbouring frame and would make time-to-first-detection wrong.

Splits (rule 1 — eval stays out of every decision):
  train clips: first (1 - val_frac) of the clip's duration -> "train", the last val_frac -> "val".
               A temporal split, not random frames: neighbouring frames are near duplicates and a
               random split would leak them into validation.
  eval clips:  "eval". Labelled and measured on, nothing is tuned on them.
"""
import argparse
import csv
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


def extract(clip: str, role: str, fps_out: float, val_frac: float, out_root: Path, quality: int):
    path = ROOT / "data" / "videos" / f"{clip}.mp4"
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = n / fps
    out_dir = out_root / clip
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, idx, next_t = [], 0, 0.0
    step = 1.0 / fps_out
    while True:
        if not cap.grab():
            break
        t = idx / fps
        if t + 0.5 / fps >= next_t:          # first frame at or just past the next sample time
            ok, frame = cap.retrieve()
            if not ok:
                break
            if role == "train":
                split = "val" if t >= (1.0 - val_frac) * duration else "train"
            else:
                split = "eval"
            name = f"{clip}_f{idx:06d}.jpg"
            cv2.imwrite(str(out_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            rows.append(dict(clip=clip, role=role, split=split, frame_idx=idx, time_s=round(t, 4),
                             width=frame.shape[1], height=frame.shape[0],
                             path=f"data/frames/{clip}/{name}"))
            next_t += step
        idx += 1
    cap.release()
    if rows and (rows[0]["width"], rows[0]["height"]) != (W, H):
        print(f"  note: {clip} decoded as {rows[0]['width']}x{rows[0]['height']}, header says {W}x{H}")
    return rows, dict(clip=clip, fps=fps, frames_decoded=idx, header_frames=n, W=W, H=H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*", help="subset of clip names (default: all in configs/videos.csv)")
    ap.add_argument("--train-fps", type=float, default=3.0)
    ap.add_argument("--eval-fps", type=float, default=5.0)
    ap.add_argument("--val-frac", type=float, default=0.2, help="last fraction of each train clip -> val")
    ap.add_argument("--quality", type=int, default=95)
    args = ap.parse_args()

    with open(ROOT / "configs" / "videos.csv", newline="") as f:
        videos = list(csv.DictReader(f))
    if args.clips:
        videos = [v for v in videos if v["name"] in args.clips]

    out_root = ROOT / "data" / "frames"
    index_path = out_root / "index.csv"
    old = []
    if index_path.exists():  # keep rows of clips not re-extracted in this run
        with open(index_path, newline="") as f:
            old = [r for r in csv.DictReader(f) if r["clip"] not in {v["name"] for v in videos}]

    rows = []
    for v in videos:
        fps_out = args.train_fps if v["role"] == "train" else args.eval_fps
        r, meta = extract(v["name"], v["role"], fps_out, args.val_frac, out_root, args.quality)
        by_split = {s: sum(1 for x in r if x["split"] == s) for s in ("train", "val", "eval")}
        print(f"{v['name']:18s} {meta['W']}x{meta['H']} {meta['fps']:.2f} fps, decoded {meta['frames_decoded']} "
              f"(header {meta['header_frames']}) -> {len(r)} frames @ {fps_out:g} fps "
              f"{ {k: n for k, n in by_split.items() if n} }")
        rows += r

    cols = ["clip", "role", "split", "frame_idx", "time_s", "width", "height", "path"]
    with open(index_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(old + rows)
    print(f"wrote {index_path} ({len(old) + len(rows)} rows)")


if __name__ == "__main__":
    main()
