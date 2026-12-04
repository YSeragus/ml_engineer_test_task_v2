"""Step 9: pictures and a short video for the submission (eval clips; illustration only).

    python scripts/make_media.py                 # frames + video
    python scripts/make_media.py --no-video

Reads  configs/inference.json, data/frames/, data/labels/final/ (ground truth), data/videos/eval.mp4,
       results/predictions/<clip>.csv (from evaluate.py), weights/vehicle_det.pt
Writes results/frames/<clip>_f<frame>.jpg    green = ground truth, red = predictions (conf from config);
                                             grey = ground truth beyond 400 m (not scored)
       results/eval_demo.mp4                 detector on every 2nd frame of the official eval clip
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from distance import distance_m  # noqa: E402
from infer import Detector  # noqa: E402

RED, GREEN, GREY = (0, 0, 255), (0, 220, 0), (150, 150, 150)


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def box(img, r, color, t):
    cv2.rectangle(img, (round(float(r["x1"])), round(float(r["y1"]))), (round(float(r["x2"])), round(float(r["y2"]))),
                  color, t)


def text(img, s, y, color, scale):
    org = (int(12 * scale), int(y * scale))
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), max(int(5 * scale), 3), cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, max(int(2 * scale), 1), cv2.LINE_AA)


def frames(cfg, per_clip):
    index = read_csv(ROOT / "data" / "frames" / "index.csv")
    reviewed = read_csv(ROOT / "data" / "labels" / "final" / "reviewed_frames.csv")
    out = ROOT / "results" / "frames"
    out.mkdir(parents=True, exist_ok=True)
    for clip in sorted({r["clip"] for r in reviewed}):
        keys = sorted(int(r["frame_idx"]) for r in reviewed if r["clip"] == clip)
        paths = {int(r["frame_idx"]): r["path"] for r in index if r["clip"] == clip}
        gt = read_csv(ROOT / "data" / "labels" / "final" / f"{clip}.csv")
        pred = read_csv(ROOT / "results" / "predictions" / f"{clip}.csv")
        for i in range(per_clip):  # evenly spaced, not picked by quality
            k = keys[int((i + 0.5) * len(keys) / per_clip)]
            img = cv2.imread(str(ROOT / paths[k]))
            s = max(img.shape[:2]) / 1920
            t = max(round(s), 1)
            for r in gt:
                if int(r["frame_idx"]) == k:
                    box(img, r, GREY if r["band"] == ">400" else GREEN, t if r["band"] == ">400" else 2 * t)
            for r in pred:
                if int(r["frame_idx"]) == k and float(r["score"]) >= cfg["conf"]:
                    box(img, r, RED, t)
            text(img, f"{clip}, frame {k}", 36, (255, 255, 255), s)
            text(img, "ground truth", 72, GREEN, s)
            text(img, "prediction", 108, RED, s)
            cv2.imwrite(str(out / f"{clip}_f{k:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            print("wrote", f"{clip}_f{k:06d}.jpg")


def video(cfg, step, height):
    det = Detector(conf=cfg["conf"], nms_iou=cfg["nms_iou"])
    cap = cv2.VideoCapture(str(ROOT / "data" / "videos" / "eval.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = height / H
    size = (round(W * s / 2) * 2, height)
    out = ROOT / "results" / "eval_demo.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{size[0]}x{size[1]}", "-r", f"{fps / step:.4f}", "-i", "-", "-c:v", "libx264",
                           "-crf", "26", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    i = n = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if i % step == 0:
            assert img.shape[:2] == (H, W)
            pred = det(img, cfg["mode"])
            small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            for x1, y1, x2, y2, conf in pred:
                d = distance_m(x2 - x1, y2 - y1, W, H)
                p1 = (round(x1 * s), round(y1 * s))
                cv2.rectangle(small, p1, (round(x2 * s), round(y2 * s)), RED, 2)
                cv2.putText(small, f"{d:.0f}m {conf:.2f}", (p1[0], p1[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (255, 255, 255), 1, cv2.LINE_AA)
            ff.stdin.write(small.tobytes())
            n += 1
        i += 1
    ff.stdin.close()
    assert ff.wait() == 0
    print(f"wrote {out.name}: {n} frames, {size[0]}x{size[1]}, {out.stat().st_size / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-clip", type=int, default=3)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--height", type=int, default=1280)
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    cfg = json.loads((ROOT / "configs" / "inference.json").read_text())
    frames(cfg, a.per_clip)
    if not a.no_video:
        video(cfg, a.step, a.height)


if __name__ == "__main__":
    main()
