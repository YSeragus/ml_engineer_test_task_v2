"""Step 1 sanity check: run a COCO detector (SAHI-tiled) on a few frames of every clip and
look at what distances the box sizes imply. Not part of the final pipeline; output goes to
runs/probe/ (annotated frames) and docs/logs/probe_distance.md (summary table).

    python scripts/probe_distance.py --frames 6
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from distance import band_of, distance_m, px_at  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VEHICLE_COCO = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
BAND_COLOR = {"0-200": (0, 200, 0), "200-400": (0, 165, 255), ">400": (0, 0, 255)}


def video_meta(path: Path):
    cap = cv2.VideoCapture(str(path))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return cap, w, h, fps, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=6, help="frames per clip, evenly spaced")
    ap.add_argument("--model", default="yolo11x.pt")
    ap.add_argument("--slice", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.3)
    args = ap.parse_args()

    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction

    det = AutoDetectionModel.from_pretrained(
        model_type="ultralytics", model_path=args.model, confidence_threshold=args.conf, device="cuda:0"
    )
    out_dir = ROOT / "runs" / "probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(ROOT / "configs" / "videos.csv", newline="") as f:
        videos = list(csv.DictReader(f))

    for v in videos:
        path = ROOT / "data" / "videos" / f"{v['name']}.mp4"
        cap, W, H, fps, n = video_meta(path)
        dists = []
        for k, idx in enumerate(np.linspace(0, n - 1, args.frames + 2)[1:-1].astype(int)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            res = get_sliced_prediction(
                frame[:, :, ::-1].copy(), det, slice_height=args.slice, slice_width=args.slice,
                overlap_height_ratio=0.2, overlap_width_ratio=0.2, verbose=0,
                postprocess_type="NMS", postprocess_match_threshold=0.5,
            )
            vis = frame.copy()
            for p in res.object_prediction_list:
                if p.category.id not in VEHICLE_COCO:
                    continue
                x1, y1, x2, y2 = p.bbox.to_xyxy()
                d = distance_m(x2 - x1, y2 - y1, W, H)
                dists.append(d)
                c = BAND_COLOR[band_of(d)]
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), c, 2)
                cv2.putText(vis, f"{d:.0f}", (int(x1), int(y1) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
            scale = 1920 / max(W, H)
            cv2.imwrite(str(out_dir / f"{v['name']}_{k}.jpg"), cv2.resize(vis, None, fx=scale, fy=scale))
        cap.release()
        d = np.array(dists) if dists else np.array([np.nan])
        bands = [band_of(x) for x in dists]
        rows.append(dict(
            name=v["name"], res=f"{W}x{H}", fps=f"{fps:.2f}", dur=f"{n / fps:.1f}",
            px200=f"{px_at(200, W, H):.0f}", px400=f"{px_at(400, W, H):.0f}",
            boxes=len(dists), d_p10=f"{np.nanpercentile(d, 10):.0f}", d_med=f"{np.nanmedian(d):.0f}",
            d_p90=f"{np.nanpercentile(d, 90):.0f}",
            n_0_200=bands.count("0-200"), n_200_400=bands.count("200-400"), n_gt400=bands.count(">400"),
        ))
        print(rows[-1], flush=True)

    log = ROOT / "docs" / "logs" / "probe_distance.md"
    log.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0])
    lines = [f"# Distance probe ({args.model}, SAHI {args.slice}px, conf {args.conf}, {args.frames} frames/clip)", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {log}")


if __name__ == "__main__":
    main()
