"""Step 6: train the < 500k parameter detector.

    python scripts/train.py --smoke                 # 1 epoch on 3 % of the data: does it run, how fast
    python scripts/train.py --name v1 --epochs 100
    python scripts/train.py --name v1 --resume      # continue an interrupted run from weights/last.pt
    python scripts/train.py --name v2_p2 --arch p2  # experiment: extra stride-4 output

Reads  data/dataset/dataset.yaml (scripts/build_dataset.py; train clips only), configs/yolo11-vehicle[-p2].yaml,
       yolo11n.pt (COCO weights, only as initialisation; downloaded to the project root if missing)
Writes runs/train/<name>/ (ultralytics run folder; weights/best.pt chosen by val mAP)
       runs/train/init_coco[_p2].pt (the initial model)
       docs/logs/train_<name>.md

Rule 1: everything here (checkpoint choice, epochs) is decided on the "val" part of the train clips.
Rule 5: the parameter count of the saved model is checked and written to the log.

COCO initialisation: the layers of our model are matched to YOLO11n layers (LAYER_MAP) and every
weight tensor is copied over its overlapping channels (exact where the shapes are equal, the first
channels where ours is narrower). Output convolutions of the head differ in meaning and are not copied.
"""
import argparse
import csv
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "dataset" / "dataset.yaml"
RUNS = ROOT / "runs" / "train"
LIMIT = 500_000
BACKBONE = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 9}  # our layer index -> YOLO11n layer index
# cfg, neck + Detect part of the layer map, head levels shifted against YOLO11n (P3, P4, P5)
ARCHS = {
    "base": ("yolo11-vehicle.yaml", {10: 16, 11: 17, 13: 19, 14: 23}, 0),
    "p2": ("yolo11-vehicle-p2.yaml", {10: 16, 16: 16, 17: 17, 19: 19, 20: 23}, 1),  # P2 branch starts random
}


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def build_init(arch):
    from ultralytics import YOLO
    cfg, neck, shift = ARCHS[arch]
    layer_map, detect = {**BACKBONE, **neck}, max(neck)
    ours = YOLO(str(ROOT / "configs" / cfg), task="detect")
    coco = YOLO(str(ROOT / "yolo11n.pt")).model.float().state_dict()
    sd = ours.model.state_dict()
    exact = sliced = skipped = 0
    for k, v in sd.items():
        parts = k.split(".")                       # model.<layer>.<...>
        i = int(parts[1])
        head = i == detect and parts[2] in ("cv2", "cv3")
        src_parts = [parts[0], str(layer_map.get(i, -1)), *parts[2:]]
        if head:
            src_parts[3] = str(max(int(parts[3]) - shift, 0))       # same stride in YOLO11n (P2 takes P3's)
        src = coco.get(".".join(src_parts))
        is_out = head and parts[4] == "2"                           # head output convs
        if src is None or src.dim() != v.dim() or is_out:
            skipped += v.numel()
            continue
        sl = tuple(slice(0, min(a, b)) for a, b in zip(v.shape, src.shape))
        v[sl] = src[sl]
        if src.shape == v.shape:
            exact += v.numel()
        else:
            sliced += v.numel()
    ours.model.load_state_dict(sd)
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / ("init_coco.pt" if arch == "base" else f"init_coco_{arch}.pt")
    ours.save(str(path))
    total = exact + sliced + skipped
    info = (f"COCO init from yolo11n: {exact / total:.0%} of weights copied exactly, {sliced / total:.0%} sliced, "
            f"{skipped / total:.0%} random")
    print(info)
    return path, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="v1")
    ap.add_argument("--arch", choices=sorted(ARCHS), default="base")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue run --name from its last.pt")
    a = ap.parse_args()
    os.chdir(ROOT)  # ultralytics downloads (AMP check weights) land in the current folder
    from ultralytics import YOLO

    name = "smoke" if a.smoke else a.name
    if a.resume and "p2" in name:
        a.arch = "p2"
    t = time.time()
    if a.resume:
        # all training settings come from the checkpoint; optimizer, schedule and epoch are restored
        init_info = "COCO init from yolo11n (partial weight copy, see scripts/train.py); run resumed after an interruption"
        YOLO(str(RUNS / name / "weights" / "last.pt")).train(resume=True)
    else:
        init, init_info = build_init(a.arch)
        n0 = n_params(YOLO(str(init)).model)
        print(f"parameters: {n0:,}")
        assert n0 < LIMIT
        YOLO(str(init)).train(
            data=str(DATA), imgsz=640, epochs=1 if a.smoke else a.epochs, fraction=0.03 if a.smoke else 1.0,
            batch=a.batch, workers=a.workers, device=0, seed=0, patience=a.patience,
            project=str(RUNS), name=name, exist_ok=a.smoke,
            flipud=0.5, fliplr=0.5,      # top-down views have no preferred up direction
            close_mosaic=10, cos_lr=True, plots=not a.smoke)
    minutes = (time.time() - t) / 60

    best = RUNS / name / "weights" / "best.pt"
    model = YOLO(str(best))
    n = n_params(model.model)
    assert n < LIMIT, n
    m = model.val(data=str(DATA), imgsz=640, split="val", device=0, batch=a.batch, workers=a.workers,
                  project=str(RUNS), name=f"{name}_val", exist_ok=True, plots=False)
    with open(RUNS / name / "results.csv", newline="") as f:
        hist = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    best_ep = max(hist, key=lambda r: 0.1 * float(r["metrics/mAP50(B)"]) + 0.9 * float(r["metrics/mAP50-95(B)"]))
    log = [f"# Training run {name}", "",
           f"- model: configs/{ARCHS[a.arch][0]}, **{n:,} parameters** (limit {LIMIT:,})",
           f"- {init_info}",
           f"- epochs run {len(hist)} of {1 if a.smoke else a.epochs}, best epoch {best_ep['epoch']}, "
           f"batch {a.batch}, imgsz 640, {minutes:.0f} min" + (" after the resume" if a.resume else ""),
           f"- val (train clips, last 20 % in time; auto-labels, not hand-checked): precision {m.box.mp:.3f}, "
           f"recall {m.box.mr:.3f}, mAP50 {m.box.map50:.3f}, mAP50-95 {m.box.map:.3f}",
           f"- weights: {best.relative_to(ROOT).as_posix()}"]
    if not a.smoke:
        (ROOT / "docs" / "logs" / f"train_{name}.md").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
