"""Step 10: export the detector to ONNX, quantise it to INT8, measure both on VAL and on this CPU.

    python scripts/export_onnx.py                  # export + quantise + accuracy + speed
    python scripts/export_onnx.py --no-speed
    python scripts/export_onnx.py --weights weights/vehicle_det_p2.pt --log docs/logs/export_onnx_p2.md

Quantisation: static, QDQ format, per-channel INT8 weights, UINT8 activations, min/max calibration on
frames of the TRAIN split (not val, not eval). The box decoding at the end of the head stays in float
(otherwise one scale would cover coordinates up to 1920 and scores 0..1). reduce_range is on: the CPU
here has no VNNI. Eval clips are not read.

Reads  weights/vehicle_det.pt, data/frames/index.csv (train: calibration; val: accuracy, speed),
       data/labels/final/<clip>.csv
Writes weights/vehicle_det.onnx, weights/vehicle_det_int8.onnx, docs/logs/export_onnx.md
"""
import argparse
import csv
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
from compare_inference import accuracy, load_val, speed  # noqa: E402
from infer import WEIGHTS, Detector, resize_long, to_input  # noqa: E402
from metrics import SCORED, at_threshold, average_precision, best_f1_threshold  # noqa: E402

PT = ONNX = INT8 = None  # set in main()
MODES = ("full1920", "full1280", "full960")


def export():
    from ultralytics import YOLO
    path = YOLO(str(PT)).export(format="onnx", dynamic=True, simplify=True, imgsz=640, device="cpu")
    assert Path(path) == ONNX


def calibration_frames(n):
    with open(ROOT / "data" / "frames" / "index.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    return [rows[int(i)] for i in np.linspace(0, len(rows) - 1, n)]


def quantise(n_frames):
    import onnx
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                          quant_pre_process, quantize_static)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.rows = iter(calibration_frames(n_frames))

        def get_next(self):
            r = next(self.rows, None)
            if r is None:
                return None
            return {"images": to_input(resize_long(cv2.imread(str(ROOT / r["path"])), 1920)[0])[0]}

    with tempfile.TemporaryDirectory() as tmp:
        pre = str(Path(tmp) / "pre.onnx")
        quant_pre_process(str(ONNX), pre, skip_symbolic_shape=True)
        names = [n.name for n in onnx.load(pre).graph.node]
        head = max(int(n.split("/")[1].split(".")[1]) for n in names if n.startswith("/model."))
        decode = [n for n in names if n.startswith(f"/model.{head}/") and "cv2." not in n and "cv3." not in n]
        assert decode
        quantize_static(pre, str(INT8), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                        reduce_range=True, weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
                        calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=decode)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib-frames", type=int, default=64)
    ap.add_argument("--no-speed", action="store_true")
    ap.add_argument("--weights", default=str(WEIGHTS), help=".pt; the .onnx files are written next to it")
    ap.add_argument("--log", default="docs/logs/export_onnx.md")
    a = ap.parse_args()
    global PT, ONNX, INT8
    PT = Path(a.weights).resolve()
    ONNX, INT8 = PT.with_suffix(".onnx"), PT.with_name(PT.stem + "_int8.onnx")
    export()
    quantise(a.calib_frames)

    models = {"PyTorch FP32": PT, "ONNX FP32": ONNX, "ONNX INT8": INT8}
    frames, gt = load_val()
    log = [f"# ONNX export and INT8 quantisation of {PT.name} (val of train clips; eval not used)", "",
           f"INT8 calibrated on {a.calib_frames} train-split frames. Threshold: the shipped 0.25, and the best-F1 "
           "threshold of the row. R / P = recall / precision on val.", "",
           "| model | mode | AP50 0-200 | AP50 200-400 | AP50 0-400 | R / P 0-400 at 0.25 | best threshold | "
           "R / P at best |", "|" + "---|" * 8]
    for name, path in models.items():
        det = Detector(path)
        for mode in MODES:
            m, n = accuracy(det, mode, frames, gt)
            t = best_f1_threshold(m[("0-400", 0.5)], n["0-400"])[0]
            rp = [at_threshold(m[("0-400", 0.5)], n["0-400"], x)[:2] for x in (0.25, t)]
            log.append(f"| {name} | {mode} | " + " | ".join(f"{average_precision(m[(b, 0.5)], n[b]):.3f}" for b in SCORED)
                       + f" | {rp[0][0]:.2f} / {rp[0][1]:.2f} | {t} | {rp[1][0]:.2f} / {rp[1][1]:.2f} |")
            print(log[-1], flush=True)

    log += ["", "File size: " + ", ".join(f"{p.name} {p.stat().st_size / 1e6:.2f} MB" for p in models.values()) + "."]
    if not a.no_speed:
        imgs = [cv2.imread(str(ROOT / f["path"])) for f in frames if int(f["width"]) == 3840][:12]
        fps = {}
        for rnd in range(2):  # two interleaved rounds: laptop clocks drift
            for threads in (4, 1):
                for name, path in models.items():
                    det = Detector(path, device="cpu", conf=0.25, threads=threads)
                    for mode in MODES:
                        v = 1 / speed(det, mode, imgs if threads == 4 else imgs[:4], threads)
                        assert torch.get_num_threads() == threads
                        fps.setdefault((name, mode, threads), []).append(v)
                        print(f"round {rnd} {threads} threads {name} {mode}: {v:.1f} FPS", flush=True)
        cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")),
                   "unknown") if os.path.exists("/proc/cpuinfo") else "unknown"
        log += ["", "## Speed on the CPU only", "",
                f"{cpu}; 4K input frame; resize + network + NMS; range of two runs. Not a drone board.", "",
                "| model | mode | FPS, 4 threads | FPS, 1 thread |", "|---|---|---|---|"]
        for name in models:
            for mode in MODES:
                log.append(f"| {name} | {mode} | " + " | ".join(
                    f"{min(fps[(name, mode, t)]):.1f}-{max(fps[(name, mode, t)]):.1f}" for t in (4, 1)) + " |")
    (ROOT / a.log).write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
