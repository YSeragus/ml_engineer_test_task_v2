"""Detector inference: one frame -> boxes in original pixels. Used by compare_inference.py / evaluate.py.

    python scripts/infer.py IMAGE --mode full1280 --conf 0.25      # print boxes of one image

Modes
  tiles     native-resolution 640 px tiles (overlap 160) + the whole frame resized to 640, the same two
            views as in training (build_dataset.py). Expensive: 41 network runs on a 4K frame.
  full<L>   one network run on the whole frame resized to L px on the long side (full1920, full1280 ...).
Downscaling uses INTER_AREA, as in build_dataset.py. In every mode the boxes are merged with one NMS.
In "tiles" a small box touching an inner tile edge is dropped: the neighbouring tile sees it whole.
Weights ending in .onnx run in onnxruntime on the CPU (scripts/export_onnx.py), with the same padding.

Reads  weights/vehicle_det.pt (or --weights *.onnx), the image
Writes nothing
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import nms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import starts  # noqa: E402

WEIGHTS = ROOT / "weights" / "vehicle_det.pt"
TILE, OVERLAP, EDGE = 640, 160, 2


def resize_long(img, L):
    s = L / max(img.shape[:2])
    if s == 1:
        return img, 1.0
    size = (round(img.shape[1] * s), round(img.shape[0] * s))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR), s


def net_shapes(W, H, mode):
    """(height, width) of every network run for a W x H frame, for FLOP counting."""
    if mode == "tiles":
        return [(TILE, TILE)] * (len(starts(H, TILE, TILE - OVERLAP)) * len(starts(W, TILE, TILE - OVERLAP)) + 1)
    s = int(mode.removeprefix("full")) / max(W, H)
    return [tuple(int(np.ceil(round(v * s) / 32) * 32) for v in (H, W))]


def to_input(img):
    """BGR image -> (network input 1x3xHxW in 0..1, left, top): grey padding to a multiple of 32."""
    h, w = img.shape[:2]
    H, W = (int(np.ceil(v / 32) * 32) for v in (h, w))
    top, left = (H - h) // 2, (W - w) // 2
    x = cv2.copyMakeBorder(img, top, H - h - top, left, W - w - left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return np.ascontiguousarray(x[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255, left, top


class Detector:
    def __init__(self, weights=WEIGHTS, device=None, conf=0.01, nms_iou=0.5, max_det=1000, threads=None):
        self.conf, self.nms_iou, self.max_det = conf, nms_iou, max_det
        self.onnx = str(weights).endswith(".onnx")
        if self.onnx:
            import onnxruntime as ort
            options = ort.SessionOptions()
            if threads:
                options.intra_op_num_threads = threads
            self.session = ort.InferenceSession(str(weights), options, providers=["CPUExecutionProvider"])
            return
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")

    def _run_onnx(self, img):
        x, left, top = to_input(img)
        out = self.session.run(None, {"images": x})[0][0].T            # (anchors, 5): cx, cy, w, h, score
        out = out[out[:, 4] >= self.conf]
        out = out[np.argsort(-out[:, 4])[:4 * self.max_det]]
        half = out[:, 2:4] / 2
        boxes = np.concatenate([out[:, :2] - half, out[:, :2] + half], 1) - [left, top, left, top]
        boxes = np.clip(boxes, 0, [img.shape[1], img.shape[0]] * 2)
        return np.concatenate([boxes, out[:, 4:5]], 1).astype(np.float32)

    def _run(self, images, imgsz):
        if self.onnx:
            return [self._run_onnx(im) for im in images]
        res = self.model.predict(images, imgsz=imgsz, conf=self.conf, iou=0.7, max_det=self.max_det,
                                 device=self.device, verbose=False)
        return [torch.cat([r.boxes.xyxy, r.boxes.conf[:, None]], 1).cpu().numpy() for r in res]

    def __call__(self, img, mode):
        """img: BGR array. Returns (N, 5): x1, y1, x2, y2, score, sorted by score."""
        H, W = img.shape[:2]
        if mode == "tiles":
            stride = TILE - OVERLAP
            origins = [(x0, y0) for y0 in starts(H, TILE, stride) for x0 in starts(W, TILE, stride)]
            glob, s = resize_long(img, TILE)
            crops = [img[y0:y0 + TILE, x0:x0 + TILE] for x0, y0 in origins]
            out = self._run(crops + [glob], TILE)
            parts = []
            for (x0, y0), crop, b in zip(origins, crops, out[:-1]):
                th, tw = crop.shape[:2]
                cut = (((b[:, 0] <= EDGE) & (x0 > 0)) | ((b[:, 1] <= EDGE) & (y0 > 0))
                       | ((b[:, 2] >= tw - EDGE) & (x0 + tw < W)) | ((b[:, 3] >= th - EDGE) & (y0 + th < H)))
                small = np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]) < OVERLAP
                parts.append(b[~(cut & small)] + [x0, y0, x0, y0, 0])
            parts.append(out[-1] / [s, s, s, s, 1])
            boxes = np.concatenate(parts)
        else:
            L = int(mode.removeprefix("full"))
            im, s = resize_long(img, L)
            boxes = self._run([im], L)[0] / [s, s, s, s, 1]
        boxes = np.asarray(boxes, dtype=np.float32)
        keep = nms(torch.from_numpy(boxes[:, :4]), torch.from_numpy(boxes[:, 4]), self.nms_iou).numpy()
        return boxes[keep]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--mode", default="full1920")
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    for b in Detector(conf=a.conf)(cv2.imread(a.image), a.mode):
        print(" ".join(f"{v:.1f}" for v in b[:4]), f"{b[4]:.3f}")


if __name__ == "__main__":
    main()
