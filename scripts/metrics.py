"""Matching of predictions to ground truth per range band; shared by compare_inference.py / evaluate.py.

A "band" is "0-200", "200-400" or "0-400". When one band is scored:
  * GT of the band are the positives; GT of other ranges (incl. > 400 m) are ignore;
  * predictions are taken in score order; each takes the best still free positive GT with
    IoU >= thr (true positive, counted in the GT's band);
  * otherwise a prediction overlapping a free ignore GT with IoU >= thr is dropped;
  * otherwise it is a false positive only if its own range (box read as a car, distance.py) is in the
    band, else it is dropped. So nothing beyond 400 m counts at all.
Because matching goes in score order, the result at a confidence threshold t is the prefix score >= t.

Reads nothing, writes nothing.
"""
import numpy as np

from distance import band_of, distance_m

SCORED = {"0-200": ("0-200",), "200-400": ("200-400",), "0-400": ("0-200", "200-400")}


def iou_matrix(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a, dtype=np.float64)[:, None, :4], np.asarray(b, dtype=np.float64)[None, :, :4]
    wh = np.clip(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area = lambda x: (x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1])
    return inter / np.maximum(area(a) + area(b) - inter, 1e-9)


def pred_bands(pred, W, H):
    return [band_of(distance_m(x2 - x1, y2 - y1, W, H)) for x1, y1, x2, y2 in pred[:, :4]]


def match_frame(pred, gt, gt_bands, pbands, band, iou_thr=0.5):
    """pred (N,5) sorted by score; returns [(score, is_tp, gt_index or -1)] for counted predictions."""
    wanted = SCORED[band]
    positive = np.array([g in wanted for g in gt_bands], dtype=bool)
    iou = iou_matrix(pred, gt)
    free = np.ones(len(gt_bands), dtype=bool)
    out = []
    for i in range(len(pred)):
        hit = -1
        for pool in (positive, ~positive):
            cand = np.where(pool & free & (iou[i] >= iou_thr))[0] if len(gt_bands) else []
            if len(cand):
                hit = int(cand[np.argmax(iou[i][cand])])
                break
        if hit >= 0:
            free[hit] = False
            if positive[hit]:
                out.append((float(pred[i, 4]), True, hit))
        elif pbands[i] in wanted:
            out.append((float(pred[i, 4]), False, -1))
    return out


def average_precision(matches, n_gt):
    """matches: [(score, is_tp, ...)] over all frames; area under the interpolated PR curve."""
    if not n_gt or not matches:
        return 0.0
    order = np.argsort([-m[0] for m in matches], kind="stable")
    tp = np.cumsum([matches[i][1] for i in order])
    precision = tp / np.arange(1, len(order) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    recall = np.concatenate([[0], tp / n_gt])
    return float(np.sum(np.diff(recall) * precision))


def at_threshold(matches, n_gt, t):
    """(recall, precision, n_false_positives) at confidence threshold t."""
    tp = sum(1 for m in matches if m[0] >= t and m[1])
    fp = sum(1 for m in matches if m[0] >= t and not m[1])
    return tp / n_gt if n_gt else 0.0, tp / (tp + fp) if tp + fp else 0.0, fp


def best_f1_threshold(matches, n_gt):
    grid = np.arange(0.05, 0.951, 0.01)
    f1 = []
    for t in grid:
        r, p, _ = at_threshold(matches, n_gt, t)
        f1.append(2 * r * p / (r + p) if r + p else 0.0)
    i = int(np.argmax(f1))
    return round(float(grid[i]), 2), float(f1[i])
