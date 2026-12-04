# Final measurement on the eval clips

Detector: vehicle_det.pt, 425754 parameters, mode full1920, confidence 0.25, IoU 0.5; all fixed on val (configs/inference.json). Ground truth: human-reviewed frames.

## 0-200 m

| clip | frames | GT boxes | detection rate | precision | FP*60/N_frames | FP/min | TTFD mean / median, s | tracks found | AP@0.5 | detection rate IoU 0.3 |
|---|---|---|---|---|---|---|---|---|---|---|
| eval | 153 | 438 | 0.85 | 0.60 | 96.5 | 482.4 | 0.04 / 0.0 | 22 / 24 | 0.72 | 0.92 |
| eval_far | 10 | 576 | 0.41 | 0.89 | 180.0 | 900.0 | n/a | n/a | 0.59 | 0.42 |
| eval_far_oblique | 12 | 497 | 0.13 | 0.88 | 45.0 | 215.8 | 1.33 / 0.79 | 23 / 78 | 0.29 | 0.14 |

## 200-400 m

| clip | frames | GT boxes | detection rate | precision | FP*60/N_frames | FP/min | TTFD mean / median, s | tracks found | AP@0.5 | detection rate IoU 0.3 |
|---|---|---|---|---|---|---|---|---|---|---|
| eval_far | 10 | 863 | 0.25 | 0.83 | 264.0 | 1320.0 | n/a | n/a | 0.44 | 0.26 |
| eval_far_oblique | 12 | 1345 | 0.24 | 0.94 | 100.0 | 479.6 | 0.68 / 0.0 | 64 / 211 | 0.40 | 0.25 |
| eval_far + eval_far_oblique | 22 | 2208 | 0.24 | 0.89 | 174.5 | 853.0 | 0.68 / 0.0 | 64 / 211 | 0.42 | 0.26 |

Pooled row: TTFD and tracks come from eval_far_oblique only (eval_far frames are 4 s apart).
