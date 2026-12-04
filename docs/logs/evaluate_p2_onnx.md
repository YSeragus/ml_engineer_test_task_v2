# Final measurement on the eval clips

Detector: vehicle_det_p2.onnx (onnxruntime, CPU), mode full1920, confidence 0.26, IoU 0.5; all fixed on val (configs/inference_p2.json). Ground truth: human-reviewed frames.

## 0-200 m

| clip | frames | GT boxes | detection rate | precision | FP*60/N_frames | FP/min | TTFD mean / median, s | tracks found | AP@0.5 | detection rate IoU 0.3 |
|---|---|---|---|---|---|---|---|---|---|---|
| eval | 153 | 438 | 0.87 | 0.65 | 82.0 | 409.8 | 0.23 / 0.0 | 22 / 24 | 0.78 | 0.91 |
| eval_far | 10 | 576 | 0.48 | 0.90 | 180.0 | 900.0 | n/a | n/a | 0.66 | 0.49 |
| eval_far_oblique | 12 | 497 | 0.20 | 0.97 | 15.0 | 71.9 | 0.63 / 0.0 | 29 / 78 | 0.33 | 0.20 |

## 200-400 m

| clip | frames | GT boxes | detection rate | precision | FP*60/N_frames | FP/min | TTFD mean / median, s | tracks found | AP@0.5 | detection rate IoU 0.3 |
|---|---|---|---|---|---|---|---|---|---|---|
| eval_far | 10 | 863 | 0.36 | 0.82 | 402.0 | 2010.0 | n/a | n/a | 0.53 | 0.38 |
| eval_far_oblique | 12 | 1345 | 0.30 | 0.95 | 110.0 | 527.6 | 0.48 / 0.0 | 74 / 211 | 0.43 | 0.31 |
| eval_far + eval_far_oblique | 22 | 2208 | 0.33 | 0.89 | 242.7 | 1186.1 | 0.48 / 0.0 | 74 / 211 | 0.47 | 0.34 |

Pooled row: TTFD and tracks come from eval_far_oblique only (eval_far frames are 4 s apart).
