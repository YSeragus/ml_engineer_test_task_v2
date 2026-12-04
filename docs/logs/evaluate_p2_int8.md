# Final measurement on the eval clips

Detector: vehicle_det_p2_int8.onnx (onnxruntime, CPU), mode full1920, confidence 0.26, IoU 0.5; all fixed on val (configs/inference_p2.json). Ground truth: human-reviewed frames.

## 0-200 m

| clip | frames | GT boxes | detection rate | precision | FP*60/N_frames | FP/min | TTFD mean / median, s | tracks found | AP@0.5 | detection rate IoU 0.3 |
|---|---|---|---|---|---|---|---|---|---|---|
| eval | 153 | 438 | 0.87 | 0.65 | 80.8 | 403.9 | 0.23 / 0.0 | 22 / 24 | 0.78 | 0.92 |
| eval_far | 10 | 576 | 0.49 | 0.90 | 186.0 | 930.0 | n/a | n/a | 0.67 | 0.52 |
| eval_far_oblique | 12 | 497 | 0.20 | 0.97 | 15.0 | 71.9 | 0.67 / 0.0 | 31 / 78 | 0.33 | 0.21 |

## 200-400 m

| clip | frames | GT boxes | detection rate | precision | FP*60/N_frames | FP/min | TTFD mean / median, s | tracks found | AP@0.5 | detection rate IoU 0.3 |
|---|---|---|---|---|---|---|---|---|---|---|
| eval_far | 10 | 863 | 0.41 | 0.79 | 564.0 | 2820.0 | n/a | n/a | 0.54 | 0.43 |
| eval_far_oblique | 12 | 1345 | 0.30 | 0.93 | 150.0 | 719.4 | 0.51 / 0.0 | 73 / 211 | 0.42 | 0.30 |
| eval_far + eval_far_oblique | 22 | 2208 | 0.34 | 0.86 | 338.2 | 1652.6 | 0.51 / 0.0 | 73 / 211 | 0.47 | 0.35 |

Pooled row: TTFD and tracks come from eval_far_oblique only (eval_far frames are 4 s apart).
