# Inference modes, compared on val (train clips only)

Weights: vehicle_det.pt (ml_engineer_test_task_v2). 55 val frames; GT = automatic labels (not hand checked). Detector: 425754 parameters. GT boxes: 0-200 m 1756, 200-400 m 892; beyond 400 m ignored.

## Accuracy

One threshold per mode = best F1 on 0-400 m at IoU 0.5. R = recall, P = precision.

| mode | AP50 0-200 | AP50 200-400 | AP50 0-400 | AP30 0-400 | threshold | R / P 0-200 | R / P 200-400 | R / P 0-400 |
|---|---|---|---|---|---|---|---|---|
| tiles | 0.811 | 0.716 | 0.772 | 0.838 | 0.43 | 0.70 / 0.90 | 0.68 / 0.75 | 0.69 / 0.84 |
| full1920 | 0.757 | 0.671 | 0.714 | 0.799 | 0.25 | 0.65 / 0.89 | 0.65 / 0.68 | 0.65 / 0.81 |
| full1280 | 0.612 | 0.552 | 0.577 | 0.716 | 0.31 | 0.51 / 0.86 | 0.51 / 0.70 | 0.51 / 0.80 |
| full960 | 0.526 | 0.473 | 0.496 | 0.642 | 0.28 | 0.44 / 0.81 | 0.46 / 0.66 | 0.45 / 0.75 |

AP50 0-400 per clip (GT boxes in brackets):

| mode | train_A (312) | train_B (223) | train_C (179) | train_D (1934) |
|---|---|---|---|---|
| tiles | 0.903 | 0.579 | 0.852 | 0.759 |
| full1920 | 0.891 | 0.533 | 0.817 | 0.690 |
| full1280 | 0.836 | 0.393 | 0.812 | 0.527 |
| full960 | 0.754 | 0.333 | 0.671 | 0.450 |

## Cost per frame

FPS = resize + network + NMS on this PC (RTX 3050 Laptop, FP32, PyTorch; CPU with 4 threads). Not measured on a drone board.

| mode | GFLOPs 4K 3840x2160 | GFLOPs 1080p | FPS GPU 4K 3840x2160 | FPS GPU 1080p | FPS CPU 4K 3840x2160 | FPS CPU 1080p |
|---|---|---|---|---|---|---|
| tiles | 129.1 | 28.3 | 5.8 | 23.8 | 0.5 | 2.6 |
| full1920 | 16.1 | 16.1 | 44.2 | 52.5 | 4.8 | 5.0 |
| full1280 | 7.2 | 7.2 | 44.8 | 55.8 | 11.6 | 9.0 |
| full960 | 4.0 | 4.0 | 63.5 | 144.7 | 15.8 | 18.9 |
