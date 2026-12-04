# Inference modes, compared on val (train clips only)

Weights: best.pt (v2_p2). 55 val frames; GT = automatic labels (not hand checked). Detector: 462671 parameters. GT boxes: 0-200 m 1756, 200-400 m 892; beyond 400 m ignored.

## Accuracy

One threshold per mode = best F1 on 0-400 m at IoU 0.5. R = recall, P = precision.

| mode | AP50 0-200 | AP50 200-400 | AP50 0-400 | AP30 0-400 | threshold | R / P 0-200 | R / P 200-400 | R / P 0-400 |
|---|---|---|---|---|---|---|---|---|
| full1920 | 0.797 | 0.694 | 0.749 | 0.814 | 0.26 | 0.70 / 0.90 | 0.66 / 0.67 | 0.68 / 0.81 |

AP50 0-400 per clip (GT boxes in brackets):

| mode | train_A (312) | train_B (223) | train_C (179) | train_D (1934) |
|---|---|---|---|---|
| full1920 | 0.919 | 0.533 | 0.861 | 0.726 |

## Cost per frame

FPS = resize + network + NMS on this PC (RTX 3050 Laptop, FP32, PyTorch; CPU with 4 threads). Not measured on a drone board.

| mode | GFLOPs 4K 3840x2160 | GFLOPs 1080p | FPS GPU 4K 3840x2160 | FPS GPU 1080p | FPS CPU 4K 3840x2160 | FPS CPU 1080p |
|---|---|---|---|---|---|---|
| full1920 | 22.5 | 22.5 | 32.5 | 37.1 | 3.2 | 3.5 |
