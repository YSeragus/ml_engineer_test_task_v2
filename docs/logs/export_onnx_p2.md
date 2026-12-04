# ONNX export and INT8 quantisation of vehicle_det_p2.pt (val of train clips; eval not used)

INT8 calibrated on 64 train-split frames. Threshold: the shipped 0.25, and the best-F1 threshold of the row. R / P = recall / precision on val.

| model | mode | AP50 0-200 | AP50 200-400 | AP50 0-400 | R / P 0-400 at 0.25 | best threshold | R / P at best |
|---|---|---|---|---|---|---|---|
| PyTorch FP32 | full1920 | 0.797 | 0.694 | 0.749 | 0.69 / 0.80 | 0.26 | 0.68 / 0.81 |
| PyTorch FP32 | full1280 | 0.724 | 0.595 | 0.658 | 0.58 / 0.75 | 0.26 | 0.58 / 0.76 |
| PyTorch FP32 | full960 | 0.645 | 0.535 | 0.588 | 0.52 / 0.76 | 0.23 | 0.53 / 0.73 |
| ONNX FP32 | full1920 | 0.801 | 0.693 | 0.750 | 0.69 / 0.80 | 0.26 | 0.68 / 0.81 |
| ONNX FP32 | full1280 | 0.732 | 0.596 | 0.662 | 0.59 / 0.75 | 0.26 | 0.58 / 0.76 |
| ONNX FP32 | full960 | 0.646 | 0.537 | 0.590 | 0.52 / 0.75 | 0.23 | 0.53 / 0.73 |
| ONNX INT8 | full1920 | 0.804 | 0.689 | 0.746 | 0.68 / 0.79 | 0.24 | 0.68 / 0.79 |
| ONNX INT8 | full1280 | 0.719 | 0.589 | 0.648 | 0.58 / 0.74 | 0.26 | 0.58 / 0.76 |
| ONNX INT8 | full960 | 0.636 | 0.529 | 0.580 | 0.51 / 0.74 | 0.26 | 0.51 / 0.75 |

File size: vehicle_det_p2.pt 1.34 MB, vehicle_det_p2.onnx 2.18 MB, vehicle_det_p2_int8.onnx 1.04 MB.

## Speed on the CPU only

AMD Ryzen 5 5600H with Radeon Graphics; 4K input frame; resize + network + NMS; range of two runs. Not a drone board.

| model | mode | FPS, 4 threads | FPS, 1 thread |
|---|---|---|---|
| PyTorch FP32 | full1920 | 3.1-3.4 | 1.8-1.9 |
| PyTorch FP32 | full1280 | 5.9-8.3 | 4.3-4.5 |
| PyTorch FP32 | full960 | 11.3-14.8 | 8.1-8.2 |
| ONNX FP32 | full1920 | 2.9-3.4 | 2.2-2.3 |
| ONNX FP32 | full1280 | 7.9-8.4 | 5.2-5.2 |
| ONNX FP32 | full960 | 13.8-15.9 | 9.6-9.6 |
| ONNX INT8 | full1920 | 6.1-6.6 | 3.7-3.8 |
| ONNX INT8 | full1280 | 13.7-14.1 | 7.9-8.0 |
| ONNX INT8 | full960 | 25.1-25.5 | 14.1-14.3 |
