# ONNX export and INT8 quantisation (val of train clips; eval not used)

INT8 calibrated on 64 train-split frames. Threshold: the shipped 0.25, and the best-F1 threshold of the row. R / P = recall / precision on val.

| model | mode | AP50 0-200 | AP50 200-400 | AP50 0-400 | R / P 0-400 at 0.25 | best threshold | R / P at best |
|---|---|---|---|---|---|---|---|
| PyTorch FP32 | full1920 | 0.757 | 0.671 | 0.714 | 0.65 / 0.81 | 0.25 | 0.65 / 0.81 |
| PyTorch FP32 | full1280 | 0.612 | 0.552 | 0.577 | 0.53 / 0.72 | 0.31 | 0.51 / 0.80 |
| PyTorch FP32 | full960 | 0.526 | 0.473 | 0.496 | 0.46 / 0.71 | 0.28 | 0.45 / 0.75 |
| ONNX FP32 | full1920 | 0.760 | 0.672 | 0.716 | 0.65 / 0.81 | 0.26 | 0.65 / 0.82 |
| ONNX FP32 | full1280 | 0.615 | 0.552 | 0.578 | 0.53 / 0.72 | 0.31 | 0.51 / 0.80 |
| ONNX FP32 | full960 | 0.528 | 0.474 | 0.497 | 0.46 / 0.71 | 0.24 | 0.47 / 0.69 |
| ONNX INT8 | full1920 | 0.752 | 0.679 | 0.714 | 0.65 / 0.81 | 0.24 | 0.66 / 0.78 |
| ONNX INT8 | full1280 | 0.603 | 0.536 | 0.564 | 0.52 / 0.72 | 0.25 | 0.52 / 0.72 |
| ONNX INT8 | full960 | 0.526 | 0.433 | 0.481 | 0.44 / 0.71 | 0.24 | 0.46 / 0.67 |

File size: vehicle_det.pt 1.05 MB, vehicle_det.onnx 1.88 MB, vehicle_det_int8.onnx 0.79 MB.

## Speed on the CPU only

AMD Ryzen 5 5600H with Radeon Graphics; 4K input frame; resize + network + NMS; range of two runs. Not a drone board.

| model | mode | FPS, 4 threads | FPS, 1 thread |
|---|---|---|---|
| PyTorch FP32 | full1920 | 5.9-5.9 | 2.8-2.8 |
| PyTorch FP32 | full1280 | 12.9-13.0 | 6.7-6.8 |
| PyTorch FP32 | full960 | 22.4-23.2 | 11.9-12.0 |
| ONNX FP32 | full1920 | 5.8-6.0 | 3.6-3.6 |
| ONNX FP32 | full1280 | 13.6-13.8 | 7.9-8.0 |
| ONNX FP32 | full960 | 27.3-27.4 | 14.5-14.7 |
| ONNX INT8 | full1920 | 10.9-11.5 | 5.9-6.0 |
| ONNX INT8 | full1280 | 21.3-21.4 | 11.7-11.8 |
| ONNX INT8 | full960 | 36.2-37.1 | 20.1-20.6 |
