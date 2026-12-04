# Training run v2_p2

- model: configs/yolo11-vehicle-p2.yaml, **462,671 parameters** (limit 500,000)
- COCO init from yolo11n: 31% of weights copied exactly, 65% sliced, 4% random
- epochs run 100 of 100, best epoch 79, batch 16, imgsz 640, 94 min
- val (train clips, last 20 % in time; auto-labels, not hand-checked): precision 0.766, recall 0.591, mAP50 0.663, mAP50-95 0.418
- weights: runs/train/v2_p2/weights/best.pt
