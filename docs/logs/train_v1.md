# Training run v1

- model: configs/yolo11-vehicle.yaml, **425,754 parameters** (limit 500,000)
- COCO init from yolo11n (partial weight copy, see scripts/train.py); run resumed after an interruption
- epochs run 100 of 100, best epoch 89, batch 16, imgsz 640, 11 min after the resume
- val (train clips, last 20 % in time; auto-labels, not hand-checked): precision 0.762, recall 0.577, mAP50 0.638, mAP50-95 0.394
- weights: runs/train/v1/weights/best.pt
