# ml_engineer_test_task_v2

**A vehicle detector for drone video, under 500k parameters**

Five aerial clips arrive with no labels. Out of them has to come a detector small enough to fly, together
with an honest answer to one question: how well does it see vehicles near (0–200 m) and far (200–400 m)?

The short answer: **at 425,754 parameters it does well on the official eval clip and poorly at long
range.** One step is also unfinished: **the training labels were not hand-corrected** (see Labels).

| Metric | 0–200 m | 200–400 m |
|---|---|---|
| Detection rate TP / (TP + FN) | 0.85 | 0.24 |
| Precision TP / (TP + FP) | 0.60 | 0.89 |
| False alarms / min FP × 60 / N_frames | 96 | 175 |
| Time to first detection seconds | 0.04 | 0.68 |

**mAP@0.5** (bonus): 0.72 at 0–200 m, 0.42 at 200–400 m.

In plain words: near the drone, 85 of every 100 vehicles are found, but 4 of every 10 boxes are wrong.
Far away the boxes can mostly be trusted, but three vehicles in four are missed. "Near" is the official
`eval` clip, "far" is two added clips. The task's false-alarm formula assumes 1 frame/s and these frames
are about 5/s, so **per minute of video the real figures are 482 and 853**. Time to first detection is a
mean over detected vehicles (median 0.0 s): 22 of 24 were detected near, only 64 of 211 far.

See it: [sample frames](results/frames/), [video](results/eval_demo.mp4),
[weights](weights/vehicle_det.pt).

## Data

The first look at the clips brought a surprise: in `eval` every vehicle is only 15–146 m away. The
200–400 m column would have stayed empty. So a second clip was added, `eval_far`, but it turned out to
sit right on the 200 m line, and then a third, `eval_far_oblique`, where the road runs away from the
camera. Both are **used only for evaluation**.

| clip | Pexels id | role | frames | view |
|---|---|---|---|---|
| train_A | 8968356 | train | 58 | high interchange, cars ~14 px |
| train_B | 5382494 | train | 94 | oblique, along a road |
| train_C | 8457857 | train | 51 | highway, oblique, close |
| train_D | 3405804 | train | 74 | city intersection from above, many scooters |
| eval | 32179597 | eval | 153 | street from straight above, portrait 4K |
| eval_far | 5356780 | eval, added | 10 labelled | straight down from ~200 m |
| eval_far_oblique | 9699768 | eval, added | 12 labelled | oblique highway, 100–400 m and beyond |

Frames are taken by time, 3 per second for training and 5 for eval. So there are three sets: train, val
and eval, the last playing the role of the test set. Val is the **last 20 % of each train clip** (a random
split would leak near-twin frames). It still shares scenes, camera and label errors with train, and starts
only 0.33 s after it, so **val scores are optimistic**.

**How far is a vehicle?** The video does not say, so distance is estimated from size: reference length ×
focal length in pixels / longer side of the box, with an assumed 84° diagonal field of view (DJI-class
camera, same for all clips). At 1920×1080 a car is 27.5 px long at 200 m and 13.8 px at 400 m. One length
for everything was too crude, since a bus is not a scooter: labelled cars count as 4.5 m, trucks and
buses as 10 m, motorcycles as 2.0 m. A predicted box is always treated as a car. This stays an estimate:
truck lengths vary about two-fold, and oblique views shorten boxes.

## Labels

**Who labels first?** The obvious candidate, a COCO-trained YOLO11x, turned out to be almost blind from
straight above: on one `eval_far` frame (threshold 0.3) it found 1 vehicle, while the open-vocabulary
OWLv2 found 93. OWLv2, run on tiles, became the main labeller and YOLO11x the second opinion. A later
[comparison](docs/logs/compare_labellers.md) with OWLv2-large, Grounding DINO, LLMDet and YOLO-World kept
that choice: LLMDet found a few more vehicles but drew about ten times as many extra boxes, roughly half
of them junk, ten times slower. SAM 3 was out of reach (no access). Raw output stays in `data/labels/raw/`.

**The raw labels were messy**, and some of the mess could be removed automatically:

- One vehicle was a "car" in one frame and a "truck" in the next, so its whole track now votes.
- Small blobs were called "truck" (25 of 41 in `train_A`), so a truck must also be longer than its
  neighbours.
- Usual trackers lost the vehicles: at 3 frames/s a 14 px car often does not even overlap itself. A small
  custom tracker compensates camera motion and matches by distance in car lengths. It also rescues weak
  detections, fills short gaps and drops one-frame flickers.

**Then a person took over.** One reviewer went through the eval frames in Label Studio, deleting junk,
adding missed vehicles and fixing boxes ([full table](docs/logs/label_corrections.md)):

| 175 reviewed eval frames | removed | added | fixed | class changed |
|---|---|---|---|---|
| By hand | 490 | 1,603 | 66 | 34 |

The result is 5,395 ground-truth boxes: all 153 frames of `eval`, 10 of `eval_far` (one every 4 s) and 12
of `eval_far_oblique`. The last clip is crowded (one frame had 156 of 317 boxes beyond 400 m, which
scoring ignores), so for time it was stopped after 4.4 s of 11 s.

**What was not done: the training labels were not corrected by hand.** The task is sized at about 8
hours, and review time went to the eval ground truth first, because every number depends on it. To
measure what this costs, 3 random frames per train clip (12 of 277) were corrected: **25 % of the boxes
were wrong and 17 % of the vehicles were missing.** This is the weakest part of the work, since a missed
vehicle is learned as background, and val has the same errors.

**With more time, here is the shortcut**: spend hand work only where it changes something.

1. **Fix val first.** These 55 frames decide which model and threshold win, so their labels must be right.
2. **Fix a repeating mistake once**, not on every frame: a building labelled as a vehicle, a truck cut into
   pieces, two boxes on one scooter.
3. **Check every third training frame** (74 of 222, as neighbours look alike), worst clips first
   (`train_C`, `train_D`).
4. **Let the detector point at suspects.** It is sure of a vehicle but there is no box: probably missed. A
   box where it sees nothing: probably junk.
5. **Retrain on the checked frames**, same settings; compare on the new val, then one more run on eval.

## Training

**One class.** Three were considered, but the task only needs `vehicle`, and telling a car from a truck
on 14 px with so few parameters was an extra risk.

**Fitting the budget.** Even the smallest standard model, YOLO11n with 2.62M parameters, is five times
too big. It was cut to **425,754** (counted with `sum(p.numel() for p in model.parameters())`), 3.1 GFLOPs
at 640 ([config](configs/yolo11-vehicle.yaml)). Removed: the coarsest level (P5, stride 32) with its head,
the C2PSA attention block and the top-down P4 block. Narrowed: P4 from 128 to 96 channels. Simplified: one
class, and a box head without DFL, which also lifts the limit on box size. A finer stride-4 level was left
out, as far vehicles are still about 14 px in training tiles and it costs computation.

**Small and huge vehicles at once.** They range from about 10 to 600 px, so each frame is shown in two
ways: cut into 640 px tiles at full resolution (160 px overlap) for small ones, and shrunk whole to 640 for
those a tile would cut. That gives 4,531 train and 1,125 val images.

**Settings.** Start from COCO YOLO11n weights (matching channels copied), then 100 epochs, batch 16,
AdamW, cosine schedule, mosaic and flips, about an hour on a 4 GB laptop GPU. The best epoch by val, 89,
reached precision 0.76, recall 0.58 and mAP@0.5 0.64 on val tiles. No aerial datasets or weights trained
on them were used. Built on Ultralytics (AGPL-3.0). Weights were fitted on train only; the usual last step,
retraining the chosen model on train + val, **was not done**.

## Eval setup

**Here speed changed the plan.** The idea was to run the detector on the same tiles as in training. On a
4K frame that means 41 network runs: accurate (val AP@0.5 0.77), but 129 GFLOPs and 0.5 frames/s on a
laptop CPU (Ryzen 5 5600H, 4 threads), far too slow for a small board. One pass over the whole frame,
shrunk to a long side of 1920, gives up 6 points (0.71) for 8 times less computation: 16 GFLOPs, 5–6
frames/s on CPU and 44–48 on a laptop GPU. That is what is used. Smaller inputs lose too much (1280: 0.58,
960: 0.50; [details](docs/logs/compare_inference.md)). **Nothing was measured on a drone board.**

**The rules of scoring were then fixed, before the first run on eval** (`configs/inference.json`):
confidence 0.25 (best F1 on val), NMS IoU 0.5, a match needs IoU ≥ 0.5. A false alarm counts in the band
given by its own box size. Time to first detection runs from a vehicle's first box closer than 400 m to
its first matched frame.

**Eval stayed out of the choices**: checkpoint, epochs, input size and threshold come from val. Its frames
*were* seen while preparing data (comparing labellers, setting the oversized-"truck" threshold, choosing
the added clips).

## Results

The totals at the top hide big differences between clips:

| clip | band | GT boxes | detection rate (IoU 0.3) | precision | false alarms (per frame) | tracks found | mAP@0.5 |
|---|---|---|---|---|---|---|---|
| eval | 0–200 | 438 | 0.85 (0.92) | 0.60 | 246 (1.6) | 22 / 24 | 0.72 |
| eval_far | 0–200 | 576 | 0.41 (0.42) | 0.89 | 30 (3.0) | – | 0.59 |
| eval_far_oblique | 0–200 | 497 | 0.13 (0.14) | 0.88 | 9 (0.8) | 23 / 78 | 0.29 |
| eval_far | 200–400 | 863 | 0.25 (0.26) | 0.83 | 44 (4.4) | – | 0.44 |
| eval_far_oblique | 200–400 | 1,345 | 0.24 (0.25) | 0.94 | 20 (1.7) | 64 / 211 | 0.40 |

**The 0.85 belongs to one scene.** On the added clips even near vehicles are found far less often, and
large trucks and buses almost never.

**Far vehicles are simply missed.** Accepting looser boxes (IoU 0.3) barely helps, so the problem is not
box accuracy. Val had promised about 0.65 recall at 200–400 m; new scenes gave 0.24.

**What fools it** on `eval`: a road sign and a red umbrella ([analysis](docs/logs/evaluate_failures.md)).

Keep in mind: `eval_far_oblique` covers only 4.4 s, `eval_far` is too sparse for time to detection, and
ground truth started from the same model family as the training labels.

**Could it be better?** Two things were tried afterwards, with every choice made on val:

- *A second model, `v2_p2`*, adds the stride-4 level: 462,671 parameters, 4.4 GFLOPs
  ([config](configs/yolo11-vehicle-p2.yaml), [weights](weights/vehicle_det_p2.pt)). The rule was written
  before training: adopt it only if val AP at 200–400 m rises by at least 0.03 without losing overall. It
  rose by 0.023 (0.671 → 0.694; overall 0.714 → 0.749), so `v1` was kept. `v2_p2` was trained after the
  `v1` eval numbers were known.
- *Faster formats, ONNX and INT8* ([details](docs/logs/export_onnx.md)): INT8 at 1920 keeps val AP (0.714)
  and doubles CPU speed (6 → 11 frames/s); 30 frames/s needs input 960, where AP is 0.48.

**Then came a twist.** The second model was later run on eval, for information, with settings again from
val (threshold 0.26), and did better in several ways. Cells are 0–200 / 200–400 m (full tables:
[PyTorch](docs/logs/evaluate_p2.md), [ONNX](docs/logs/evaluate_p2_onnx.md),
[INT8](docs/logs/evaluate_p2_int8.md)).

| model | detection rate | precision | false alarms / min | first detection, s | mAP@0.5 | CPU frames/s |
|---|---|---|---|---|---|---|
| **`v1`, shipped** | 0.85 / 0.24 | 0.60 / 0.89 | 96 / 175 | 0.04 / 0.68 | 0.72 / 0.42 | 6 |
| `v2_p2` | 0.87 / 0.33 | 0.65 / 0.89 | 81 / 232 | 0.23 / 0.48 | 0.78 / 0.47 | 3 |
| `v2_p2` INT8 | 0.87 / 0.34 | 0.65 / 0.86 | 81 / 338 | 0.23 / 0.51 | 0.78 / 0.47 | 6 |

It finds more (74 against 64 of 211 far tracks) but raises more far false alarms, notices near vehicles
later and runs at half the speed. **`v1` is still the shipped model**: switching on these numbers would
mean choosing on eval.

## What next

**Decided against:** three classes; a third auto-labeller (much junk); AI label review (no gain in a
[trial](docs/logs/ai_review_pilot.md)); correcting the training labels and the other 17
`eval_far_oblique` frames (time); adding signs and umbrellas from eval as negatives (tuning on eval).

**Next steps, in order:** correct train and val labels as planned under Labels (the largest expected
gain); add varied clips (straight-down, trucks, empty background); track over the detector, so weak far
detections count; use full resolution only where needed; retrain the final model on train + val; test on
the real board and on a **new unseen clip**, `v2_p2` included.

## How to run

```bash
# Python 3.12, Linux, RTX 3050 Laptop; the video step needs ffmpeg
python -m venv .venv-linux && . .venv-linux/bin/activate
pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
python scripts/download_videos.py && python scripts/extract_frames.py   # frames are not in the repo
python scripts/evaluate.py && python scripts/make_media.py              # metrics, frames, video
python scripts/build_dataset.py && python scripts/train.py --name v1    # optional: retrain
```

## AI use

The Claude agent (Anthropic, Claude Code) was used throughout this task: it wrote the code and documentation, ran the experiments. The label review and the decisions were the author's.
