# Distance probe (yolo11x.pt, SAHI 640px, conf 0.3, 6 frames/clip)

| name | res | fps | dur | px200 | px400 | boxes | d_p10 | d_med | d_p90 | n_0_200 | n_200_400 | n_gt400 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train_A | 1920x1080 | 29.97 | 19.2 | 25 | 12 | 47 | 237 | 290 | 326 | 3 | 43 | 1 |
| train_B | 3840x2160 | 24.00 | 31.2 | 50 | 25 | 48 | 118 | 223 | 363 | 23 | 20 | 5 |
| train_C | 3840x2160 | 23.98 | 16.9 | 50 | 25 | 189 | 42 | 126 | 245 | 131 | 57 | 1 |
| train_D | 3840x2160 | 29.97 | 24.5 | 50 | 25 | 115 | 40 | 71 | 110 | 113 | 2 | 0 |
| eval | 2160x3840 | 30.00 | 30.6 | 50 | 25 | 8 | 25 | 43 | 57 | 8 | 0 | 0 |
| eval_far | 4096x2160 | 25.00 | 38.1 | 53 | 27 | 12 | 17 | 155 | 179 | 11 | 1 | 0 |

Distance model: d = 4.5 m * f_px / max(box_w, box_h), f_px = (W_long/2)/tan(82°/2). 200 m ≈ 25 px at 1920, ≈ 50 px at 3840, ≈ 53 px at 4096.

## Finding 1 — COCO YOLO11x is nearly blind on nadir (straight-down) views

Mid frame, SAHI 640 px tiles, vehicle classes only:

| clip | view | YOLO11x conf≥0.05 | YOLO11x conf≥0.3 | OWLv2 conf≥0.3 |
|---|---|---|---|---|
| eval | nadir, ~25 m | 0 (red car fills ¼ of the frame) | 0 | 1 (correct) |
| eval_far | nadir, ~200 m | 17 | 1 | 93 |
| train_A | oblique/high | 23 | 11 | 30 |
| train_D | top-down, close | 67 | 18 | 34 |

At nadir, COCO calls cars "train", "cell phone", "traffic light". → OWLv2 (tiled) must be the primary
labeller for nadir clips; YOLO11x is still useful as the second opinion on oblique clips.

## Finding 2 — eval_far sits *on* the 200 m boundary, not inside 200–400

OWLv2 conf≥0.3 on eval_far mid frame: box long side p10/50/90 = 42/55/69 px → d = 154/192/250 m;
57 boxes in 0–200, 36 in 200–400. All cars are physically at about the same range (nadir, flat
interchange); the split into bands comes from car size/orientation noise (±20 %), not from real range.

## Finding 3 — eval is close only, few objects

OWLv2 over 16 frames of eval: 1–6 vehicles per frame, all 17–71 m. Main car ≈ 400 px → 25 m.

## Candidate 9699768 (backup far clip)

1920×1080, 23.98 fps, 11.3 s, oblique view along a highway. OWLv2 conf≥0.3, 3 frames:
n = 88/74/73, d median 222/222/239 m, 200–400 band: 46/50/45 boxes, 0–200: 35/23/23.
Real range gradient (near cars at the bottom, far at the top). Cars near the horizon are missed by
OWLv2 at 1080p — labelling there needs care.

## Decision (after the probe)

* FOV changed from "82° along the long side" to **84° diagonal** (DJI spec convention) → ~76° along the
  long side for 16:9, ~77° for 4096×2160. All distances above grow by ~×1.09–1.11:
  eval_far median ≈ 209 m, eval_far_oblique median ≈ 245–265 m, eval ≈ 28 m.
* Far band evaluated on **both** added clips: `eval_far_oblique` (9699768, primary for 200–400 m,
  real range gradient) and `eval_far` (5356780, nadir at the boundary, reported as a separate row).
* OWLv2 becomes the primary auto-labeller on nadir clips; YOLO11x+SAHI is the second model.
