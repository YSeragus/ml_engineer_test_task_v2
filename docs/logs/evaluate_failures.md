# Failure analysis on eval (2026-12-04, after the final measurement)

Description for the README only. Under rule 1 nothing in the model or settings is changed because of
these observations. Threshold 0.25, IoU 0.5; all predictions are counted here, including those beyond
400 m (which the metrics ignore), so the numbers differ from the FPs in `evaluate.md`.

| clip | matched | inaccurate box (IoU 0.1-0.5) | duplicate | no labelled vehicle there |
|---|---|---|---|---|
| eval | 373 | 68 | 11 | 259 |
| eval_far | 450 | 23 | 0 | 70 |
| eval_far_oblique | 434 | 28 | 0 | 30 |

Vehicles found by size of the ground-truth box (long side in the original frame):

| clip | < 30 px | 30-100 px | 100-250 px | > 250 px |
|---|---|---|---|---|
| eval | - | 0 / 1 | 54 / 58 | 319 / 379 |
| eval_far | 2 / 50 | 434 / 1318 | 13 / 83 | 1 / 5 |
| eval_far_oblique | 397 / 3100 | 37 / 390 | 0 / 11 | - |

Crops of `eval` false positives (a sample of 32 of 259): the road sign "VENTAS" (static, repeats over
many frames), a person with a red umbrella, small spots among stones (12-25 px, beyond 400 m, so not in
the metrics). On near vehicles a box sometimes covers only part of the body. Large vehicles (trucks,
buses) on `eval_far` and `eval_far_oblique` are almost never found.
