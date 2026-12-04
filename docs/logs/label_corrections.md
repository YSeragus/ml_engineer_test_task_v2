# Label corrections (rule 2)

Model output = step 3 merge of OWLv2 + YOLO11x. Automatic = tracker cleaning (step 4a). Manual = human review in Label Studio. Counted by one-to-one IoU matching per frame (IoU >= 0.9 unchanged, 0.5-0.9 fixed, unmatched = added / removed; relabelled = class changed).
Eval clips: only the frames a human reviewed (they are the ground truth). Train clips: all frames, automatic stage only (training labels are not hand-corrected; see the audit below).

| clip | frames | model output | auto removed / added / fixed / relabelled | manual removed / added / fixed / relabelled | final | total removed / added / fixed / relabelled |
|---|---|---|---|---|---|---|
| train_A | 58 | 1997 | 30 | 392 | 12 | 359 | 0 | 0 | 0 | 0 | 2359 | 30 | 392 | 12 | 359 |
| train_B | 94 | 1242 | 22 | 319 | 7 | 100 | 0 | 0 | 0 | 0 | 1539 | 22 | 319 | 7 | 100 |
| train_C | 51 | 1780 | 74 | 261 | 46 | 264 | 0 | 0 | 0 | 0 | 1967 | 74 | 261 | 46 | 264 |
| train_D | 74 | 5563 | 140 | 1717 | 135 | 1052 | 0 | 0 | 0 | 0 | 7140 | 140 | 1717 | 135 | 1052 |
| eval | 153 reviewed | 471 | 10 | 35 | 9 | 31 | 73 | 15 | 2 | 1 | 438 | 55 | 22 | 19 | 15 |
| eval_far | 10 reviewed | 1000 | 19 | 346 | 10 | 34 | 153 | 282 | 22 | 14 | 1456 | 54 | 510 | 29 | 29 |
| eval_far_oblique | 12 reviewed | 2015 | 9 | 453 | 14 | 83 | 264 | 1306 | 42 | 19 | 3501 | 110 | 1596 | 51 | 56 |
| **all** | | 14068 | 304 | 3523 | 233 | 1923 | 490 | 1603 | 66 | 34 | 18400 | 485 | 4817 | 299 | 1875 |

## Train label audit (Label Studio, random frames; the training labels are not changed)

| clip | frames | automatic labels | wrong boxes (removed) | missed vehicles (added) | fixed | relabelled | reviewed |
|---|---|---|---|---|---|---|---|
| train_A | 3 | 121 | 15 (12%) | 17 | 2 | 0 | 123 |
| train_B | 3 | 36 | 6 (17%) | 4 | 1 | 0 | 34 |
| train_C | 3 | 136 | 48 (35%) | 14 | 13 | 1 | 102 |
| train_D | 3 | 321 | 85 (26%) | 58 | 14 | 9 | 294 |
| **all** | 12 | 614 | 154 (25%) | 93 (17% of vehicles) | 30 | 10 | 553 |
