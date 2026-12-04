# Merge of raw auto-labels (owl>=0.3, yolo>=0.35, match IoU>=0.4, aspect<=4.5, size slack x1.5)

| clip | frames | raw owl>=thr | raw yolo>=thr | both | owl only | yolo only | size-dropped | group-dropped | kept | kept/frame | size range, m as car | 0-200 | 200-400 | >400 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train_A | 58 | 1954 | 194 | 805 | 1190 | 2 | 12 | 10 | 1997 | 34.4 | 66-855 (both) | 11 | 1234 | 752 |
| train_B | 94 | 916 | 641 | 972 | 222 | 48 | 13 | 24 | 1242 | 13.2 | 36-1412 (both) | 300 | 525 | 417 |
| train_C | 51 | 1553 | 1612 | 1385 | 155 | 240 | 9 | 219 | 1780 | 34.9 | 10-535 (both) | 860 | 785 | 135 |
| train_D | 74 | 5247 | 1318 | 1983 | 3455 | 125 | 46 | 383 | 5563 | 75.2 | 18-471 (both) | 5001 | 528 | 34 |
| eval | 153 | 450 | 126 | 111 | 329 | 31 | 7 | 0 | 471 | 3.1 | 15-146 (both) | 471 | 0 | 0 |
| eval_far | 191 | 19027 | 363 | 1997 | 17120 | 69 | 234 | 94 | 19186 | 100.5 | 11-430 (both) | 8192 | 10500 | 494 |
| eval_far_oblique | 57 | 9100 | 2337 | 5856 | 3814 | 27 | 114 | 280 | 9697 | 170.1 | 43-1168 (both) | 2002 | 5848 | 1847 |

Colours in runs/labeling/merge_vis: green = both models, blue = OWLv2 only, orange = YOLO only.
