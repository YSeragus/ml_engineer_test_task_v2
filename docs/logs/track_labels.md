# Tracker-based label cleaning

gates 2.0/5.0/0.7 car lengths, max gap 2, low conf 0.15, keep single >= 0.5, size tol 0.3, class share 0.7

| clip | merged in | removed (short track) | recovered | interp | size fixed | out | tracks | flagged boxes | relabelled by vote | class_mixed tracks | relabelled by size | class_size tracks | car | truck | motorcycle | 0-200 | 200-400 | >400 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train_A | 1997 | 30 | 271 | 121 | 15 | 2359 | 209 | 1077 | 229 | 17 | 425 | 35 | 2185 | 174 | 0 | 15 | 1457 | 887 |
| train_B | 1242 | 14 | 165 | 146 | 16 | 1539 | 177 | 562 | 125 | 13 | 34 | 45 | 1325 | 210 | 4 | 374 | 650 | 515 |
| train_C | 1780 | 4 | 28 | 163 | 118 | 1967 | 192 | 741 | 282 | 35 | 117 | 34 | 1277 | 690 | 0 | 1031 | 850 | 86 |
| train_D | 5563 | 46 | 1183 | 440 | 234 | 7140 | 456 | 3135 | 1351 | 83 | 244 | 50 | 3185 | 213 | 3742 | 6551 | 570 | 19 |
| eval | 471 | 7 | 5 | 27 | 13 | 496 | 39 | 72 | 36 | 2 | 0 | 0 | 441 | 46 | 9 | 496 | 0 | 0 |
| eval_far | 19186 | 145 | 5594 | 1058 | 265 | 25693 | 1258 | 14687 | 1000 | 63 | 620 | 81 | 24009 | 1633 | 51 | 9742 | 15625 | 326 |
| eval_far_oblique | 9697 | 22 | 2344 | 524 | 108 | 12543 | 559 | 3487 | 393 | 20 | 234 | 53 | 12186 | 355 | 2 | 2491 | 7288 | 2764 |

track_vis colours: green orig, blue recovered, magenta interp, yellow size_fixed, red removed.
