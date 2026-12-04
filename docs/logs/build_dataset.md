# Training dataset (YOLO, one class vehicle)

tile 640px, overlap 160px, min visible 0.4, min long side 3.0px, empty tiles kept 20%, global view on; eval clips not used.

| clip | split | frames | boxes_in_frames | tiles | empty_kept | empty_skipped | tile_boxes | cut_dropped | global | global_boxes | global_small_dropped |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train_A | train | 47 | 1949 | 376 | 0 | 0 | 4112 | 90 | 47 | 1768 | 181 |
| train_A | val | 11 | 410 | 88 | 0 | 0 | 765 | 18 | 11 | 371 | 39 |
| train_B | train | 75 | 1196 | 1250 | 392 | 1750 | 2552 | 235 | 75 | 944 | 252 |
| train_B | val | 19 | 343 | 365 | 114 | 395 | 737 | 69 | 19 | 288 | 55 |
| train_C | train | 41 | 1755 | 821 | 201 | 819 | 3705 | 904 | 41 | 1755 | 0 |
| train_C | val | 10 | 212 | 121 | 88 | 279 | 481 | 33 | 10 | 212 | 0 |
| train_D | train | 59 | 5192 | 1862 | 113 | 498 | 10410 | 1818 | 59 | 5192 | 0 |
| train_D | val | 15 | 1948 | 496 | 30 | 104 | 3917 | 563 | 15 | 1948 | 0 |
| **all** | train | 222 | 10092 | 4309 | 706 | 3067 | 20779 | 3047 | 222 | 9659 | 433 |
| **all** | val | 55 | 2913 | 1070 | 232 | 778 | 5900 | 683 | 55 | 2819 | 94 |

Box long side in the training images, px (p10 / p50 / p90 / max):

- global / train: n=9659, 5 / 10 / 26 / 106
- global / val: n=2819, 5 / 8 / 18 / 104
- tile / train: n=20779, 15 / 56 / 150 / 616
- tile / val: n=5900, 18 / 46 / 103 / 623

Images: train 4531, val 1125.
