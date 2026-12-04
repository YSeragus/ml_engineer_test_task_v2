# Auto-labeller comparison (side experiment)

3 frames per clip, same tiler for all models, IoU >= 0.3 one-to-one.
recall = share of confirmed reference boxes found; extra = boxes not matching any reference box (real misses of the reference or junk: see galleries).

| model | s/frame | peak GPU GB |
|---|---|---|
| owlv2 | 2.3 | 0.70 |
| owlv2_large | 8.5 | 1.21 |
| llmdet | 23.1 | 2.83 |
| gdino_base | 5.2 | 2.15 |
| gdino_tiny | 4.2 | 1.92 |
| yoloworld | 1.4 | 0.65 |

| model | thr | train_A recall / extra | train_B recall / extra | train_C recall / extra | train_D recall / extra | eval recall / extra | eval_far recall / extra | eval_far_oblique recall / extra | all recall / extra |
|---|---|---|---|---|---|---|---|---|---|
| owlv2 | 0.2 | 0.91 / 43 | 0.79 / 12 | 0.86 / 21 | 0.93 / 170 | 1.00 / 1 | 0.96 / 142 | 0.92 / 461 | 0.92 / 850 |
| owlv2 | 0.3 | 0.90 / 0 | 0.68 / 0 | 0.81 / 8 | 0.79 / 10 | 1.00 / 0 | 0.80 / 6 | 0.75 / 18 | 0.78 / 42 |
| owlv2 | 0.4 | 0.30 / 0 | 0.37 / 0 | 0.67 / 7 | 0.41 / 1 | 0.86 / 0 | 0.07 / 0 | 0.34 / 0 | 0.34 / 8 |
| owlv2_large | 0.2 | 0.91 / 37 | 0.84 / 44 | 0.86 / 14 | 0.91 / 157 | 1.00 / 1 | 0.97 / 209 | 0.91 / 667 | 0.91 / 1129 |
| owlv2_large | 0.3 | 0.90 / 5 | 0.68 / 6 | 0.80 / 11 | 0.75 / 20 | 1.00 / 1 | 0.73 / 35 | 0.68 / 133 | 0.72 / 211 |
| owlv2_large | 0.4 | 0.30 / 0 | 0.32 / 0 | 0.46 / 7 | 0.27 / 3 | 1.00 / 1 | 0.06 / 3 | 0.12 / 5 | 0.19 / 19 |
| llmdet | 0.2 | 0.94 / 194 | 0.97 / 149 | 0.81 / 39 | 0.88 / 315 | 1.00 / 46 | 0.97 / 359 | 0.93 / 540 | 0.92 / 1642 |
| llmdet | 0.3 | 0.90 / 58 | 0.89 / 40 | 0.77 / 8 | 0.80 / 87 | 1.00 / 16 | 0.93 / 120 | 0.82 / 152 | 0.84 / 481 |
| llmdet | 0.4 | 0.79 / 16 | 0.76 / 13 | 0.72 / 2 | 0.50 / 16 | 0.86 / 5 | 0.72 / 40 | 0.53 / 40 | 0.60 / 132 |
| gdino_base | 0.2 | 0.91 / 54 | 0.89 / 33 | 0.84 / 28 | 0.89 / 164 | 1.00 / 3 | 0.95 / 237 | 0.86 / 239 | 0.89 / 758 |
| gdino_base | 0.3 | 0.88 / 13 | 0.76 / 7 | 0.81 / 8 | 0.71 / 39 | 1.00 / 1 | 0.85 / 47 | 0.57 / 23 | 0.69 / 138 |
| gdino_base | 0.4 | 0.84 / 4 | 0.50 / 0 | 0.76 / 4 | 0.43 / 11 | 1.00 / 0 | 0.60 / 7 | 0.28 / 1 | 0.45 / 27 |
| gdino_tiny | 0.2 | 0.96 / 128 | 0.92 / 126 | 0.83 / 45 | 0.79 / 175 | 1.00 / 11 | 0.86 / 327 | 0.84 / 269 | 0.85 / 1081 |
| gdino_tiny | 0.3 | 0.94 / 27 | 0.84 / 25 | 0.80 / 16 | 0.54 / 32 | 1.00 / 3 | 0.74 / 66 | 0.52 / 28 | 0.63 / 197 |
| gdino_tiny | 0.4 | 0.85 / 3 | 0.61 / 4 | 0.73 / 4 | 0.26 / 5 | 0.86 / 1 | 0.47 / 12 | 0.26 / 2 | 0.39 / 31 |
| yoloworld | 0.05 | 0.84 / 8 | 0.87 / 22 | 0.86 / 9 | 0.64 / 87 | 1.00 / 4 | 0.71 / 64 | 0.56 / 27 | 0.65 / 221 |
| yoloworld | 0.1 | 0.79 / 3 | 0.82 / 6 | 0.82 / 7 | 0.47 / 24 | 1.00 / 1 | 0.66 / 35 | 0.38 / 10 | 0.53 / 86 |
| yoloworld | 0.2 | 0.70 / 1 | 0.68 / 2 | 0.78 / 4 | 0.34 / 8 | 1.00 / 0 | 0.48 / 9 | 0.23 / 0 | 0.39 / 24 |

owlv2 @ 0.3: extra 42, missed confirmed 228 (galleries show a random 96)

owlv2_large @ 0.3: extra 211, missed confirmed 284 (galleries show a random 96)

llmdet @ 0.3: extra 481, missed confirmed 164 (galleries show a random 96)

gdino_base @ 0.3: extra 138, missed confirmed 319 (galleries show a random 96)

gdino_tiny @ 0.3: extra 197, missed confirmed 384 (galleries show a random 96)

yoloworld @ 0.1: extra 86, missed confirmed 487 (galleries show a random 96)
