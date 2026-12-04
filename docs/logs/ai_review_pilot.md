# Trial: AI agent (Claude) checking the pre-annotation, eval_far_oblique, frame 58, 2026-12-04

One frame. The agent did not see the human labels before writing down its decisions. Candidates: 211
boxes from `tracked/` + 326 new ones from OWLv2 with tiles of 1/8 of the long side (score >= 0.12).
Looking at enlarged crops, the agent rejected 24 of the original boxes and accepted 143 new ones.
Reference: the submitted human labels (317 boxes, started from the same 211 boxes, so the comparison is
biased in their favour). Nothing was changed in Label Studio.

IoU >= 0.5, human boxes found / extra boxes:

| variant | 0-200 m (43) | 200-400 m (118) | >400 m (156) |
|---|---|---|---|
| model pre-annotation | 40 / 6 | 101 / 20 | 39 / 5 |
| + candidates >= 0.2, unchecked | 42 / 14 | 111 / 42 | 55 / 27 |
| agent check | 41 / 8 | 107 / 40 | 72 / 62 |

Conclusions:
- In the metric bands (0-400 m) the agent check is no better than a plain 0.2 threshold: 148 vs 153
  found, 48 vs 56 extra. Not worth the cost (12 sheets of crops per frame).
- The agent only gains beyond 400 m, and those boxes do not count in the metrics.
- 156 of the 317 human boxes are beyond 400 m (< 13.8 px). Of the 137 the model missed, 117 are there.
- Some "extra" boxes may be real vehicles the human missed; not checked.
