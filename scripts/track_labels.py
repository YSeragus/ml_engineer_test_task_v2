"""Step 4a: automatic label cleaning with a tracker, and review flags for the manual pass.

    python scripts/track_labels.py [--clips ...] [--vis 3]

Reads  data/labels/merged/<clip>.csv (step 3) and data/labels/raw/owlv2/<clip>.csv (low-score boxes)
Writes data/labels/tracked/<clip>.csv          cleaned labels with track ids, status and review flags
       data/labels/tracked/<clip>_removed.csv  boxes this step dropped, with the reason
       docs/logs/track_labels.md               per-clip counts

Why a custom tracker and not ultralytics/supervision ByteTrack: training frames are sampled at 3 fps
from a moving drone, and cars in train_A are ~14 px long. Between two sampled frames the same car
often has IoU = 0 with itself, so an IoU tracker fragments everything. Here:
  * camera motion between consecutive sampled frames is estimated (LK optical flow on background
    corners + RANSAC partial affine; moving cars are outliers) and applied to every track;
  * association is Hungarian on centre distance measured in car lengths (box long side), after the
    camera warp and a constant-velocity step; size ratio gated;
  * two passes as in ByteTrack: confirmed boxes (merged labels) first, then still-unmatched tracks
    may pick up a low-score OWLv2 box (0.15 .. owl threshold) -> status "recovered".

What it changes:
  removed   tracks with a single hit that only one model saw with score < --keep-single
            ("short_track": a vehicle visible in one sampled frame only is rare; a flicker is common)
  added     recovered low-score boxes; gaps of <= --max-gap frames inside a track filled with the
            predicted box -> status "interp"
  fixed     long side deviates > 30 % from the track's running median -> box resized to the median
            around the same centre -> status "size_fixed"
  relabel   one class per track by a weighted vote of its detected boxes (orig, size_fixed, recovered;
            interp boxes are copies and do not vote). A box votes for the class its labelling model
            gave it, with that model's score as weight: YOLO's score for "both"/"yolo" boxes (merge
            takes the class of a matched pair from YOLO), OWLv2's for OWLv2-only boxes. Per-box classes
            flicker (car <-> truck on 20 px boxes); a vehicle does not change class.
  size check  the voted class is then checked against the size of the neighbours: per box, long side /
            median long side of the --size-nn nearest "car" boxes of the same frame (nearest in the
            image, so they sit at about the same range even in oblique views); per track, the median
            of that ratio. A truck (10 m) should be ~2x a car (4.5 m), a motorcycle ~0.45x.
            truck with ratio < --truck-min  -> relabelled car (OWLv2 calls small blobs "truck");
            flag "class_size": those relabelled, trucks below --truck-sure or above --truck-max (an
            18 m lorry is 4x a car; bigger is a box over a road or a group of vehicles), motorcycles above
            --moto-max, cars above --car-max (a truck labelled car, or a box over several vehicles).
            Frames with fewer than --size-nn + 1 cars give no ratio; a track with none keeps its class.
Review flags: a track is "confirmed" when it has >= --confirm-len boxes and at least one of them was
found by both models or has score >= --keep-single. Boxes of confirmed tracks get no flag (a vehicle
followed over >1 s is not a flicker, even if only OWLv2 saw it); boxes of other tracks are flagged
(single_model, near_thr, recovered, interp, short_track / unconfirmed_track), and every size_fixed
box is flagged. Independently of that, every box of a track whose winning class has less than
--class-share of the vote weight is flagged "class_mixed" (look at the class by hand). The manual viewer (step 4b) walks the frames with the most flags first.
Gates were set on train_A (median track length 2 -> 8 frames when gate 1.0/2.5 -> 2.0/5.0).
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from distance import TO_CLASS, band_of, distance_m  # noqa: E402
from merge_labels import aspect, iou_matrix  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MERGED = ROOT / "data" / "labels" / "merged"
RAW_OWL = ROOT / "data" / "labels" / "raw" / "owlv2"
OUT = ROOT / "data" / "labels" / "tracked"
COLS = ["clip", "frame_idx", "x1", "y1", "x2", "y2", "label", "source", "score_owl", "score_yolo",
        "track_id", "status", "flags", "dist_m", "band"]


# ------------------------------------------------------------------------------- camera motion
def camera_motion(prev_gray, gray, scale):
    """2x3 affine mapping full-res points of the previous frame to the current one."""
    pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=800, qualityLevel=0.01, minDistance=8)
    if pts is None or len(pts) < 20:
        return np.eye(2, 3)
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None, winSize=(21, 21), maxLevel=4)
    ok = st.ravel() == 1
    if ok.sum() < 20:
        return np.eye(2, 3)
    A, inl = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if A is None:
        return np.eye(2, 3)
    A = A.copy()
    A[:, 2] /= scale  # translation back to full resolution (rotation/scale are resolution-free)
    return A


def warp_pts(A, p):
    return p @ A[:, :2].T + A[:, 2]


# ------------------------------------------------------------------------------------- tracker
class Track:
    _next = 0

    def __init__(self, k, box):
        Track._next += 1
        self.id = Track._next
        self.obs = {k: box}          # frame position -> box (x1,y1,x2,y2)
        self.last = box.copy()
        self.vel = np.zeros(2)       # px per sampled frame, in current-frame coordinates
        self.miss = 0

    def predict(self, A):
        """Warp the last box by camera motion, then add own velocity."""
        c = np.array([(self.last[0] + self.last[2]) / 2, (self.last[1] + self.last[3]) / 2])
        s = float(np.sqrt(abs(np.linalg.det(A[:, :2]))))
        w, h = (self.last[2] - self.last[0]) * s, (self.last[3] - self.last[1]) * s
        c = warp_pts(A, c[None])[0]
        self.vel = A[:, :2] @ self.vel
        c = c + self.vel
        self.last = np.array([c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2])
        return self.last

    def update(self, k, box):
        pc = (self.last[:2] + self.last[2:]) / 2            # predicted centre
        bc = (box[:2] + box[2:]) / 2
        self.vel = 0.5 * self.vel + 0.5 * (self.vel + (bc - pc)) if self.miss == 0 else self.vel
        self.obs[k] = box
        self.last = box.copy()
        self.miss = 0


def assoc_cost(pred, dets, first_hit):
    """Centre distance in units of the track's long side; inf where size ratio is implausible."""
    if not len(pred) or not len(dets):
        return np.zeros((len(pred), len(dets)))
    pc = (pred[:, :2] + pred[:, 2:]) / 2
    dc = (dets[:, :2] + dets[:, 2:]) / 2
    pl = np.maximum(pred[:, 2] - pred[:, 0], pred[:, 3] - pred[:, 1])
    dl = np.maximum(dets[:, 2] - dets[:, 0], dets[:, 3] - dets[:, 1])
    cost = np.linalg.norm(pc[:, None] - dc[None], axis=2) / np.maximum(pl[:, None], 4.0)
    ratio = np.maximum(pl[:, None], dl[None]) / np.maximum(np.minimum(pl[:, None], dl[None]), 1e-6)
    cost[ratio > 1.8] = np.inf
    return cost


def hungarian(cost, gate):
    if not cost.size:
        return []
    c = np.where(np.isfinite(cost), cost, 1e6)
    r, cc = linear_sum_assignment(c)
    return [(i, j) for i, j in zip(r, cc) if cost[i, j] <= gate[i]]


# ---------------------------------------------------------------------------------------- main
def run_clip(clip, frs, a):
    W, H = int(frs[0]["width"]), int(frs[0]["height"])
    keys = [int(f["frame_idx"]) for f in frs]
    pos = {k: i for i, k in enumerate(keys)}

    merged = defaultdict(list)
    with open(MERGED / f"{clip}.csv", newline="") as f:
        for r in csv.DictReader(f):
            merged[int(r["frame_idx"])].append(r)
    low = defaultdict(list)  # low-score OWLv2 boxes not already in merged
    with open(RAW_OWL / f"{clip}.csv", newline="") as f:
        for r in csv.DictReader(f):
            s = float(r["score"])
            if a.low_conf <= s < a.owl_conf:
                low[int(r["frame_idx"])].append(r)

    # size range of the clip, from merged labels (same plausibility rule as step 3)
    # (box size read as a car, as in merge_labels: the class is not settled before the vote)
    dists = [distance_m(float(r["x2"]) - float(r["x1"]), float(r["y2"]) - float(r["y1"]), W, H)
             for rs in merged.values() for r in rs]
    dmin, dmax = (np.percentile(dists, 1), np.percentile(dists, 99)) if dists else (0, np.inf)

    tracks, done = [], []
    det_info = {}  # (pos, track_id) -> row dict (merged or recovered)
    prev_gray, scale = None, a.flow_px / max(W, H)
    for p, (k, fr) in enumerate(zip(keys, frs)):
        gray = cv2.cvtColor(cv2.resize(cv2.imread(str(ROOT / fr["path"])), None, fx=scale, fy=scale),
                            cv2.COLOR_BGR2GRAY)
        A = camera_motion(prev_gray, gray, scale) if prev_gray is not None else np.eye(2, 3)
        prev_gray = gray

        hi_rows = merged.get(k, [])
        hi = np.array([[float(r[c]) for c in ("x1", "y1", "x2", "y2")] for r in hi_rows]).reshape(-1, 4)
        pred = np.array([t.predict(A) for t in tracks]).reshape(-1, 4)
        gate = np.array([a.gate_new if len(t.obs) == 1 else a.gate for t in tracks])

        m1 = hungarian(assoc_cost(pred, hi, None), gate)
        used_t, used_d = {i for i, _ in m1}, {j for _, j in m1}
        for i, j in m1:
            tracks[i].update(p, hi[j])
            det_info[(p, tracks[i].id)] = dict(hi_rows[j], status="orig")

        # second pass: unmatched tracks <- low-score OWLv2 boxes (plausible shape/size, not on a hi box)
        lo_rows = low.get(k, [])
        lo = np.array([[float(r[c]) for c in ("x1", "y1", "x2", "y2")] for r in lo_rows]).reshape(-1, 4)
        if len(lo):
            okshape = aspect(lo) <= a.max_aspect
            d = np.array([distance_m(b[2] - b[0], b[3] - b[1], W, H) for b in lo])
            okshape &= (d >= dmin) & (d <= dmax)
            if len(hi):
                okshape &= iou_matrix(lo, hi).max(1) < 0.3
            idx = np.where(okshape)[0]
            lo, lo_rows = lo[idx], [lo_rows[i] for i in idx]
        rest = [i for i in range(len(tracks)) if i not in used_t]
        if rest and len(lo):
            m2 = hungarian(assoc_cost(pred[rest], lo, None), np.full(len(rest), a.gate_low))
            for ii, j in m2:
                i = rest[ii]
                tracks[i].update(p, lo[j])
                r = lo_rows[j]
                det_info[(p, tracks[i].id)] = dict(clip=clip, frame_idx=k, x1=r["x1"], y1=r["y1"], x2=r["x2"],
                                                   y2=r["y2"], label=TO_CLASS[r["label"]], source="owlv2",
                                                   score_owl=r["score"], score_yolo="", status="recovered")
                used_t.add(i)

        for j in range(len(hi)):
            if j not in used_d:
                t = Track(p, hi[j])
                tracks.append(t)
                det_info[(p, t.id)] = dict(hi_rows[j], status="orig")
        keep = []
        for i, t in enumerate(tracks):
            if i not in used_t and p not in t.obs:
                t.miss += 1
            (done if t.miss > a.max_gap else keep).append(t)
        tracks = keep
    done += tracks

    rows, removed, vote = [], [], dict(relabelled=0, mixed_tracks=0)
    for t in done:
        ps = sorted(t.obs)
        infos = [det_info[(p, t.id)] for p in ps]
        n_orig = sum(1 for r in infos if r["status"] == "orig")
        # --- remove: single-hit tracks seen by one model only, low score
        if len(ps) == 1:
            r = infos[0]
            best = max(float(r["score_owl"] or 0), float(r["score_yolo"] or 0))
            if r["source"] != "both" and best < a.keep_single:
                removed.append(dict(r, reason="short_track"))
                continue
        if n_orig == 0:
            continue
        boxes = {p: np.array(t.obs[p], dtype=float) for p in ps}
        # --- add: interpolate short gaps (linear in image coordinates; gaps are <= max_gap frames)
        out = {p: dict(r) for p, r in zip(ps, infos)}
        for p0, p1 in zip(ps[:-1], ps[1:]):
            for q in range(p0 + 1, p1):
                w = (q - p0) / (p1 - p0)
                boxes[q] = (1 - w) * boxes[p0] + w * boxes[p1]
                out[q] = dict(out[p0], frame_idx=keys[q], source="track", score_owl="", score_yolo="",
                              status="interp")
        # --- fix: size outliers against the running median of the long side
        qs = sorted(boxes)
        L = np.array([max(boxes[q][2] - boxes[q][0], boxes[q][3] - boxes[q][1]) for q in qs])
        if len(qs) >= 3:
            for n, q in enumerate(qs):
                win = slice(max(0, n - 2), n + 3)
                med = np.median(L[win])
                if abs(L[n] / med - 1) > a.size_tol and out[q]["status"] == "orig":
                    nb = [boxes[qs[m]] for m in range(*win.indices(len(qs))) if m != n]
                    mw = np.median([b[2] - b[0] for b in nb]); mh = np.median([b[3] - b[1] for b in nb])
                    c = (boxes[q][:2] + boxes[q][2:]) / 2
                    boxes[q] = np.array([c[0] - mw / 2, c[1] - mh / 2, c[0] + mw / 2, c[1] + mh / 2])
                    out[q]["status"] = "size_fixed"
        # --- relabel: one class per track, score-weighted vote of the detected boxes
        w_cls = defaultdict(float)
        for r in infos:
            w_cls[r["label"]] += float((r["score_owl"] if r["source"] == "owlv2" else r["score_yolo"]) or 0)
        cls = max(w_cls, key=w_cls.get)
        mixed = w_cls[cls] < a.class_share * sum(w_cls.values())
        vote["mixed_tracks"] += mixed
        vote["relabelled"] += sum(1 for q in qs if out[q]["label"] != cls)
        short = len(ps) <= 2
        confirmed = len(ps) >= a.confirm_len and any(
            r["source"] == "both" or max(float(r["score_owl"] or 0), float(r["score_yolo"] or 0)) >= a.keep_single
            for r in infos)
        for q in qs:
            r, b = out[q], np.clip(boxes[q], 0, [W, H, W, H])
            so, sy = float(r["score_owl"] or 0), float(r["score_yolo"] or 0)
            flags = []  # reasons to look at this box by hand; empty for boxes in a confirmed track
            if not confirmed:
                if r["source"] in ("owlv2", "yolo"):
                    flags.append("single_model")
                    thr = a.owl_conf if r["source"] == "owlv2" else a.yolo_conf
                    if max(so, sy) < thr + 0.1:
                        flags.append("near_thr")
                if r["source"] == "track" or r["status"] == "recovered":
                    flags.append(r["status"])
                flags.append("short_track" if short else "unconfirmed_track")
            if r["status"] == "size_fixed":
                flags.append("size_fixed")
            if mixed:
                flags.append("class_mixed")
            d = distance_m(b[2] - b[0], b[3] - b[1], W, H, cls)
            rows.append(dict(clip=clip, frame_idx=keys[q], x1=f"{b[0]:.1f}", y1=f"{b[1]:.1f}", x2=f"{b[2]:.1f}",
                             y2=f"{b[3]:.1f}", label=cls, source=r["source"], score_owl=r["score_owl"],
                             score_yolo=r["score_yolo"], track_id=t.id, status=r["status"],
                             flags=";".join(flags), dist_m=f"{d:.1f}", band=band_of(d)))
    vote.update(size_check(rows, W, H, a))
    rows.sort(key=lambda r: (int(r["frame_idx"]), r["track_id"]))
    return rows, removed, len(done), vote


def size_check(rows, W, H, a):
    """Relabel/flag tracks whose class does not fit their size next to the cars around them (in place)."""
    by_frame = defaultdict(list)
    for r in rows:
        by_frame[r["frame_idx"]].append(r)
    ratios = defaultdict(list)
    for rs in by_frame.values():
        b = np.array([[float(r[c]) for c in ("x1", "y1", "x2", "y2")] for r in rs])
        L = np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])
        c = (b[:, :2] + b[:, 2:]) / 2
        car = np.array([r["label"] == "car" for r in rs])
        if car.sum() < a.size_nn + 1:
            continue
        for i, r in enumerate(rs):
            m = car.copy()
            m[i] = False
            nn = np.argsort(np.linalg.norm(c[m] - c[i], axis=1))[:a.size_nn]
            ratios[r["track_id"]].append(L[i] / np.median(L[m][nn]))
    med = {t: float(np.median(v)) for t, v in ratios.items()}
    n = dict(size_relabelled=0, size_flag_tracks=0)
    flagged = set()
    for r in rows:
        t, lab = r["track_id"], r["label"]
        if t not in med:
            continue
        q = med[t]
        if lab == "truck" and q < a.truck_min:
            r["label"] = "car"
            d = distance_m(float(r["x2"]) - float(r["x1"]), float(r["y2"]) - float(r["y1"]), W, H, "car")
            r["dist_m"], r["band"] = f"{d:.1f}", band_of(d)
            n["size_relabelled"] += 1
        if ((lab == "truck" and (q < a.truck_sure or q > a.truck_max)) or (lab == "motorcycle" and q > a.moto_max)
                or (lab == "car" and q > a.car_max)):
            r["flags"] = ";".join(f for f in (r["flags"], "class_size") if f)
            flagged.add(t)
    n["size_flag_tracks"] = len(flagged)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--owl-conf", type=float, default=0.3, help="must match merge_labels.py")
    ap.add_argument("--yolo-conf", type=float, default=0.35, help="must match merge_labels.py")
    ap.add_argument("--low-conf", type=float, default=0.15, help="second-pass OWLv2 boxes from here up to --owl-conf")
    ap.add_argument("--max-aspect", type=float, default=4.5)
    ap.add_argument("--gate", type=float, default=2.0, help="max centre distance, car lengths, known velocity")
    ap.add_argument("--gate-new", type=float, default=5.0, help="same for a track with one hit (no velocity)")
    ap.add_argument("--gate-low", type=float, default=0.7, help="same for the low-score second pass")
    ap.add_argument("--max-gap", type=int, default=2, help="sampled frames a track may miss")
    ap.add_argument("--keep-single", type=float, default=0.5, help="single-hit, single-model boxes below: removed")
    ap.add_argument("--size-tol", type=float, default=0.3)
    ap.add_argument("--confirm-len", type=int, default=4,
                    help="a track this long with one 'both' box or score >= --keep-single needs no review")
    ap.add_argument("--class-share", type=float, default=0.7,
                    help="winning class below this share of the vote weight -> flag class_mixed")
    ap.add_argument("--size-nn", type=int, default=8, help="neighbour cars for the size check")
    ap.add_argument("--truck-min", type=float, default=1.3, help="truck shorter than this x neighbours -> car")
    ap.add_argument("--truck-sure", type=float, default=1.6, help="truck below this x neighbours -> class_size flag")
    ap.add_argument("--truck-max", type=float, default=5.0, help="truck above this x neighbours -> flag")
    ap.add_argument("--moto-max", type=float, default=0.8, help="motorcycle above this x neighbours -> flag")
    ap.add_argument("--car-max", type=float, default=1.8, help="car above this x neighbours -> flag")
    ap.add_argument("--flow-px", type=int, default=1280, help="long side for camera-motion estimation")
    ap.add_argument("--vis", type=int, default=0)
    a = ap.parse_args()

    with open(ROOT / "data" / "frames" / "index.csv", newline="") as f:
        index = [r for r in csv.DictReader(f) if not a.clips or r["clip"] in a.clips]
    frames = defaultdict(list)
    for r in index:
        frames[r["clip"]].append(r)
    OUT.mkdir(parents=True, exist_ok=True)

    log = ["# Tracker-based label cleaning", "",
           f"gates {a.gate}/{a.gate_new}/{a.gate_low} car lengths, max gap {a.max_gap}, low conf {a.low_conf}, "
           f"keep single >= {a.keep_single}, size tol {a.size_tol}, class share {a.class_share}", "",
           "| clip | merged in | removed (short track) | recovered | interp | size fixed | out | tracks | "
           "flagged boxes | relabelled by vote | class_mixed tracks | relabelled by size | class_size tracks | car | truck | motorcycle | 0-200 | 200-400 | >400 |",
           "|" + "---|" * 19]
    for clip, frs in frames.items():
        frs.sort(key=lambda r: int(r["frame_idx"]))
        rows, removed, n_tracks, vote = run_clip(clip, frs, a)
        with open(OUT / f"{clip}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            w.writeheader()
            w.writerows(rows)
        with open(OUT / f"{clip}_removed.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(removed[0]) if removed else ["reason"], extrasaction="ignore")
            w.writeheader()
            w.writerows(removed)
        with open(MERGED / f"{clip}.csv", newline="") as f:
            n_in = sum(1 for _ in csv.DictReader(f))
        st = defaultdict(int)
        for r in rows:
            st[r["status"]] += 1
        bands = [r["band"] for r in rows]
        labs = [r["label"] for r in rows]
        log.append(f"| {clip} | {n_in} | {len(removed)} | {st['recovered']} | {st['interp']} | {st['size_fixed']} | "
                   f"{len(rows)} | {n_tracks} | {sum(1 for r in rows if r['flags'])} | {vote['relabelled']} | {vote['mixed_tracks']} | "
                   f"{vote['size_relabelled']} | {vote['size_flag_tracks']} | "
                   f"{labs.count('car')} | {labs.count('truck')} | {labs.count('motorcycle')} | {bands.count('0-200')} | "
                   f"{bands.count('200-400')} | {bands.count('>400')} |")
        print(log[-1], flush=True)

        if a.vis:
            vis_dir = ROOT / "runs" / "labeling" / "track_vis"
            vis_dir.mkdir(parents=True, exist_ok=True)
            col = {"orig": (0, 220, 0), "recovered": (255, 160, 0), "interp": (255, 0, 255), "size_fixed": (0, 255, 255)}
            W, H = int(frs[0]["width"]), int(frs[0]["height"])
            for fr in [frs[i] for i in np.linspace(0, len(frs) - 1, a.vis).astype(int)]:
                k = int(fr["frame_idx"])
                img = cv2.imread(str(ROOT / fr["path"]))
                for r in rows:
                    if int(r["frame_idx"]) == k:
                        b = [int(float(r[c])) for c in ("x1", "y1", "x2", "y2")]
                        cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), col[r["status"]], 2)
                        cv2.putText(img, str(r["track_id"]), (b[0], b[1] - 3), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5 * max(W, H) / 1920, col[r["status"]], 1)
                for r in removed:
                    if int(r["frame_idx"]) == k:
                        b = [int(float(r[c])) for c in ("x1", "y1", "x2", "y2")]
                        cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (0, 0, 255), 2)
                s = 1920 / max(W, H)
                cv2.imwrite(str(vis_dir / f"{clip}_f{k:06d}.jpg"), cv2.resize(img, None, fx=s, fy=s))
    log += ["", "track_vis colours: green orig, blue recovered, magenta interp, yellow size_fixed, red removed."]
    (ROOT / "docs" / "logs" / "track_labels.md").write_text("\n".join(log) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
