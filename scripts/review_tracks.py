"""Step 4b (fast pass): review flagged tracks as a gallery, one tile per track.

    python scripts/review_tracks.py eval_far
    python scripts/review_tracks.py train_A --flags class_size class_mixed     # class review only

Box-by-box review does not scale here (eval_far alone has ~14k flagged boxes), but those boxes
belong to ~800 tracks, and a track is either a vehicle or not. Each tile shows three crops of one
flagged track (first / middle / last box, with 2x context around the box); the top bar gives its id,
length n, median OWLv2 score, boxes seen by both models (b), size of the middle box in px and the
flags (SZ class_size, MX class_mixed, SH short_track, UN unconfirmed_track, 1M single_model,
NT near_thr, RC recovered, IP interp, SF size_fixed). The class is written large at the bottom left
(magenta with an arrow when changed on this page). With --flags only tracks carrying one of
those flags are shown. Decide per tile:

  left click   toggle the tile: red = not a vehicle -> whole track deleted
  1 / 2 / 3    class of the track under the mouse: car / truck / motorcycle
  right click  show the middle frame of the track in a separate window (context); key c does the
               same for the tile under the mouse
  space        commit the page (red tiles -> deleted, others -> accepted with their class) and go on
  b            previous page (to look again; use u to undo a committed page)
  u            undo the last committed page
  q / Esc      quit; committed pages are already saved

A committed page is one entry in data/labels/review/<clip>_edits.jsonl ({"op": "tracks"}), the same
log the frame viewer (review_labels.py) writes, so both tools can be used on the same clip.
Partial vehicles, duplicates and wrong boxes inside a good track are fixed in review_labels.py.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from review_labels import REVIEW, TRACKED, apply, load_base  # noqa: E402

TILE, COLS_N, ROWS_N = 110, 5, 7  # crop size, tiles per row, rows per page
WIN, CTX = "tracks", "context"
CLASS_KEYS = {ord("1"): "car", ord("2"): "truck", ord("3"): "motorcycle"}
CLASS_COL = {"car": (255, 255, 255), "truck": (0, 165, 255), "motorcycle": (255, 255, 0)}
FLAG_SHORT = {"class_size": "SZ", "class_mixed": "MX", "short_track": "SH", "unconfirmed_track": "UN",
              "single_model": "1M", "near_thr": "NT", "recovered": "RC", "interp": "IP", "size_fixed": "SF"}


def crop(img, box, size):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1, 12)  # 2x context: window side = 2 * long side
    X1, Y1, X2, Y2 = int(cx - half), int(cy - half), int(cx + half), int(cy + half)
    H, W = img.shape[:2]
    pad = cv2.copyMakeBorder(img, max(0, -Y1), max(0, Y2 - H), max(0, -X1), max(0, X2 - W), cv2.BORDER_CONSTANT)
    c = pad[Y1 + max(0, -Y1):Y2 + max(0, -Y1), X1 + max(0, -X1):X2 + max(0, -X1)]
    s = size / c.shape[0]
    c = cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    bx1, by1 = int((x1 - X1) * s), int((y1 - Y1) * s)
    bx2, by2 = int((x2 - X1) * s), int((y2 - Y1) * s)
    cv2.rectangle(c, (bx1, by1), (bx2, by2), (0, 255, 255), 1)
    return c


class Gallery:
    def __init__(self, clip, flag_filter=()):
        self.clip = clip
        with open(ROOT / "data" / "frames" / "index.csv", newline="") as f:
            self.paths = {int(r["frame_idx"]): r["path"] for r in csv.DictReader(f) if r["clip"] == clip}
        self.base = load_base(clip)
        self.meta = defaultdict(dict)
        with open(TRACKED / f"{clip}.csv", newline="") as f:
            for r in csv.DictReader(f):
                self.meta[str(r["track_id"])][int(r["frame_idx"])] = r
        self.log_path = REVIEW / f"{clip}_edits.jsonl"
        REVIEW.mkdir(parents=True, exist_ok=True)
        self.ops = [json.loads(l) for l in open(self.log_path)] if self.log_path.exists() else []
        # flagged tracks (only those with one of flag_filter, if given), shortest (riskiest) first
        ff = set(flag_filter)
        self.flags = {tid: set().union(*(set(r["flags"].split(";")) for r in fr.values())) - {""}
                      for tid, fr in self.meta.items()}
        flagged = {tid for tid, fl in self.flags.items() if (fl & ff if ff else fl)}
        self.tracks = sorted(flagged, key=lambda t: (len(self.meta[t]), int(t)))
        self.pages = [self.tracks[i:i + COLS_N * ROWS_N] for i in range(0, len(self.tracks), COLS_N * ROWS_N)]
        self.decided = {}
        for op in self.ops:
            if op["op"] == "tracks":
                self.decided.update({t: "del" for t in op["del"]})
                self.decided.update({t: "ok" for t in op["ok"]})
        self.rebuild_labels()
        self.relabel = {}  # tid -> class, changed on the current page, written on commit
        self.hover = None
        self.page = next((i for i, p in enumerate(self.pages) if any(t not in self.decided for t in p)), 0)
        self.marked = set()
        self.cache = {}

    def tile(self, tid):
        if tid in self.cache:
            return self.cache[tid]
        fr = self.meta[tid]
        ks = sorted(fr)
        pick = [ks[0], ks[len(ks) // 2], ks[-1]]
        crops = []
        for k in pick:
            img = cv2.imread(str(ROOT / self.paths[k]))
            crops.append(crop(img, [float(fr[k][c]) for c in ("x1", "y1", "x2", "y2")], TILE))
        t = np.hstack(crops)
        so = [float(r["score_owl"]) for r in fr.values() if r["score_owl"]]
        src = defaultdict(int)
        for r in fr.values():
            src[r["source"]] += 1
        m = fr[pick[1]]
        size = f"{float(m['x2']) - float(m['x1']):.0f}x{float(m['y2']) - float(m['y1']):.0f}"
        info = f"#{tid} n={len(ks)}" + (f" owl={np.median(so):.2f}" if so else "") + f" b{src['both']} {size}"
        info += " " + " ".join(FLAG_SHORT.get(f, f[:2]) for f in sorted(self.flags[tid]))
        bar = np.zeros((16, t.shape[1], 3), np.uint8)
        cv2.putText(bar, info, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        self.cache[tid] = np.vstack([bar, t])
        return self.cache[tid]

    def render(self):
        page = self.pages[self.page]
        th, tw = TILE + 16, 3 * TILE
        canvas = np.full((ROWS_N * (th + 6) + 26, COLS_N * (tw + 6), 3), 40, np.uint8)
        for n, tid in enumerate(page):
            r, c = divmod(n, COLS_N)
            y, x = 26 + r * (th + 6), c * (tw + 6)
            canvas[y:y + th, x:x + tw] = self.tile(tid)
            lab = self.relabel.get(tid, self.label[tid])
            txt, col = (f"-> {lab}", (255, 0, 255)) if tid in self.relabel else (lab, CLASS_COL.get(lab, (255, 255, 255)))
            (w_, h_), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(canvas, (x + 2, y + th - h_ - 8), (x + w_ + 6, y + th - 2), (0, 0, 0), -1)
            cv2.putText(canvas, txt, (x + 4, y + th - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
            state = "del" if tid in self.marked else self.decided.get(tid)
            col = {"del": (0, 0, 255), "ok": (0, 200, 0)}.get(state)
            if col:
                cv2.rectangle(canvas, (x, y), (x + tw - 1, y + th - 1), col, 3)
            if state == "del":
                cv2.line(canvas, (x, y), (x + tw, y + th), (0, 0, 255), 2)
        done = sum(1 for t in self.tracks if t in self.decided)
        txt = (f"{self.clip}  page {self.page + 1}/{len(self.pages)}  tracks decided {done}/{len(self.tracks)}  "
               f"marked {len(self.marked)} relabelled {len(self.relabel)}   "
               f"[click=not a vehicle  1/2/3=car/truck/moto  space=commit  b=back  u=undo  q=quit]")
        cv2.putText(canvas, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow(WIN, canvas)
        self.geom = (th, tw)

    def hit(self, x, y):
        th, tw = self.geom
        if y < 26:
            return None
        r, c = (y - 26) // (th + 6), x // (tw + 6)
        n = r * COLS_N + c
        page = self.pages[self.page]
        return page[n] if c < COLS_N and n < len(page) else None

    def set_class(self, cls):
        t = self.hover
        if t is None or t in self.marked:
            return
        if cls == self.label[t]:
            self.relabel.pop(t, None)
        else:
            self.relabel[t] = cls

    def on_mouse(self, ev, x, y, flags, _):
        if ev == cv2.EVENT_MOUSEMOVE:
            self.hover = self.hit(x, y)
            return
        # right button reacts on press: with some Qt builds the release never reaches the callback
        tid = self.hit(x, y) if ev in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONDOWN) else None
        if tid is None:
            return
        if ev == cv2.EVENT_LBUTTONUP:
            self.marked ^= {tid}
        else:
            self.show_context(tid)

    def show_context(self, tid):
        """Middle frame of the track, whole, with the box circled in red (right click or key c)."""
        if tid is None:
            return
        fr = self.meta[tid]
        k = sorted(fr)[len(fr) // 2]
        img = cv2.imread(str(ROOT / self.paths[k]))
        b = [int(float(fr[k][c])) for c in ("x1", "y1", "x2", "y2")]
        cv2.rectangle(img, (b[0] - 3, b[1] - 3), (b[2] + 3, b[3] + 3), (0, 0, 255), 3)
        s = 1400 / max(img.shape[:2])
        cv2.namedWindow(CTX, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
        cv2.imshow(CTX, cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))

    def commit(self):
        page = self.pages[self.page]
        op = dict(op="tracks", **{"del": sorted(self.marked)}, ok=[t for t in page if t not in self.marked],
                  label={t: c for t, c in self.relabel.items() if t in page and t not in self.marked})
        self.ops.append(op)
        with open(self.log_path, "a") as f:
            f.write(json.dumps(op) + "\n")
        self.decided.update({t: "del" for t in op["del"]})
        self.decided.update({t: "ok" for t in op["ok"]})
        self.label.update(op["label"])
        self.marked, self.relabel = set(), {}

    def undo(self):
        for i in range(len(self.ops) - 1, -1, -1):
            if self.ops[i]["op"] == "tracks":
                op = self.ops.pop(i)
                for t in op["del"] + op["ok"]:
                    self.decided.pop(t, None)
                self.rebuild_labels()
                with open(self.log_path, "w") as f:
                    f.writelines(json.dumps(o) + "\n" for o in self.ops)
                first = (op["ok"] + op["del"])[0]
                self.page = next(i for i, p in enumerate(self.pages) if first in p)
                self.marked = set(op["del"])
                self.relabel = dict(op.get("label", {}))
                return

    def rebuild_labels(self):
        """Class of each track after the edit log (the tracker writes one class per track)."""
        self.label = {tid: next(iter(fr.values()))["label"] for tid, fr in self.meta.items()}
        for op in self.ops:
            if op["op"] == "tracks":
                self.label.update(op.get("label", {}))
            elif op["op"] == "label_track":
                self.label[op["id"]] = op["label"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("--flags", nargs="*", default=[],
                    help="only tracks with one of these flags, e.g. class_size class_mixed")
    a = ap.parse_args()
    g = Gallery(a.clip, a.flags)
    if not g.tracks:
        print("no flagged tracks")
        return
    print(__doc__[__doc__.index("  left click"):__doc__.index("A committed")])
    # GUI_NORMAL: no Qt toolbar / context menu, which otherwise swallows the right click
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
    cv2.setMouseCallback(WIN, g.on_mouse)
    while True:
        g.render()
        c = cv2.waitKey(30) & 0xFF
        if c in (ord("q"), 27):
            break
        if c == ord(" "):
            g.commit()
            if g.page + 1 < len(g.pages):
                g.page += 1
            else:
                print("all pages committed")
        elif c in CLASS_KEYS:
            g.set_class(CLASS_KEYS[c])
        elif c == ord("b") and g.page > 0:
            g.page -= 1
            g.marked, g.relabel = set(), {}
        elif c == ord("u"):
            g.undo()
        elif c == ord("c"):
            g.show_context(g.hover)
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()
    n_del = sum(1 for v in g.decided.values() if v == "del")
    print(f"decided {len(g.decided)}/{len(g.tracks)} tracks ({n_del} deleted); log {g.log_path}")
    if g.marked or g.relabel:
        print("note: the current page was not committed (space), its marks and classes are not saved")


if __name__ == "__main__":
    sys.exit(main())
