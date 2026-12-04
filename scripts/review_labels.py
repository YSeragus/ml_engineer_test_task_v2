"""Step 4b: manual review of the labels - the one tool for it (OpenCV window).

    python scripts/review_labels.py eval                 # walks the frames with uncertain objects
    python scripts/review_labels.py eval_far --flags class_size class_mixed   # only class doubts
    python scripts/review_labels.py eval --all           # start at frame 1 and see every frame

What you see: one frame with all its boxes.
  YELLOW = uncertain object, decide on it;  green = confirmed by the tracker (no decision needed);
  magenta = drawn by you;  cyan = selected.  Letter next to a box: T truck, M motorcycle (none = car).

Decisions are per OBJECT (a track = the same vehicle over many frames), not per frame: an object you
accepted, deleted or re-classed here is done in every frame, so the next frames only show what is
still undecided. The top bar counts the uncertain objects left.

  space        all yellow objects on this frame are fine -> accept them, go to the next frame that
               still has uncertain objects
  click        select a box
  x            delete the selected object (in all frames)   X  delete it in this frame only
  1 / 2 / 3    class car / truck / motorcycle: of the selected object (all frames), and the class
               of the next box you draw
  drag         draw a box around a vehicle the model missed (gets the current class)
  Ctrl + drag  redraw the selected box (wrong size / position)   [or press e, then drag]
  d / a        next / previous frame          f / F  next / previous frame with uncertain objects
  z            zoom x2 / x4 / off around the mouse;  right click moves the zoomed view there
  g            hide / show green boxes        t      show track ids
  u            undo the last action           h      show / hide this help on screen
  q / Esc      quit (everything is saved after each action)

Base labels: data/labels/tracked/<clip>.csv (never modified). Every action is appended to
data/labels/review/<clip>_edits.jsonl at once: nothing is lost on a crash, work can be resumed, undo
is exact, and the add/remove/fix counts of rule 2 come from this log (scripts/finalize_labels.py).
review_tracks.py (gallery, one tile per object) writes the same log; it is optional.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRACKED = ROOT / "data" / "labels" / "tracked"
REVIEW = ROOT / "data" / "labels" / "review"
WIN = "review"
CLASSES = ("car", "truck", "motorcycle")
CLASS_KEYS = {ord("1"): "car", ord("2"): "truck", ord("3"): "motorcycle"}


def load_base(clip):
    base = defaultdict(dict)  # frame_idx -> box id -> dict
    with open(TRACKED / f"{clip}.csv", newline="") as f:
        for r in csv.DictReader(f):
            k = int(r["frame_idx"])
            base[k][str(r["track_id"])] = dict(
                box=[float(r[c]) for c in ("x1", "y1", "x2", "y2")], label=r["label"], flags=r["flags"],
                status=r["status"], track=str(r["track_id"]))
    return base


def apply(state, ok_frames, op):
    k = op.get("f")
    if op["op"] == "del":
        state[k].pop(op["id"], None)
    elif op["op"] == "del_track":
        for boxes in state.values():
            boxes.pop(op["id"], None)
    elif op["op"] == "add":
        state[k][op["id"]] = dict(box=op["box"], label=op["label"], flags="", status="manual", track=op["id"])
    elif op["op"] == "fix":
        if op["id"] in state[k]:
            state[k][op["id"]]["box"] = op["box"]
            state[k][op["id"]]["status"] = "manual_fix"
    elif op["op"] == "label":
        if op["id"] in state[k]:
            state[k][op["id"]]["label"] = op["label"]
    elif op["op"] == "label_track":
        for boxes in state.values():
            if op["id"] in boxes:
                boxes[op["id"]]["label"] = op["label"]
    elif op["op"] == "ok":
        ok_frames.add(k)
    elif op["op"] == "tracks":  # a committed page of review_tracks.py
        dels, oks, labs = set(op["del"]), set(op["ok"]), op.get("label", {})
        for boxes in state.values():
            for tid in list(boxes):
                if tid in dels:
                    del boxes[tid]
                elif tid in oks:
                    boxes[tid]["flags"] = ""  # looked at as a whole track and accepted
                    if tid in labs:
                        boxes[tid]["label"] = labs[tid]


class Review:
    def __init__(self, clip, start_at_uncertain, screen, flag_filter=()):
        self.clip = clip
        self.ff = set(flag_filter)
        with open(ROOT / "data" / "frames" / "index.csv", newline="") as f:
            self.frames = sorted((r for r in csv.DictReader(f) if r["clip"] == clip), key=lambda r: int(r["frame_idx"]))
        self.keys = [int(r["frame_idx"]) for r in self.frames]
        self.W, self.H = int(self.frames[0]["width"]), int(self.frames[0]["height"])
        self.base = load_base(clip)
        for k in self.keys:
            self.base.setdefault(k, {})
        REVIEW.mkdir(parents=True, exist_ok=True)
        self.log_path = REVIEW / f"{clip}_edits.jsonl"
        self.ops = [json.loads(l) for l in open(self.log_path)] if self.log_path.exists() else []
        self.rebuild()
        self.pos = 0
        self.sel = None
        self.draw_class = "car"
        self.zoom, self.center = 1, (self.W / 2, self.H / 2)
        self.show_ids, self.hide_green, self.help = False, False, False
        self.fix_armed = False
        self.drag, self.mouse = None, (0, 0)
        self.fit = min(screen[0] / self.W, (screen[1] - 70) / self.H)
        self.img_k, self.img = None, None
        if start_at_uncertain:
            self.jump(+1, from_start=True)

    # ---------------------------------------------------------------- state
    def rebuild(self):
        self.state, self.ok = deepcopy(self.base), set()
        for op in self.ops:
            apply(self.state, self.ok, op)

    def push(self, op):
        self.ops.append(op)
        apply(self.state, self.ok, op)
        with open(self.log_path, "a") as f:
            f.write(json.dumps(op) + "\n")

    def undo(self):
        if not self.ops:
            return
        self.ops.pop()
        with open(self.log_path, "w") as f:
            f.writelines(json.dumps(o) + "\n" for o in self.ops)
        self.rebuild()

    def uncertain(self, k, b):
        """A box is uncertain while it carries a review flag (the filter's, if given) and was not decided.
        Frames accepted with the old per-frame "ok" also count as decided."""
        if k in self.ok:
            return False
        fl = set(b["flags"].split(";")) - {""}
        return bool(fl & self.ff) if self.ff else bool(fl)

    def uncertain_ids(self, k):
        return [bid for bid, b in self.state[k].items() if self.uncertain(k, b)]

    def objects_left(self):
        return len({bid for k in self.keys for bid, b in self.state[k].items() if self.uncertain(k, b)})

    def jump(self, step, from_start=False):
        rng = range(0 if from_start else self.pos + step, len(self.keys) if step > 0 else -1, step)
        for p in rng:
            if self.uncertain_ids(self.keys[p]):
                self.pos = p
                return True
        return False

    # ---------------------------------------------------------------- view
    def view(self):
        s = self.fit * self.zoom
        vw, vh = self.W * self.fit, self.H * self.fit
        ox = min(max(self.center[0] - vw / s / 2, 0), max(self.W - vw / s, 0))
        oy = min(max(self.center[1] - vh / s / 2, 0), max(self.H - vh / s, 0))
        return s, ox, oy

    def to_img(self, x, y):
        s, ox, oy = self.view()
        return x / s + ox, (y - 44) / s + oy  # 44 px status bar above the image

    def render(self):
        k = self.keys[self.pos]
        if self.img_k != k:
            self.img = cv2.imread(str(ROOT / self.frames[self.pos]["path"]))
            self.img_k = k
        s, ox, oy = self.view()
        M = np.array([[s, 0, -ox * s], [0, s, -oy * s]], dtype=np.float32)
        out = cv2.warpAffine(self.img, M, (int(self.W * self.fit), int(self.H * self.fit)),
                             flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        for bid, b in sorted(self.state[k].items(), key=lambda kv: self.uncertain(k, kv[1])):
            unc = self.uncertain(k, b)
            manual = b["status"].startswith("manual")
            if bid == self.sel:
                c, t = (255, 255, 0), 2
            elif unc:
                c, t = (0, 255, 255), 2
            elif manual:
                c, t = (255, 0, 255), 2
            else:
                if self.hide_green:
                    continue
                c, t = (0, 200, 0), 1
            x1, y1, x2, y2 = b["box"]
            p1, p2 = (int((x1 - ox) * s), int((y1 - oy) * s)), (int((x2 - ox) * s), int((y2 - oy) * s))
            cv2.rectangle(out, p1, p2, c, t)
            if b["label"] != "car":
                cv2.putText(out, b["label"][0].upper(), (p2[0] + 2, p1[1] + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)
            if self.show_ids:
                cv2.putText(out, bid, (p1[0], p1[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1)
        if self.drag:
            (ax, ay), (bx, by) = self.drag, self.mouse
            cv2.rectangle(out, (ax, ay - 44), (bx, by - 44), (255, 255, 0) if self.fix_armed else (255, 0, 255), 1)
        if self.help:
            lines = __doc__[__doc__.index("  space"):__doc__.index("Base labels")].rstrip().split("\n")
            h = 22 * len(lines) + 16
            cv2.rectangle(out, (10, 10), (min(out.shape[1] - 10, 1000), 10 + h), (0, 0, 0), -1)
            for i, l in enumerate(lines):
                cv2.putText(out, l, (20, 34 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        here = len(self.uncertain_ids(k))
        sel = self.state[k].get(self.sel)
        top = (f"{self.clip}   frame {self.pos + 1}/{len(self.keys)} ({float(self.frames[self.pos]['time_s']):.1f} s)   "
               f"yellow here: {here}   uncertain objects left: {self.objects_left()}   edits: {len(self.ops)}   "
               f"zoom x{self.zoom}")
        sub = (f"draw class: {self.draw_class.upper()}   " +
               (f"selected: {sel['label']}  (x = delete, 1/2/3 = class, Ctrl+drag = redraw)" if sel else
                "nothing selected") + ("   FIX: drag the new box" if self.fix_armed else "") +
               (f"   filter: {','.join(sorted(self.ff))}" if self.ff else ""))
        bar = np.zeros((44, out.shape[1], 3), np.uint8)
        cv2.putText(bar, top, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(bar, sub, (6, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        foot = np.zeros((24, out.shape[1], 3), np.uint8)
        cv2.putText(foot, "space = all yellow OK, next | click+x = delete | 1/2/3 = class | drag = add box | "
                    "d/a = frame | z = zoom | u = undo | h = help | q = quit", (6, 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        cv2.imshow(WIN, np.vstack([bar, out, foot]))

    # ---------------------------------------------------------------- input
    def box_at(self, x, y):
        k = self.keys[self.pos]
        hits = [(abs((b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1])), bid)
                for bid, b in self.state[k].items()
                if b["box"][0] - 2 <= x <= b["box"][2] + 2 and b["box"][1] - 2 <= y <= b["box"][3] + 2
                and not (self.hide_green and not self.uncertain(k, b) and not b["status"].startswith("manual"))]
        return min(hits)[1] if hits else None

    def on_mouse(self, ev, x, y, flags, _):
        self.mouse = (x, y)
        if ev == cv2.EVENT_LBUTTONDOWN:
            self.drag = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP and self.drag:
            (x0, y0), self.drag = self.drag, None
            ix0, iy0 = self.to_img(x0, y0)
            ix1, iy1 = self.to_img(x, y)
            k = self.keys[self.pos]
            if abs(x - x0) < 5 and abs(y - y0) < 5:  # a click, not a drag
                self.sel = self.box_at(ix1, iy1)
                return
            box = [round(max(min(ix0, ix1), 0), 1), round(max(min(iy0, iy1), 0), 1),
                   round(min(max(ix0, ix1), self.W), 1), round(min(max(iy0, iy1), self.H), 1)]
            if (self.fix_armed or flags & cv2.EVENT_FLAG_CTRLKEY) and self.sel in self.state[k]:
                self.push(dict(op="fix", f=k, id=self.sel, box=box))
            else:
                n = 1 + max([int(o["id"][1:]) for o in self.ops if o["op"] == "add"] or [0])
                bid = f"m{n}"
                self.push(dict(op="add", f=k, id=bid, box=box, label=self.draw_class))
                self.sel = bid
            self.fix_armed = False
        elif ev == cv2.EVENT_RBUTTONDOWN:
            self.center = self.to_img(x, y)  # pan: right click re-centres the zoomed view

    def key(self, c):
        k = self.keys[self.pos]
        n = len(self.keys)
        if c in (ord("q"), 27):
            return False
        moves = {ord("d"): 1, ord("a"): -1, ord("D"): 10, ord("A"): -10}
        if c in moves:
            self.pos = min(max(self.pos + moves[c], 0), n - 1)
            self.sel = None
        elif c == ord("f"):
            self.jump(+1); self.sel = None
        elif c == ord("F"):
            self.jump(-1); self.sel = None
        elif c == ord(" "):
            ids = self.uncertain_ids(k)
            if ids:  # accept these objects in every frame (same op as a gallery page)
                self.push(dict(op="tracks", ok=ids, label={}, **{"del": []}))
            if not self.jump(+1) and not self.jump(-1, from_start=False):
                print("no uncertain objects left")
            self.sel = None
        elif c == ord("x") and self.sel in self.state[k]:
            self.push(dict(op="del_track", id=self.sel)); self.sel = None
        elif c == ord("X") and self.sel in self.state[k]:
            self.push(dict(op="del", f=k, id=self.sel)); self.sel = None
        elif c in CLASS_KEYS:
            self.draw_class = CLASS_KEYS[c]
            if self.sel in self.state[k] and self.state[k][self.sel]["label"] != CLASS_KEYS[c]:
                self.push(dict(op="label_track", id=self.sel, label=CLASS_KEYS[c]))
        elif c == ord("e"):
            self.fix_armed = not self.fix_armed
        elif c == ord("z"):
            self.center = self.to_img(*self.mouse)
            self.zoom = {1: 2, 2: 4, 4: 1}[self.zoom]
        elif c == ord("t"):
            self.show_ids = not self.show_ids
        elif c == ord("g"):
            self.hide_green = not self.hide_green
        elif c == ord("h"):
            self.help = not self.help
        elif c == ord("u"):
            self.undo()
            self.sel = None
        return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("--all", action="store_true", help="start at the first frame instead of the first uncertain one")
    ap.add_argument("--only-flagged", action="store_true", help=argparse.SUPPRESS)  # old flag, now the default
    ap.add_argument("--flags", nargs="*", default=[],
                    help="only these flags count as uncertain, e.g. class_size class_mixed")
    ap.add_argument("--screen", type=int, nargs=2, default=[1800, 1000], help="max window size")
    a = ap.parse_args()
    r = Review(a.clip, not a.all, a.screen, a.flags)
    print(__doc__[__doc__.index("What you see"):__doc__.index("Base labels")])
    print(f"{r.objects_left()} uncertain objects in {a.clip}")
    # GUI_NORMAL: no Qt toolbar / context menu, which otherwise swallows the right click
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
    cv2.setMouseCallback(WIN, r.on_mouse)
    while True:
        r.render()
        c = cv2.waitKey(30) & 0xFF
        if c != 0xFF and not r.key(c):
            break
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()
    print(f"{len(r.ops)} edits in {r.log_path}; {r.objects_left()} uncertain objects left")


if __name__ == "__main__":
    sys.exit(main())
