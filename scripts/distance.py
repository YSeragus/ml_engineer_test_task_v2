"""Distance-from-box-size model shared by labelling, training and evaluation.

    HFOV_long = 2 * atan( tan(DFOV/2) * W_long / sqrt(W^2 + H^2) )   field of view along the long side
    f_px      = (W_long / 2) / tan(HFOV_long / 2)                    focal length in pixels
    d         = L_cls * f_px / L_px                                   L_px = max(box_w, box_h)

Assumptions (also written in the README):
  * reference length per class (CLASSES / LENGTH_M): car 4.5 m (passenger car), truck 10 m (everything
    bigger than a car: vans, lorries, buses; real length 6-18 m, 10 m is the middle), motorcycle 2.0 m;
  * DFOV = 84 deg diagonal, as DJI quotes it for Phantom 4 Pro / Mavic 2 Pro / Mavic 3 class cameras.
    For a 16:9 frame that is ~76 deg along the long side; same camera assumed for every clip;
  * the box's long side is the car's length, seen at roughly right angles to the line of sight.
The result is the slant range camera->vehicle. Foreshortening in oblique views and the spread of
truck lengths around 10 m bias it; a wrong class biases it by the ratio of the lengths (car read as
truck: x2.2 too far). See README for limitations.

Why the long side and not the width: boxes are axis-aligned, so for a vehicle turned by an angle
theta the long side is L*|cos| + W*|sin| (4.45..4.85 m for a car at any theta), while the short side
goes from W = 1.8 m up to 4.45 m at 45 deg.

Note: f_px = (diag/2) / tan(DFOV/2) is equivalent and does not depend on orientation, so the
portrait eval clip (2160x3840) needs no special handling.
"""
import math

L_CAR_M = 4.5
# The three label classes with their reference length. They only set the range of ground-truth boxes;
# the detector is single-class "vehicle" (class unknown), which reads as a car: its false positives
# are put into a band as if they were cars (README limitation).
CLASSES = ("car", "truck", "motorcycle")
LENGTH_M = {"car": L_CAR_M, "truck": 10.0, "motorcycle": 2.0, "vehicle": L_CAR_M}
# Raw detector names -> our classes (COCO / OWLv2 queries know "bus"; it is a long vehicle like a truck).
TO_CLASS = {"car": "car", "truck": "truck", "bus": "truck", "motorcycle": "motorcycle"}
DFOV_DEG = 84.0
BANDS = ((0.0, 200.0, "0-200"), (200.0, 400.0, "200-400"))


def focal_px(frame_w: int, frame_h: int, dfov_deg: float = DFOV_DEG) -> float:
    return (math.hypot(frame_w, frame_h) / 2) / math.tan(math.radians(dfov_deg) / 2)


def hfov_long_deg(frame_w: int, frame_h: int, dfov_deg: float = DFOV_DEG) -> float:
    return math.degrees(2 * math.atan(max(frame_w, frame_h) / 2 / focal_px(frame_w, frame_h, dfov_deg)))


def distance_m(box_w: float, box_h: float, frame_w: int, frame_h: int, label: str = "vehicle") -> float:
    return LENGTH_M[TO_CLASS.get(label, label)] * focal_px(frame_w, frame_h) / max(box_w, box_h, 1e-6)


def band_of(d: float) -> str:
    for lo, hi, name in BANDS:
        if lo <= d < hi:
            return name
    return ">400"


def px_at(d: float, frame_w: int, frame_h: int) -> float:
    """Box long side in pixels that corresponds to distance d."""
    return L_CAR_M * focal_px(frame_w, frame_h) / d


if __name__ == "__main__":
    for w, h in [(1920, 1080), (3840, 2160), (2160, 3840), (4096, 2160)]:
        print(f"{w}x{h}: HFOV_long={hfov_long_deg(w, h):.1f} deg  f={focal_px(w, h):.0f} px  "
              f"200 m={px_at(200, w, h):.1f} px  400 m={px_at(400, w, h):.1f} px")
