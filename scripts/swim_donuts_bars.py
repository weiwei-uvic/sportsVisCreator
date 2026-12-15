#!/usr/bin/env python3
"""
swim_donuts_bars.py
===================
Donut rings and bar gauges for chosen swimmers in a broadcast swimming clip
(banners already removed, e.g. with remove_banners.py). Both lie flat on the
water, drawn with the pool's perspective, and follow the camera as it pans.
They are always fully visible: drawn on top of hands, splash and water.

* Donut (--donuts LANE ...): an oval ring on the water that follows the
  swimmer, just behind her feet, like the bars (default 3 m x 2 m outside).
  --ring-position center puts it around the swimmer instead, ahead in front.
* Bar (--bars LANE ...): a flat plate on the water in the swimmer's lane,
  trailing behind her like the broadcaster's speed plates (default 5 m x
  0.7 m), or leading in front (--bar-side ahead). With a ring on the same
  side, the bar starts after the ring.
Pick any lanes for either, e.g. --donuts 4 3 --bars 4: donuts for lanes 4 and
3, a bar only for lane 4.

Colours and value logic match tennis_donuts.py / tennis_bars.py: black
outline #3C3C3C, light band #C3C1C1, red #E90738 (project colours). A value of 0.25 makes a
quarter of the ring's perimeter red (clockwise from --start-deg) and a
quarter of the bar's length red (from --fill-from).

Steps for a new clip
--------------------
1. Remove the banners (remove_banners.py) and note the fixed TV graphics
   (--keep-box x,y,w,h): they are left out of the camera tracking.
2. Calibrate the pool (--calib). Run once without --calib to click points.
3. Mark the swimmers (--keyframes). Run once without --keyframes to click.
4. Check with --debug: the yellow rope lines must stay on the real ropes and
   the red crosses on the swimmers. Then render without --debug.
The clicks print --calib / --keyframes strings to reuse on later runs.

Pool coordinates
----------------
Metres on the water. x runs ALONG the pool from the wall you calibrate
against (x = 0 at that wall, growing into the pool, up to --pool-length).
y runs ACROSS from the far side of the first lane: the rope after the k-th
lane from the far side is at y = k x lane width. Paris 2024 (lanes 0-9,
2.5 m): lane 4 lies between y = 10 and 12.5 m. A pool numbered 1-8 from the
far side: --first-lane 1 --lanes-total 8, lane 1 between y = 0 and 2.5.

Calibration (--calib)
---------------------
At least 4 points "[FRAME:]u,v=x,y" (pixel = metres), on 2+ ropes and 2+
distances along the pool; FRAME defaults to --calib-frame. Points that are
far apart give the best result: when the camera pans, add points from a
frame near the end of the clip (e.g. "149:527.6,63.5=15,2.5"). Good points on
competition ropes: the end of each rope at the wall (x = 0), where its
coloured end section stops (x = 5) and its 15 m marker float (x = 15); in a
25 m pool also the far wall (x = 25). Without --calib you click points on the
frames of --calib-click-frames (default: first and last) and type x,y.

Swimmers (--keyframes)
----------------------
"LANE@FRAME=u,v;..." : the pixel of the swimmer's body centre (hips) in a
frame. Between keyframes the swimmer moves at constant speed (extrapolated at
the ends); every 15-30 frames is plenty, closer around turns. Keyframes of
lanes that are not drawn are ignored, so one string can hold every swimmer.
Without --keyframes you click each target swimmer on --click-frames, every
--click-every frames, or on the first / middle / last frame.

Camera and smooth motion
------------------------
Frame-to-frame homographies (SIFT + RANSAC) chained onto --calib-frame,
with the fixed TV graphics left out, then lightly smoothed (--camera-smooth).
One continuous camera shot per run: cut a clip at camera changes first.
The swimmers follow a smooth curve through the keyframes (--smooth, seconds;
0 = straight lines). Frames that repeat the previous one (25 -> 30 fps
broadcast conversions repeat every 6th frame) are detected, and the overlays
hold still on them like the picture, so they never slide over a frozen frame.
The picture itself still stutters on those frames; --drop-repeats leaves them
out and writes the video at its true rate (25 fps), so everything moves evenly.

Video: tuned for 1920x1080 at 30 fps; pixel tolerances scale with the
height, so other sizes work. All frames are held in memory (~6 MB per 1080p
frame): process long races in pieces. Output is H.264 (High, yuv420p,
faststart, browser-ready) with the original audio when ffmpeg is installed.
Needs OpenCV and NumPy.

Usage
-----
    python swim_donuts_bars.py clean.mp4 out.mp4 \
        --donuts 4 3 --bars 4 3 --values 4=0.25 3=0.6 \
        --calib "1755,96.7=0,2.5;1242,84.6=5,2.5;200.2,44.6=15,2.5;...;149:527.6,63.5=15,2.5;..." \
        --keyframes "4@0=1165,405;4@75=694,390;4@149=545,372;3@0=1490,348;3@75=1065,318;3@149=935,318" \
        --keep-box 180,40,545,130 --keep-box 180,880,525,160 \
        --keep-box 1390,840,350,200 --keep-box 1680,30,160,85

    --values-csv vals.csv     values over time, columns frame,4,3 (interpolated)
    --opacity 0.8             see-through rings and bars (or --white-opacity / --red-opacity /
                              --outline-opacity for each part)
    --behind-swimmers         let arms and splash cover the overlays instead
    --draw-past-walls         don't hide what reaches beyond the pool walls
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass

import cv2
import numpy as np

# Project colours (OpenCV stores BGR)
WHITE = np.array([193, 193, 195], np.float32)  # #C3C1C1
RED = np.array([56, 7, 233], np.float32)       # #E90738
BLACK = np.array([60, 60, 60], np.float32)     # #3C3C3C


# ===========================================================================
# Video
# ===========================================================================
def read_frames(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"Cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        sys.exit("No frames read.")
    return frames, fps


def write_video(frames_iter, path, fps, size, audio_src):
    """H.264 (High, yuv420p, faststart) with the source's audio via ffmpeg; MPEG-4 otherwise."""
    ffmpeg = shutil.which("ffmpeg")
    tmp = None
    if ffmpeg:
        fd, tmp = tempfile.mkstemp(suffix=".mp4", dir=os.path.dirname(os.path.abspath(path)))
        os.close(fd)
    wr = cv2.VideoWriter(tmp or path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for f in frames_iter:
        wr.write(f)
    wr.release()
    if tmp:
        cmd = [ffmpeg, "-v", "error", "-y", "-i", tmp, "-i", audio_src, "-map", "0:v", "-map", "1:a?",
               "-c:v", "libx264", "-profile:v", "high", "-preset", "veryfast", "-crf", "23",
               "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", path]
        if subprocess.run(cmd).returncode == 0:
            os.remove(tmp)
        else:
            os.replace(tmp, path)
            print("ffmpeg failed; wrote MPEG-4 video without audio instead")


# ===========================================================================
# Pool geometry
# ===========================================================================
def to_img(H, pts):
    """Pool metres -> image pixels."""
    return cv2.perspectiveTransform(np.float64(pts).reshape(-1, 1, 2), H).reshape(-1, 2)


def to_pool(H, pts):
    """Image pixels -> pool metres (H is pool -> image)."""
    return cv2.perspectiveTransform(np.float64(pts).reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)


def parse_calib(s, default_frame):
    """'[FRAME:]u,v=x,y;...' -> frame indices, pixel points, pool points."""
    fr, img, pool = [], [], []
    for pair in s.split(";"):
        if pair.strip():
            uv, xy = pair.split("=")
            f = default_frame
            if ":" in uv:
                f, uv = uv.split(":")
                f = int(f)
            fr.append(f)
            img.append(tuple(map(float, uv.split(","))))
            pool.append(tuple(map(float, xy.split(","))))
    if len(img) < 4:
        sys.exit("--calib needs at least 4 'u,v=x,y' points")
    return np.int64(fr), np.float64(img), np.float64(pool)


DISPLAY_WIDTH = 1280      # width of the click windows (set with --display-width)


def open_window(win, shape):
    """Resizable window scaled to DISPLAY_WIDTH; clicks still come back in video pixels."""
    h, w = shape[:2]
    s = min(1.0, DISPLAY_WIDTH / w)
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, round(w * s), round(h * s))


def click_calibration_frames(frames, which):
    """Click calibration points on each of the given frames; returns the --calib string."""
    parts = []
    for f in which:
        print(f"\n--- calibration points on frame {f} ---")
        sf = click_calibration(frames[f])
        parts += [f"{f}:{p}" for p in sf.split(";") if p]
    s = ";".join(parts)
    print(f'Calibration: --calib "{s}"  (pass this next time to skip clicking)')
    return s


def click_calibration(frame):
    print("\nCalibration: click a point (rope end at the wall, end of a rope's red section, a 15 m\n"
          "marker float...), then type its pool position 'x,y' in metres in this terminal:\n"
          "  x = metres from the wall (0, 5, 15), y = rope number x lane width (rope 4 -> 10).\n"
          "At least 4 points in all, on 2+ ropes and 2+ distances. Enter in the image window when done.")
    pts, clicked = [], []
    win = "Calibration (Enter = done, Esc = quit)"
    open_window(win, frame.shape)
    cv2.setMouseCallback(win, lambda e, x, y, *_: clicked.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN else None)
    while True:
        vis = frame.copy()
        for p in pts:
            u, v = map(float, p.split("=")[0].split(","))
            cv2.circle(vis, (int(u), int(v)), 7, (0, 165, 255), 2, cv2.LINE_AA)
            cv2.putText(vis, p.split("=")[1], (int(u) + 9, int(v) - 9), 0, 0.6, (0, 165, 255), 2, cv2.LINE_AA)
        cv2.imshow(win, vis)
        k = cv2.waitKey(30) & 0xFF
        if clicked:
            u, v = clicked.pop(0)
            xy = input(f"pool position of ({u},{v}) as x,y (empty = skip): ").strip()
            if xy:
                pts.append(f"{u},{v}={xy}")
        if k in (10, 13) and len(pts) >= 2:
            break
        if k == 27:
            sys.exit("Aborted.")
    cv2.destroyWindow(win)
    return ";".join(pts)


# ===========================================================================
# Camera
# ===========================================================================
def camera_chain(frames, keep, ref, sc):
    """Homography mapping each frame onto the reference frame (chained frame to frame)."""
    sift = cv2.SIFT_create(4000)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    m = np.where(keep, 0, 255).astype(np.uint8)
    feats = [sift.detectAndCompute(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), m) for f in frames]

    def pair(i, j):
        (ki, di), (kj, dj) = feats[i], feats[j]
        if di is None or dj is None or len(ki) < 20 or len(kj) < 20:
            return None
        good = [a for a, b in bf.knnMatch(di, dj, k=2) if a.distance < 0.75 * b.distance]
        if len(good) < 20:
            return None
        src = np.float32([ki[g.queryIdx].pt for g in good])
        dst = np.float32([kj[g.trainIdx].pt for g in good])
        G, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0 * sc)
        return G if G is not None and inl.sum() >= 20 else None

    n = len(frames)
    A = [None] * n
    A[ref] = np.eye(3)
    failed = 0
    for i in list(range(ref + 1, n)) + list(range(ref - 1, -1, -1)):
        j = i - 1 if i > ref else i + 1
        G = pair(i, j)
        if G is None:
            failed += 1
            G = np.eye(3)
        A[i] = A[j] @ G
        A[i] /= A[i][2, 2]
    if failed:
        print(f"Warning: camera alignment failed between {failed} pairs of frames (held still there)")
    return A


# ===========================================================================
# Swimmers
# ===========================================================================
def parse_keyframes(s):
    out = []
    for item in s.split(";"):
        item = item.strip()
        if not item:
            continue
        try:
            left, uv = item.split("=")
            lane, fr = left.split("@")
            u, v = uv.split(",")
            out.append((int(lane), int(fr), float(u), float(v)))
        except ValueError:
            sys.exit(f"Bad keyframe '{item}': expected LANE@FRAME=u,v, e.g. 4@0=1640,425")
    return out


def click_keyframes(frames, Hs, lanes, geo, click_frames):
    items, clicked = [], []
    win = "Click the CENTRE of the swimmer's body (S = skip, Esc = quit)"
    open_window(win, frames[0].shape)
    cv2.setMouseCallback(win, lambda e, x, y, *_: clicked.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN else None)
    for f in click_frames:
        for lane in lanes:
            clicked.clear()
            while True:
                vis = frames[f].copy()
                draw_lanes(vis, Hs[f], geo, highlight=lane)
                msg = f"frame {f}: click the body centre of the swimmer in lane {lane}"
                cv2.putText(vis, msg, (20, 50), 0, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(vis, msg, (20, 50), 0, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow(win, vis)
                k = cv2.waitKey(30) & 0xFF
                if clicked:
                    u, v = clicked[-1]
                    items.append(f"{lane}@{f}={u},{v}")
                    break
                if k in (ord("s"), ord("S")):
                    break
                if k == 27:
                    sys.exit("Aborted.")
    cv2.destroyWindow(win)
    s = ";".join(items)
    print(f'Keyframes: --keyframes "{s}"  (pass this next time to skip clicking)')
    return s


def local_linear(ts, vs, t, sigma):
    """
    Gaussian-weighted local linear fit of the samples (ts, vs), evaluated at t.
    vs may be (k,) or (k, d). Smooth everywhere, follows steady motion exactly,
    and extends the nearest trend beyond the samples.
    """
    ts = np.asarray(ts, float)
    vs = np.asarray(vs, float)
    d2 = ((ts - t) / sigma) ** 2
    w = np.exp(-0.5 * (d2 - d2.min()))            # shifted: no underflow far from the samples
    W = w.sum()
    tm = (w * ts).sum() / W
    vm = np.tensordot(w, vs, 1) / W
    var = (w * (ts - tm) ** 2).sum() / W
    if var < 1e-9:
        return vm
    slope = np.tensordot(w * (ts - tm), vs - vm, 1) / W / var
    return vm + slope * (t - tm)


def find_duplicates(frames):
    """
    Frames that repeat the previous one (frame-rate conversions, e.g. 25 -> 30 fps,
    repeat every 6th frame). Returns a bool per frame.
    """
    small = [cv2.cvtColor(cv2.resize(f, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
             .astype(np.float32) for f in frames]
    md = np.array([0.0] + [float(np.mean(np.abs(a - b))) for a, b in zip(small[1:], small[:-1])])
    if len(md) < 3:
        return np.zeros(len(frames), bool)
    thr = max(0.6, 0.15 * float(np.median(md[1:])))
    dup = md < thr
    dup[0] = False
    return dup


def source_clock(dup):
    """Time of each frame counted in distinct (non-repeated) frames: repeats keep the previous time."""
    return np.cumsum(~dup) - 1.0


def smooth_camera(A, clock, dup, sigma, shape):
    """
    Smooth the camera tracking over the distinct frames (removes small frame-to-frame
    estimation noise; a broadcast pan is smooth). Repeated frames copy the previous one.
    """
    if sigma <= 0:
        return A
    h, w = shape[:2]
    ref = np.float32([[0.2 * w, 0.2 * h], [0.8 * w, 0.2 * h], [0.8 * w, 0.8 * h], [0.2 * w, 0.8 * h]])
    uniq = [i for i in range(len(A)) if not dup[i]]
    q = np.stack([cv2.perspectiveTransform(ref.reshape(-1, 1, 2), np.linalg.inv(A[i])).reshape(-1) for i in uniq])
    tu = clock[uniq]
    out = list(A)
    for j, i in enumerate(uniq):
        qs = local_linear(tu, q, tu[j], sigma).reshape(4, 2).astype(np.float32)
        M = cv2.getPerspectiveTransform(ref, qs)              # reference frame -> frame i
        Ai = np.linalg.inv(M)
        out[i] = Ai / Ai[2, 2]
    for i in range(1, len(A)):
        if dup[i]:
            out[i] = out[i - 1]
    return out


class LanePath:
    """
    Position along the pool over time from keyframes. With smoothing (sigma > 0) a
    smooth curve is fitted through the keyframes (no speed jumps at keyframes);
    with sigma = 0, straight lines between keyframes. Time runs on the source clock,
    so the swimmer holds still on repeated frames, like the picture.
    """

    def __init__(self, keys, clock, fps_src, speed=None, sigma=0.0):
        self.clock = np.asarray(clock, float)
        self.keys = sorted((float(self.clock[f]), x) for f, x in keys)
        self.ts = np.array([k[0] for k in self.keys])
        self.xs = np.array([k[1] for k in self.keys])
        self.fps, self.speed, self.sigma = fps_src, speed, sigma

    def _t(self, f):
        n = len(self.clock)
        if 0 <= f < n:
            return self.clock[int(f)]
        rate = (self.clock[-1] - self.clock[0]) / max(1, n - 1)
        return self.clock[0] + f * rate if f < 0 else self.clock[-1] + (f - n + 1) * rate

    def x_at(self, f):
        t = self._t(f)
        if len(self.ts) == 1:
            return self.xs[0] + (self.speed or 0.0) * (t - self.ts[0]) / self.fps
        if self.sigma > 0:
            return float(local_linear(self.ts, self.xs, t, self.sigma))
        if t <= self.ts[0]:
            j = 1
        elif t >= self.ts[-1]:
            j = len(self.ts) - 1
        else:
            j = int(np.searchsorted(self.ts, t))
            j = max(1, j)
        t0, t1, x0, x1 = self.ts[j - 1], self.ts[j], self.xs[j - 1], self.xs[j]
        return x0 + (x1 - x0) * (t - t0) / (t1 - t0) if t1 > t0 else x1

    def direction(self, f):
        """+1 if the swimmer moves towards larger x around frame f, -1 otherwise."""
        d = self.x_at(f + 3) - self.x_at(f - 3)
        if abs(d) < 1e-9:
            d = self.speed or 1.0
        return 1.0 if d > 0 else -1.0

    def speeds(self):
        return [(x1 - x0) * self.fps / (t1 - t0) for (t0, x0), (t1, x1) in zip(self.keys, self.keys[1:]) if t1 > t0]


# ===========================================================================
# Rendering
# ===========================================================================
def water_like(frame):
    """Pixels that look like pool water (also the floor lines seen through it)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    Hh, S, _ = cv2.split(hsv)
    return (Hh >= 85) & (Hh <= 125) & (S >= 95)


def swimmer_occluder(frame, footprints, keep, sc, min_blob=18):
    """
    Inside the given footprints (uint8 masks), pixels that do not look like
    water (arms, head, cap, splash) are drawn over the overlay. Isolated
    specks (sun glints) are ignored. Fixed TV graphics are always on top.
    """
    occ = (footprints.astype(bool) & ~water_like(frame)).astype(np.uint8)
    occ = cv2.morphologyEx(occ, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(occ, 8)
    good = np.zeros(n, bool)
    good[1:] = st[1:, cv2.CC_STAT_AREA] >= min_blob * sc * sc
    occ = cv2.GaussianBlur(good[lab].astype(np.float32), (0, 0), 0.8 * sc)
    occ[keep] = 1.0
    return np.clip(occ, 0, 1)


class Layer:
    """Supersampled alpha masks of pool-plane polygons in an image box."""

    def __init__(self, H, footprint_pool, shape, ss=4):
        h, w = shape[:2]
        box = to_img(H, footprint_pool)
        self.x0, self.y0 = (np.floor(box.min(0)).astype(int) - 3)
        x1, y1 = np.ceil(box.max(0)).astype(int) + 3
        self.x0c, self.y0c, self.x1c, self.y1c = max(0, self.x0), max(0, self.y0), min(w, x1), min(h, y1)
        self.ok = self.x1c > self.x0c and self.y1c > self.y0c and (x1 - self.x0) < 4 * w
        self.rw, self.rh, self.ss, self.H = x1 - self.x0, y1 - self.y0, ss, H

    def fill(self, polys_pool, holes_pool=()):
        m = np.zeros((self.rh * self.ss, self.rw * self.ss), np.uint8)
        conv = lambda P: np.round((to_img(self.H, P) - [self.x0, self.y0]) * self.ss * 16).astype(np.int32)
        cv2.fillPoly(m, [conv(P) for P in polys_pool], 255, cv2.LINE_AA, shift=4)
        if holes_pool:
            cv2.fillPoly(m, [conv(P) for P in holes_pool], 0, cv2.LINE_AA, shift=4)
        return cv2.resize(m.astype(np.float32) / 255, (self.rw, self.rh), interpolation=cv2.INTER_AREA)

    def composite(self, frame, occ, a_all, a_band, a_red, soften, op=(1.0, 1.0, 1.0)):
        """op = opacity of the (white, red, black outline) parts, 0..1."""
        if soften > 0:
            a_all = cv2.GaussianBlur(a_all, (0, 0), soften)
        o_white, o_red, o_out = op
        # coverage of each part (soft at the edges), then per-part opacity
        w_red = np.clip(a_red, 0, 1)
        w_white = np.clip(a_band - a_red, 0, 1)
        w_out = np.clip(a_all - a_band, 0, 1)
        k_red, k_white, k_out = w_red * o_red, w_white * o_white, w_out * o_out
        alpha_full = k_red + k_white + k_out
        safe = np.maximum(alpha_full, 1e-6)[..., None]
        col = (k_red[..., None] * RED + k_white[..., None] * WHITE + k_out[..., None] * BLACK) / safe
        sx, sy = self.x0c - self.x0, self.y0c - self.y0
        ex, ey = sx + (self.x1c - self.x0c), sy + (self.y1c - self.y0c)
        alpha = np.clip(alpha_full, 0, 1)[sy:ey, sx:ex] * (1 - occ[self.y0c:self.y1c, self.x0c:self.x1c])
        bg = frame[self.y0c:self.y1c, self.x0c:self.x1c].astype(np.float32)
        out = bg * (1 - alpha[..., None]) + col[sy:ey, sx:ex] * alpha[..., None]
        frame[self.y0c:self.y1c, self.x0c:self.x1c] = np.clip(out, 0, 255).astype(np.uint8)


@dataclass
class RingStyle:
    half_len: float = 1.5    # m, along the lane, to the outer edge of the white/red band
    half_wid: float = 1.0    # m, across the lane, same
    band: float = 0.28       # m
    outline: float = 0.045   # m
    start_deg: float = 0.0   # red starts here, clockwise from 12 o'clock (12 = far side)
    soften: float = 0.6
    opacity: tuple = (1.0, 1.0, 1.0)   # white, red, outline


def ellipse(c, a, b, sx, t):
    """Points of an ellipse in the pool plane; t clockwise from 12 o'clock (far side) as seen on screen."""
    return np.stack([c[0] + sx * a * np.sin(t), c[1] - b * np.cos(t)], 1)


def arc_param(a, b, frac, t0, n=2048):
    """Parametric angles covering `frac` of the ellipse perimeter from t0 (equal arc length)."""
    t = np.linspace(0, 2 * np.pi, n)
    seg = np.hypot(np.diff(a * np.sin(t)), np.diff(b * np.cos(t)))
    s = np.r_[0, np.cumsum(seg)]
    s0 = np.interp(t0 % (2 * np.pi), t, s)
    target = s0 + frac * s[-1]
    ss = np.linspace(s0, target, max(16, int(256 * frac)))
    return np.interp(ss % s[-1], s, t) + 2 * np.pi * (ss // s[-1])


def ring_footprint(c, st, sx):
    return ellipse(c, st.half_len + st.outline + 0.1, st.half_wid + st.outline + 0.1, sx,
                   np.linspace(0, 2 * np.pi, 96))


def render_ring(frame, occ, H, c, value, st, sx):
    value = float(np.clip(value, 0, 1))
    L = Layer(H, ring_footprint(c, st, sx), frame.shape)
    if not L.ok:
        return
    t = np.linspace(0, 2 * np.pi, 256)
    a, b, o, bd = st.half_len, st.half_wid, st.outline, st.band
    E = lambda da: ellipse(c, a + da, b + da, sx, t)
    a_all = L.fill([E(o)], [E(-bd - o)])
    a_band = L.fill([E(0)], [E(-bd)])
    if value <= 0.001:
        a_red = np.zeros_like(a_band)
    elif value >= 0.999:
        a_red = a_band
    else:
        tt = arc_param(a, b, value, np.radians(st.start_deg))
        outer = ellipse(c, a + 0.01, b + 0.01, sx, tt)
        inner = ellipse(c, a - bd - 0.01, b - bd - 0.01, sx, tt[::-1])
        a_red = np.minimum(L.fill([np.vstack([outer, inner])]), a_band)
    L.composite(frame, occ, a_all, a_band, a_red, st.soften, st.opacity)


@dataclass
class BarStyle:
    length: float = 5.0      # m, along the lane (white/red band)
    width: float = 0.7       # m, across the lane (white/red band)
    outline: float = 0.045   # m
    gap: float = 0.3         # m, between the swimmer (or the ring on that side) and the bar
    side: str = "behind"     # behind | ahead of the swimmer
    fill_from: str = "left"  # left | right (on screen) | swimmer
    soften: float = 0.6
    opacity: tuple = (1.0, 1.0, 1.0)   # white, red, outline


def bar_geometry(c, d, st, clear):
    """
    Near and far ends (pool x) of the bar band. d = swimming direction (+1/-1 along x);
    clear = distance from the swimmer's centre kept free on the bar's side (body or ring).
    """
    s = -d if st.side == "behind" else d
    near = c[0] + s * (clear + st.gap + st.outline)
    far = near + s * st.length
    return near, far


def render_bar(frame, occ, H, c, d, value, st, clear):
    value = float(np.clip(value, 0, 1))
    near, far = bar_geometry(c, d, st, clear)
    lo, hi = min(near, far), max(near, far)
    y0, y1, o = c[1] - st.width / 2, c[1] + st.width / 2, st.outline
    rect = lambda xa, xb, ya, yb: np.array([[xa, ya], [xb, ya], [xb, yb], [xa, yb]], float)
    L = Layer(H, rect(lo - o - 0.1, hi + o + 0.1, y0 - o - 0.1, y1 + o + 0.1), frame.shape)
    if not L.ok:
        return
    a_all = L.fill([rect(lo - o, hi + o, y0 - o, y1 + o)])
    a_band = L.fill([rect(lo, hi, y0, y1)])
    # which end the red starts from
    if st.fill_from == "swimmer":
        start = near
    else:
        pl, ph = to_img(H, [[lo, c[1]], [hi, c[1]]])
        left_is_lo = pl[0] < ph[0]
        start = lo if (st.fill_from == "left") == left_is_lo else hi
    end = start + (value * st.length if start == lo else -value * st.length)
    a_red = L.fill([rect(min(start, end), max(start, end), y0, y1)]) if value > 0.001 else np.zeros_like(a_band)
    L.composite(frame, occ, a_all, a_band, np.minimum(a_red, a_band), st.soften, st.opacity)


@dataclass
class PoolGeometry:
    lane_w: float = 2.5
    n_lanes: int = 10
    first_lane: int = 0      # number of the lane next to y = 0 (Paris 2024: 0; many pools: 1)
    length: float = 50.0

    def center_y(self, lane):
        return (lane - self.first_lane + 0.5) * self.lane_w

    def lane_of(self, y):
        return int(np.floor(y / self.lane_w)) + self.first_lane

    @property
    def width(self):
        return self.n_lanes * self.lane_w


def draw_lanes(vis, H, geo, highlight=None):
    xs = (-2, geo.length + 2)
    for k in range(0, geo.n_lanes + 1):
        P = to_img(H, np.stack([np.linspace(*xs, 200), np.full(200, k * geo.lane_w)], 1))
        ok = np.isfinite(P).all(1) & (np.abs(P) < 1e5).all(1)
        cv2.polylines(vis, [np.int32(P[ok])], False, (0, 255, 255), 1, cv2.LINE_AA)
    for xm in np.arange(0, geo.length + 0.1, 5):
        P = to_img(H, [[xm, 0], [xm, geo.width]])
        if np.isfinite(P).all() and (np.abs(P) < 1e5).all():
            cv2.line(vis, tuple(np.int32(P[0])), tuple(np.int32(P[1])), (0, 165, 255), 1, cv2.LINE_AA)
    if highlight is not None:
        P = to_img(H, np.stack([np.linspace(*xs, 200), np.full(200, geo.center_y(highlight))], 1))
        cv2.polylines(vis, [np.int32(P)], False, (0, 0, 255), 2, cv2.LINE_AA)


# ===========================================================================
# Values
# ===========================================================================
def load_values_csv(path, lanes):
    """CSV with a 'frame' column and one column per lane, named by its number: frame,4,3"""
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            missing = [str(ln) for ln in lanes if str(ln) not in r]
            if missing:
                sys.exit(f"--values-csv has no column for lane(s) {', '.join(missing)}")
            rows[int(r["frame"])] = tuple(float(r[str(ln)]) for ln in lanes)
    return rows


def parse_values(items, lanes, default=0.25):
    """['4=0.25', '3=0.6'] -> values in the order of `lanes` (others get the default)."""
    vals = {ln: default for ln in lanes}
    for it in items or []:
        try:
            ln, v = it.split("=")
            vals[int(ln)] = float(v)
        except ValueError:
            sys.exit(f"Bad --values item '{it}': expected LANE=VALUE, e.g. 4=0.25")
    return tuple(vals[ln] for ln in lanes)


def values_at(idx, table, default):
    if not table:
        return default
    keys = sorted(table)
    if idx <= keys[0]:
        return table[keys[0]]
    if idx >= keys[-1]:
        return table[keys[-1]]
    i = int(np.searchsorted(keys, idx))
    k0, k1 = keys[i - 1], keys[i]
    t = (idx - k0) / (k1 - k0)
    return tuple(np.array(table[k0]) + t * (np.array(table[k1]) - np.array(table[k0])))


# ===========================================================================
# Main
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    # what to draw, and for whom
    ap.add_argument("--donuts", type=int, nargs="+", default=[], metavar="LANE",
                    help="lanes whose swimmer gets a donut ring, e.g. --donuts 4 3")
    ap.add_argument("--bars", type=int, nargs="+", default=[], metavar="LANE",
                    help="lanes whose swimmer gets a bar, e.g. --bars 4")
    ap.add_argument("--values", nargs="+", metavar="LANE=VALUE",
                    help="red fraction (0..1) per lane, e.g. --values 4=0.25 3=0.6 (default 0.25)")
    ap.add_argument("--values-csv", help="values over time: CSV with columns frame,<lane>,<lane>,... "
                                         "(e.g. frame,4,3), interpolated between rows")
    ap.add_argument("--behind-swimmers", action="store_true",
                    help="let arms, heads and splash cover the rings and bars "
                         "(default: rings and bars are always fully visible on top)")
    # pool
    ap.add_argument("--calib", help="'[FRAME:]u,v=x,y;...' points (pixels = pool metres); FRAME defaults to "
                                    "--calib-frame")
    ap.add_argument("--calib-frame", type=int, default=0, help="frame the camera tracking is anchored to")
    ap.add_argument("--calib-click-frames", type=int, nargs="+",
                    help="frames to click calibration points on when --calib is not given "
                         "(default: first and last; add frames for long pans)")
    ap.add_argument("--lane-width", type=float, default=2.5)
    ap.add_argument("--lanes-total", type=int, default=10, help="number of lanes (Paris 2024: 10)")
    ap.add_argument("--first-lane", type=int, default=0,
                    help="number of the lane next to y = 0, the far side (Paris 2024: lanes 0-9 -> 0; "
                         "a pool numbered 1-8 -> 1)")
    ap.add_argument("--pool-length", type=float, default=50.0, help="50 or 25 (m)")
    ap.add_argument("--draw-past-walls", action="store_true",
                    help="don't hide the parts of rings and bars that reach beyond the pool walls")
    ap.add_argument("--keep-box", action="append", default=[], metavar="x,y,w,h",
                    help="fixed TV graphics: ignored by the camera tracking and kept on top; repeatable")
    # swimmers
    ap.add_argument("--keyframes", help="'LANE@FRAME=u,v;...' body centre of swimmers on some frames "
                                        "(lanes not drawn are ignored, so one string can hold every lane)")
    ap.add_argument("--click-frames", type=int, nargs="+",
                    help="frames to click the swimmers on when --keyframes is not given")
    ap.add_argument("--click-every", type=int, default=0,
                    help="click the swimmers every N frames (instead of first / middle / last)")
    ap.add_argument("--speed", type=float, help="m/s along +x for lanes with a single keyframe")
    ap.add_argument("--smooth", type=float, default=0.4,
                    help="smoothing of the swimmers' motion in seconds: a smooth curve through the keyframes "
                         "instead of straight segments (default 0.4; 0 = straight lines, exactly through "
                         "every keyframe; lower it if a swimmer turns at a wall during the clip)")
    ap.add_argument("--camera-smooth", type=float, default=1.5,
                    help="smoothing of the camera tracking, in frames (default 1.5; 0 = off)")
    ap.add_argument("--drop-repeats", action="store_true",
                    help="leave the repeated frames out and write the video at its true frame rate "
                         "(e.g. 25 fps): picture and overlays then move evenly, without the stutter of "
                         "a 25 -> 30 fps conversion")
    ap.add_argument("--keep-repeats", action="store_true",
                    help="don't detect repeated frames (by default overlays hold still on frames that "
                         "repeat the previous one, as in 25 -> 30 fps conversions)")
    # ring
    ap.add_argument("--ring-length", type=float, default=2.0, help="ring length along the lane (m, outer band edge)")
    ap.add_argument("--ring-width", type=float, default=2.0,
                    help="ring width across the lane (m, outer band edge); keep < lane width - 0.2")
    ap.add_argument("--band", type=float, default=0.28, help="width of the white/red band (m)")
    ap.add_argument("--outline", type=float, default=0, help="black outline (m)")
    ap.add_argument("--ring-position", choices=["behind", "center", "ahead"], default="behind",
                    help="behind the swimmer, following her like the bars (default), centred around her, "
                         "or ahead of her")
    ap.add_argument("--ring-gap", type=float, default=0.3,
                    help="space between the swimmer and a ring placed behind/ahead (m)")
    ap.add_argument("--body-length", type=float, default=2.0,
                    help="swimmer length kept clear around the body centre, head to feet (m); "
                         "rings and bars behind/ahead start beyond it")
    ap.add_argument("--start-deg", type=float, default=90.0,
                    help="where the ring's red starts, clockwise from 12 o'clock (12 = far side of the lane)")
    # opacity
    ap.add_argument("--opacity", type=float, default=0.8,
                    help="opacity of the whole ring and bar, 0..1 (sets all three below)")
    ap.add_argument("--white-opacity", type=float, default=0.8, help="opacity of the white part, 0..1 (default 0.8)")
    ap.add_argument("--red-opacity", type=float, default=0.8, help="opacity of the red part, 0..1 (default 0.8)")
    ap.add_argument("--outline-opacity", type=float, default=0.8, help="opacity of the black outline, 0..1 (default 0.8)")
    # bar
    ap.add_argument("--bar-length", type=float, default=3.0, help="bar length along the lane (m)")
    ap.add_argument("--bar-width", type=float, default=0.5, help="bar width across the lane (m)")
    ap.add_argument("--bar-gap", type=float, default=0.3,
                    help="space between the swimmer's ring area and the bar (m)")
    ap.add_argument("--bar-side", choices=["behind", "ahead"], default="behind")
    ap.add_argument("--fill-from", choices=["left", "right", "swimmer"], default="left",
                    help="end of the bar where the red starts (left/right on screen, or the swimmer's end)")
    ap.add_argument("--display-width", type=int, default=1280,
                    help="width (px) of the click windows; frames are scaled to fit (default 1280)")
    ap.add_argument("--debug", action="store_true", help="draw ropes, 5 m lines, swimmer centres and keyframes")
    args = ap.parse_args()

    global DISPLAY_WIDTH
    DISPLAY_WIDTH = args.display_width
    donut_lanes, bar_lanes = list(dict.fromkeys(args.donuts)), list(dict.fromkeys(args.bars))
    if not donut_lanes and not bar_lanes:
        sys.exit("Nothing to draw: give --donuts LANE ... and/or --bars LANE ...")
    lanes = list(dict.fromkeys(donut_lanes + bar_lanes))             # every target swimmer
    geo = PoolGeometry(args.lane_width, args.lanes_total, args.first_lane, args.pool_length)
    bad = [ln for ln in lanes if not geo.first_lane <= ln < geo.first_lane + geo.n_lanes]
    if bad:
        sys.exit(f"Lane(s) {bad} are not in this pool (lanes {geo.first_lane}-{geo.first_lane + geo.n_lanes - 1}); "
                 "see --first-lane / --lanes-total")
    vals0 = parse_values(args.values, lanes)

    frames, fps = read_frames(args.input)
    n = len(frames)
    h, w = frames[0].shape[:2]
    sc = h / 1080.0
    keep = np.zeros((h, w), bool)
    for b in args.keep_box:
        x, y, bw, bh = (int(v) for v in b.split(","))
        keep[max(0, y):y + bh, max(0, x):x + bw] = True
    if not 0 <= args.calib_frame < n:
        sys.exit(f"--calib-frame {args.calib_frame} is outside the clip (0-{n - 1})")
    print(f"{n} frames, {w}x{h}, {fps:.2f} fps; donuts on lanes {donut_lanes or '-'}, bars on lanes {bar_lanes or '-'}")

    # 1. camera tracking and calibration
    cf = args.calib_frame
    A = camera_chain(frames, keep, cf, sc)
    dup = find_duplicates(frames) if not args.keep_repeats else np.zeros(n, bool)
    clock = source_clock(dup)
    fps_src = fps * (clock[-1] + 1) / n
    if dup.any():
        print(f"{int(dup.sum())} repeated frames (frame-rate conversion, source ~{fps_src:.1f} fps): "
              "overlays hold still on them, like the picture")
    A = smooth_camera(A, clock, dup, args.camera_smooth, frames[0].shape)
    calib = args.calib or click_calibration_frames(frames, args.calib_click_frames or sorted({0, n - 1}))
    pt_frames, img_pts, pool_pts = parse_calib(calib, cf)
    if (pt_frames < 0).any() or (pt_frames >= n).any():
        sys.exit("A calibration point refers to a frame outside the clip.")
    # points marked on other frames are carried onto the calibration frame by the camera tracking;
    # points far apart along the pool (as the camera pans) make the perspective accurate everywhere
    ref_pts = np.vstack([cv2.perspectiveTransform(np.float64([[p]]), A[f])[0] for f, p in zip(pt_frames, img_pts)])
    H0, _ = cv2.findHomography(pool_pts, ref_pts, 0)
    if H0 is None:
        sys.exit("Calibration failed: use at least 4 points on 2+ ropes and 2+ distances along the pool.")
    err = np.linalg.norm(to_img(H0, pool_pts) - ref_pts, axis=1)
    print(f"Calibration: {len(img_pts)} points on {len(set(pt_frames.tolist()))} frame(s), "
          f"fit error mean {err.mean():.1f} px, max {err.max():.1f} px")
    if err.max() > 10 * sc:
        print("Warning: a calibration point is far off; check its pool coordinates (run with --debug).")
    Hs = [np.linalg.inv(Ai) @ H0 for Ai in A]          # pool -> frame i
    Hs = [Hi / Hi[2, 2] for Hi in Hs]

    # 2. swimmers
    kf = parse_keyframes(args.keyframes) if args.keyframes else None
    if kf is None:
        if args.click_frames:
            cfr = args.click_frames
        elif args.click_every > 0:
            cfr = sorted(set(range(0, n, args.click_every)) | {n - 1})
        else:
            cfr = sorted({0, n // 2, n - 1})
        kf = parse_keyframes(click_keyframes(frames, Hs, lanes, geo, cfr))
    paths = {}
    per_lane = {ln: [] for ln in lanes}
    for ln, f, u, v in kf:
        if ln not in per_lane:
            continue
        if not 0 <= f < n:
            print(f"Warning: keyframe {ln}@{f} is outside the clip; ignored.")
            continue
        x, y = to_pool(Hs[f], [(u, v)])[0]
        if geo.lane_of(y) != ln:
            print(f"Warning: keyframe {ln}@{f} lies in lane {geo.lane_of(y)}; using only its position along the pool.")
        per_lane[ln].append((f, float(x)))
    for ln, keys in per_lane.items():
        if not keys:
            sys.exit(f"No keyframe for lane {ln}: mark that swimmer on at least one frame.")
        if len(keys) == 1 and args.speed is None:
            print(f"Warning: lane {ln} has one keyframe and no --speed: its overlay will not move.")
        paths[ln] = LanePath(keys, clock, fps_src, args.speed, sigma=args.smooth * fps_src)
        sp = paths[ln].speeds()
        print(f"Lane {ln}: {len(keys)} keyframe(s)" + (f", {', '.join(f'{abs(v):.2f}' for v in sp)} m/s" if sp else ""))

    # 3. render
    base = 1.0 if args.opacity is None else args.opacity
    pick = lambda v: float(np.clip(base if v is None else v, 0, 1))
    op = (pick(args.white_opacity), pick(args.red_opacity), pick(args.outline_opacity))
    ring = RingStyle(half_len=args.ring_length / 2, half_wid=args.ring_width / 2, band=args.band,
                     outline=args.outline, start_deg=args.start_deg, soften=0.6 * sc, opacity=op)
    bar = BarStyle(length=args.bar_length, width=args.bar_width, outline=args.outline, gap=args.bar_gap,
                   side=args.bar_side, fill_from=args.fill_from, soften=0.6 * sc, opacity=op)
    if donut_lanes and ring.half_wid + ring.outline > geo.lane_w / 2:
        print("Warning: the ring is wider than the lane; it will cover the lane ropes.")
    table = load_values_csv(args.values_csv, lanes) if args.values_csv else None
    ring_sign = {"behind": -1, "center": 0, "ahead": 1}[args.ring_position]
    ring_shift = args.body_length / 2 + args.ring_gap + ring.half_len + ring.outline   # centre offset (m)
    order = sorted(range(len(lanes)), key=lambda k: geo.center_y(lanes[k]))      # far lanes first

    def outside_pool(H):
        """1 beyond the pool walls, 0 on the water."""
        e = np.linspace(0, 1, 101)
        L, W = geo.length, geo.width
        edge = np.vstack([np.c_[e * L, np.zeros_like(e)], np.c_[np.full_like(e, L), e * W],
                          np.c_[(1 - e) * L, np.full_like(e, W)], np.c_[np.zeros_like(e), (1 - e) * W]])
        P = np.clip(to_img(H, edge), -4 * w, 5 * w)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.int32(np.round(P))], 1, cv2.LINE_AA)
        return 1.0 - cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.8 * sc)

    def render(i):
        frame = frames[i]
        out = frame.copy()
        H = Hs[i]
        cs = {ln: np.array([paths[ln].x_at(i), geo.center_y(ln)]) for ln in lanes}
        dirs = {ln: paths[ln].direction(i) for ln in lanes}

        def ring_center(ln):
            """Ring centre: on the swimmer, or behind / ahead of her along the lane."""
            return cs[ln] + [ring_sign * dirs[ln] * ring_shift, 0.0]

        def bar_clear(ln):
            """Distance from the swimmer's centre the bar keeps free (her body, and her ring if in the way)."""
            clear = args.body_length / 2
            if ln in donut_lanes:
                bar_sign = -1 if bar.side == "behind" else 1
                if ring_sign == 0:
                    clear = max(clear, ring.half_len + ring.outline)
                elif ring_sign == bar_sign:
                    clear = ring_shift + ring.half_len + ring.outline
            return clear

        # screen-clockwise rings: sx = +1 when the pool's +x points right on screen
        c0 = cs[lanes[0]]
        p0, p1 = to_img(H, [c0, c0 + [1, 0]])
        sx = 1.0 if p1[0] > p0[0] else -1.0
        vals = dict(zip(lanes, values_at(i, table, vals0)))
        # what may cover the overlays: TV graphics, beyond the walls, and (optionally) the swimmers
        cover = keep.astype(np.float32)
        if not args.draw_past_walls:
            cover = np.maximum(cover, outside_pool(H))
        if args.behind_swimmers:
            fp = np.zeros((h, w), np.uint8)
            for ln in donut_lanes:
                cv2.fillPoly(fp, [np.int32(np.round(to_img(H, ring_footprint(ring_center(ln), ring, sx))))], 1)
            for ln in bar_lanes:
                near, far = bar_geometry(cs[ln], dirs[ln], bar, bar_clear(ln))
                lo, hi = min(near, far) - 0.2, max(near, far) + 0.2
                y0, y1 = cs[ln][1] - bar.width, cs[ln][1] + bar.width
                cv2.fillPoly(fp, [np.int32(np.round(to_img(H, [[lo, y0], [hi, y0], [hi, y1], [lo, y1]])))], 1)
            cover = np.maximum(cover, swimmer_occluder(frame, fp, keep, sc))
        for k in order:                                   # far lanes first
            ln = lanes[k]
            if ln in bar_lanes:
                render_bar(out, cover, H, cs[ln], dirs[ln], vals[ln], bar, bar_clear(ln))
            if ln in donut_lanes:
                render_ring(out, cover, H, ring_center(ln), vals[ln], ring, sx)
        if args.debug:
            draw_lanes(out, H, geo)
            for ln, c in cs.items():
                p = to_img(H, [c])[0]
                cv2.drawMarker(out, (int(p[0]), int(p[1])), (0, 0, 255), cv2.MARKER_CROSS, int(20 * sc), 2)
                cv2.putText(out, str(ln), (int(p[0]) + 8, int(p[1]) - 8), 0, 0.8 * sc, (0, 0, 255), 2, cv2.LINE_AA)
            for ln, f, u, v in kf:
                if f == i:
                    cv2.circle(out, (int(u), int(v)), int(12 * sc), (255, 0, 255), 2, cv2.LINE_AA)
            here = pool_pts[pt_frames == i]
            for p in (to_img(H, here) if len(here) else []):
                cv2.circle(out, (int(p[0]), int(p[1])), int(6 * sc), (0, 165, 255), 2, cv2.LINE_AA)
        return out

    drop = args.drop_repeats and dup.any()
    out_fps = fps_src if drop else fps
    if args.drop_repeats and not dup.any():
        print("No repeated frames found; writing all frames.")

    def gen():
        for i in range(n):
            if i % 30 == 0:
                print(f"  rendering frame {i}/{n}", flush=True)
            if drop and dup[i]:
                continue
            yield render(i)

    if drop:
        print(f"Writing {int((~dup).sum())} frames at {out_fps:.2f} fps (repeated frames left out)")
    write_video(gen(), args.output, out_fps, (w, h), args.input)
    print(f"Done -> {args.output}")


if __name__ == "__main__":
    main()