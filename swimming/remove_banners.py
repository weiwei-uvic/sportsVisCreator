#!/usr/bin/env python3
"""
remove_banners.py
=================
Remove the broadcaster's augmented-reality banners (name plates with flags,
"+4.8M" distance plates) from a swimming clip, so you can draw your own.

How it works
------------
1. You mark each banner once: a box around it on one frame (the anchor) and
   the frames during which it is on screen. Without --banner, the script opens
   the anchor frame and you drag a box around each banner.
2. Tracking: each banner is followed forwards and backwards from the anchor
   with template matching (flag, plate and text stay the same while digits
   change). During its fade-in / fade-out, when the match is weak, the box
   keeps the last good position and speed.
3. Camera alignment: frame-to-frame homographies (SIFT + RANSAC) chained
   onto the middle frame, with banners and fixed TV graphics (--keep-box) left
   out, so a camera that pans a long way or zooms is fine.
4. Fill: each covered pixel takes the temporal median of the same pool point
   over the frames (within --window) where it was in view and not covered.
   Swimmers move on, so the median gives clean water and lane ropes. The edge
   is feathered.
   While a plate fades or wipes in/out, only the columns of its box where the
   plate is actually drawn are replaced, so a swimmer coming out from under it
   shows again.

Limits
------
* A swimmer who is underneath a banner is replaced by water in those frames
  (the broadcaster drew over them; nothing in the video shows what was there).
* Fixed graphics that are on screen the whole clip (clock, score box, logo)
  cannot be filled from other frames: leave them or crop them away.

Video format
------------
Tuned for 1920x1080 at 30 fps. The pixel settings (--pad, --weak-pad,
--feather, tracking step, alignment tolerance, ...) scale with the video
height and the frame settings (--spread, --window) with the frame rate, so
other sizes still work. --banner and --keep-box are always in pixels of the
video you process. All frames are held in memory: about 6 MB per 1080p frame,
so ~5.6 GB for 30 s; process long races in pieces.

The output is H.264 with the original audio when ffmpeg is installed
(otherwise MPEG-4 without audio).

Needs only OpenCV and NumPy (ffmpeg optional).

Usage
-----
    python remove_banners.py clip.mp4 clean.mp4 \
        --banner "0-149@60=927,255,428,83" \
        --banner "0-137@60=638,380,453,83" \
        --banner "0-149@60=1152,465,474,87" \
        --keep-box 180,900,518,143 --keep-box 1395,848,345,188 --keep-box 1680,42,165,83 \
        --plate-diff 0

    --banner "F0-F1@A=x,y,w,h"   banner on screen from frame F0 to F1, boxed at
                                  frame A (pixels: top-left corner, width, height)
    --keep-box x,y,w,h            fixed TV graphics (clock, score box, logo); always pass
                                  these when the camera moves
    --plate-diff 0                always replace the whole box, also while a plate fades
                                  (best when no swimmer passes under the plates)
    --anchor A                    frame to drag boxes on when --banner is not given
    --display-width 1000          size of that window (the frame is scaled to fit your
                                  screen; boxes are still saved in video pixels)
    --debug-masks masks.mp4       the tracked boxes drawn in red, for checking
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np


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


# ---------------------------------------------------------------------------
# Banner specs
# ---------------------------------------------------------------------------
def parse_banner(s: str):
    try:
        rng, box = s.split("=")
        frames, anchor = rng.split("@")
        f0, f1 = (int(v) for v in frames.split("-"))
        x, y, w, h = (int(float(v)) for v in box.split(","))
        return dict(f0=f0, f1=f1, anchor=int(anchor), box=(x, y, w, h))
    except ValueError:
        sys.exit(f"Bad --banner '{s}': expected F0-F1@A=x,y,w,h, e.g. 0-70@50=552,205,276,40")


def click_banners(frames, anchor, display_width=1280):
    """
    Drag a box around each banner on the anchor frame, then type its frame range.
    The frame is shown scaled down to `display_width` pixels so the whole pool fits on a
    laptop screen; the boxes are converted back to the video's own pixels.
    """
    frame = frames[anchor]
    fh, fw = frame.shape[:2]
    s = min(1.0, display_width / fw)
    shown = cv2.resize(frame, (round(fw * s), round(fh * s)), interpolation=cv2.INTER_AREA) if s < 1 else frame
    print(f"\nFrame {anchor}: drag a box around each banner, Enter/Space after each, Esc when done.")
    win = f"Banners on frame {anchor}"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    boxes = cv2.selectROIs(win, shown, showCrosshair=False)
    cv2.destroyAllWindows()
    specs = []
    for b in boxes:
        x, y, w, h = (int(round(v / s)) for v in b)              # back to video pixels
        rng = input(f"box {x},{y},{w},{h}: first and last frame it is on screen (e.g. 0-70): ").strip()
        f0, f1 = (int(v) for v in rng.split("-"))
        specs.append(dict(f0=f0, f1=f1, anchor=anchor, box=(x, y, w, h)))
    args = " ".join(f'--banner "{s["f0"]}-{s["f1"]}@{anchor}={x},{y},{w},{h}"'
                    for s, (x, y, w, h) in zip(specs, [s["box"] for s in specs]))
    print(f"Banners: {args}  (pass this next time to skip clicking)")
    return specs


# ---------------------------------------------------------------------------
# Tracking
# ---------------------------------------------------------------------------
def track_banner(grays, spec, max_step=12, good=0.8, learn=0.1):
    """
    Box (x, y, w, h) of one banner on every frame of its range, by template
    matching. Plates glide slowly, so the search is limited to `max_step`
    pixels per frame around the predicted position. Only confident matches
    (score >= good) move the box and teach the speed; while a plate fades or
    wipes in/out it coasts at that speed.
    """
    n = len(grays)
    H, W = grays[0].shape
    x, y, w, h = spec["box"]
    a = spec["anchor"]
    f0, f1 = max(0, spec["f0"]), min(n - 1, spec["f1"])
    tmpl0 = grays[a][y:y + h, x:x + w].astype(np.float32)
    boxes = {a: (x, y)}
    scores = {a: 1.0}
    for step, stop in ((1, f1), (-1, f0)):
        px, py = float(x), float(y)
        vx = vy = 0.0
        tmpl = tmpl0.copy()
        for i in range(a + step, stop + step, step):
            ex, ey = px + vx, py + vy
            sx0, sy0 = int(round(max(0, ex - max_step))), int(round(max(0, ey - max_step)))
            sx1, sy1 = int(round(min(W, ex + w + max_step))), int(round(min(H, ey + h + max_step)))
            region = grays[i][sy0:sy1, sx0:sx1].astype(np.float32)
            best = -1.0
            if region.shape[0] >= h and region.shape[1] >= w:
                r = cv2.matchTemplate(region, tmpl, cv2.TM_CCOEFF_NORMED)
                _, best, _, loc = cv2.minMaxLoc(r)
            if best >= good:
                nx, ny = sx0 + loc[0], sy0 + loc[1]
                vx, vy = 0.7 * vx + 0.3 * (nx - px), 0.7 * vy + 0.3 * (ny - py)
                px, py = float(nx), float(ny)
                patch = grays[i][ny:ny + h, nx:nx + w].astype(np.float32)
                tmpl = (1 - learn) * tmpl + learn * patch       # follow slow changes (digits, light)
            else:                                               # fading / wiping: coast
                px, py = ex, ey
            boxes[i] = (int(round(px)), int(round(py)))
            scores[i] = best
    return {i: (bx, by, w, h) for i, (bx, by) in boxes.items()}, scores


# ---------------------------------------------------------------------------
# Camera alignment
# ---------------------------------------------------------------------------
def align_chain(frames, masks, keep, ref_idx, sc=1.0):
    """
    Homography of every frame onto the reference frame, chained from
    frame-to-frame matches, so a camera that pans a long way is fine.
    Banners and fixed TV graphics are left out of the matching (graphics stay
    put on screen while the pool moves); RANSAC drops the swimmers.
    """
    sift = cv2.SIFT_create(4000)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    feats = []
    for f, m in zip(frames, masks):
        k = int(22 * sc) | 1
        bad = cv2.dilate(m, np.ones((k, k), np.uint8)).astype(bool) | keep
        feats.append(sift.detectAndCompute(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY),
                                           np.where(bad, 0, 255).astype(np.uint8)))

    def pair(i, j):
        """Homography mapping frame i onto frame j (identity if matching fails)."""
        (ki, di), (kj, dj) = feats[i], feats[j]
        if di is None or dj is None or len(ki) < 20 or len(kj) < 20:
            return np.eye(3), 0
        good = [m for m, n2 in bf.knnMatch(di, dj, k=2) if m.distance < 0.75 * n2.distance]
        if len(good) < 20:
            return np.eye(3), 0
        src = np.float32([ki[m.queryIdx].pt for m in good])
        dst = np.float32([kj[m.trainIdx].pt for m in good])
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0 * sc)
        if H is None or inl.sum() < 20:
            return np.eye(3), 0
        return H, int(inl.sum())

    n = len(frames)
    Hs = [None] * n
    Hs[ref_idx] = np.eye(3)
    weak = 0
    for i in range(ref_idx + 1, n):
        M, k = pair(i, i - 1)
        weak += k == 0
        Hs[i] = Hs[i - 1] @ M
    for i in range(ref_idx - 1, -1, -1):
        M, k = pair(i, i + 1)
        weak += k == 0
        Hs[i] = Hs[i + 1] @ M
    if weak:
        print(f"Warning: camera alignment failed between {weak} pairs of frames")
    return [H / H[2, 2] for H in Hs]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--banner", action="append", default=[], metavar="F0-F1@A=x,y,w,h",
                    help="a banner on screen from frame F0 to F1, boxed on frame A; repeatable")
    ap.add_argument("--keep-box", action="append", default=[], metavar="x,y,w,h",
                    help="fixed TV graphics (clock, score box, logo): ignored by the camera alignment, "
                         "never used as fill and left as they are; repeatable")
    ap.add_argument("--display-width", type=int, default=1280,
                    help="width (px) of the window for dragging boxes; the frame is scaled to fit "
                         "(default 1280; e.g. 1000 for a small laptop screen)")
    ap.add_argument("--anchor", type=int, help="frame to drag boxes on when --banner is not given "
                                               "(default: middle frame)")
    ap.add_argument("--pad", type=float, default=9, help="pixels added around each box (default 9 at 1080p)")
    ap.add_argument("--weak-pad", type=float, default=60,
                    help="extra pixels left/right of a box while its banner fades or wipes in/out "
                         "(default 60 at 1080p)")
    ap.add_argument("--plate-diff", type=int, default=12,
                    help="colour difference from clean water over most of a column that counts as plate "
                         "while it fades or wipes (default 12)")
    ap.add_argument("--spread", type=int, default=2,
                    help="also cover each banner this many frames before/after its range (default 2 at 30 fps)")
    ap.add_argument("--window", type=int, default=75,
                    help="frames on each side whose uncovered pixels feed the fill (default 75 at 30 fps)")
    ap.add_argument("--feather", type=float, default=4.5, help="blur (px) of the fill edge (default 4.5 at 1080p)")
    ap.add_argument("--track-step", type=float, default=12,
                    help="most a banner may move between frames, in pixels (default 12 at 1080p)")
    ap.add_argument("--debug-masks", help="also write a video with the covered areas shown in red")
    args = ap.parse_args()

    frames, fps = read_frames(args.input)
    n = len(frames)
    h, w = frames[0].shape[:2]
    # settings are given for 1080p / 30 fps; scale them to this video
    sc, ft = h / 1080.0, fps / 30.0
    if (w, h) != (1920, 1080) or abs(fps - 30) > 0.5:
        print(f"Note: video is {w}x{h} at {fps:.2f} fps; pixel settings x{sc:.2f}, frame settings x{ft:.2f}")
    pad = max(1, int(round(args.pad * sc)))
    weak_pad = int(round(args.weak_pad * sc))
    feather = args.feather * sc
    spread = int(round(args.spread * ft))
    window = max(1, int(round(args.window * ft)))
    track_step = max(2, int(round(args.track_step * sc)))
    odd = lambda v: max(1, int(round(v * sc))) | 1          # odd kernel size scaled to the video
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    keep = np.zeros((h, w), bool)
    for b in args.keep_box:
        x, y, bw, bh = (int(v) for v in b.split(","))
        keep[max(0, y):y + bh, max(0, x):x + bw] = True

    specs = [parse_banner(s) for s in args.banner] or click_banners(
        frames, args.anchor if args.anchor is not None else n // 2, args.display_width)
    if not specs:
        sys.exit("No banners given.")

    # 1. track every banner and build the per-frame masks
    masks = [np.zeros((h, w), np.uint8) for _ in range(n)]
    tracks = []
    unsure_boxes: dict[int, list] = {}       # frame -> boxes of banners that are fading / wiping
    for k, s in enumerate(specs):
        if not s["f0"] <= s["anchor"] <= s["f1"]:
            sys.exit(f"Banner {k + 1}: anchor frame {s['anchor']} is outside its range {s['f0']}-{s['f1']}.")
        boxes, scores = track_banner(grays, s, max_step=track_step)
        tracks.append((s, boxes, scores))
        weak = sum(1 for v in scores.values() if v < 0.8)
        print(f"Banner {k + 1}: frames {s['f0']}-{s['f1']}, tracked; weak match on {weak} frames "
              f"(fades, held at the predicted position)")
        lo, hi = min(boxes), max(boxes)
        for i in range(max(0, lo - spread), min(n, hi + spread + 1)):
            j = min(max(i, lo), hi)
            bx, by, bw, bh = boxes[j]
            p = pad
            unsure = scores.get(j, 0) < 0.8 or j != i
            px = p + (weak_pad if unsure else 0)                         # unsure: wider box
            cv2.rectangle(masks[i], (bx - px, by - p), (bx + bw + px, by + bh + p), 1, -1)
            if unsure:
                unsure_boxes.setdefault(i, []).append((bx - px, by - p, bx + bw + px, by + bh + p))

    # 2. camera alignment onto the middle frame
    ref = n // 2
    Hs = align_chain(frames, masks, keep, ref, sc)
    pan = [cv2.perspectiveTransform(np.float32([[[w / 2, h / 2]]]), H)[0, 0] for H in Hs]
    pan = np.array(pan)
    print(f"Camera moves {np.ptp(pan[:, 0]):.0f} px across and {np.ptp(pan[:, 1]):.0f} px up/down over the clip")

    # 3. water fill: each covered pixel takes the temporal median of the same pool point
    #    in the other frames where it was in view and not covered
    fills = {}
    inpainted = 0
    bad_px = [(m > 0) | keep for m in masks]
    for i in range(n):
        if not masks[i].any():
            continue
        ys, xs = np.nonzero(cv2.dilate(masks[i], np.ones((odd(7), odd(7)), np.uint8)))
        pts = np.float32(np.c_[xs, ys]).reshape(-1, 1, 2)
        vals, oks = [], []
        for j in range(max(0, i - window), min(n, i + window + 1)):
            if j == i:
                continue
            G = np.linalg.inv(Hs[j]) @ Hs[i]                          # frame i -> frame j
            q = cv2.perspectiveTransform(pts, G).reshape(-1, 2)
            inside = (q[:, 0] >= 0) & (q[:, 0] <= w - 1) & (q[:, 1] >= 0) & (q[:, 1] <= h - 1)
            k = len(q)
            rows = -(-k // 1024)                                      # remap rows must stay < 32767
            mx = np.zeros(rows * 1024, np.float32)
            my = np.zeros(rows * 1024, np.float32)
            mx[:k], my[:k] = q[:, 0], q[:, 1]
            v = cv2.remap(frames[j], mx.reshape(rows, 1024), my.reshape(rows, 1024), cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)[:k]
            qi, qj = np.clip(np.round(q[:, 1]).astype(int), 0, h - 1), np.clip(np.round(q[:, 0]).astype(int), 0, w - 1)
            ok = inside & ~bad_px[j][qi, qj]
            vals.append(v)
            oks.append(ok)
        if vals:
            samples = np.stack(vals)                                  # t, k, 3
            ok = np.stack(oks)                                        # t, k
            cnt = ok.sum(0)
            key = np.where(ok[..., None], samples.astype(np.int16), 999)   # invalid samples sort last
            key.sort(axis=0)
            mid = np.clip((cnt - 1) // 2, 0, None)
            med = np.take_along_axis(key, mid[None, :, None].repeat(3, 2), 0)[0]
        else:
            cnt = np.zeros(len(xs), int)
            med = np.zeros((len(xs), 3), np.int16)
        fill = frames[i].copy()
        have = cnt > 0
        fill[ys[have], xs[have]] = med[have].astype(np.uint8)
        hole = np.zeros((h, w), np.uint8)
        hole[ys[~have], xs[~have]] = 1
        hole &= masks[i]
        if hole.any():                           # never uncovered in the window: classic inpainting
            inpainted += int(hole.sum())
            fill = cv2.inpaint(fill, hole, max(3, int(round(7 * sc))), cv2.INPAINT_TELEA)
        fills[i] = fill
    if inpainted:
        print(f"{inpainted} covered pixels were never uncovered in the window and were inpainted")

    # 4. while a banner fades or wipes, cover only the columns where its plate is drawn
    #    (a plate fills its box from top to bottom; a swimmer only crosses part of it)
    final = [m.copy() for m in masks]
    for i, blist in unsure_boxes.items():
        if i not in fills:
            continue
        diff = np.abs(frames[i].astype(np.int16) - fills[i].astype(np.int16)).max(2)
        diff = cv2.medianBlur(np.clip(diff, 0, 255).astype(np.uint8), min(odd(7), 7))
        drop = np.zeros((h, w), bool)
        for x0, y0, x1, y1 in blist:
            x0c, y0c, x1c, y1c = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
            if x1c <= x0c or y1c <= y0c:
                continue
            band = diff[y0c + (y1c - y0c) // 5: y1c - (y1c - y0c) // 5, x0c:x1c]
            # a plate, even a faint one, lifts the whole column; a swimmer only part of it
            cols = (np.percentile(band, 30, axis=0) > args.plate_diff).astype(np.uint8)[None]
            cols = cv2.morphologyEx(cols, cv2.MORPH_CLOSE, np.ones((1, odd(37)), np.uint8))
            cols = cv2.morphologyEx(cols, cv2.MORPH_OPEN, np.ones((1, odd(46)), np.uint8))   # no thin slivers
            cols = cv2.dilate(cols, np.ones((1, 2 * pad + 1), np.uint8))[0].astype(bool)
            drop[y0c:y1c, x0c:x1c] |= ~cols[None, :]
        # drop columns without plate, unless a confident banner box also covers them
        sure = np.zeros((h, w), bool)
        for k, (s_, boxes_, scores_) in enumerate(tracks):
            if i in boxes_ and scores_.get(i, 0) >= 0.8:
                bx, by, bw, bh = boxes_[i]
                sure[max(0, by - pad):by + bh + pad, max(0, bx - pad):bx + bw + pad] = True
        final[i][drop & ~sure] = 0
    masks = final
    for m in masks:
        m[keep] = 0

    # 5. compose and write
    ffmpeg = shutil.which("ffmpeg")
    tmp_path = None
    if ffmpeg:
        fd, tmp_path = tempfile.mkstemp(suffix=".mp4", dir=os.path.dirname(os.path.abspath(args.output)))
        os.close(fd)
    writer = cv2.VideoWriter(tmp_path or args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    dbg = cv2.VideoWriter(args.debug_masks, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)) if args.debug_masks else None
    for i in range(n):
        out = frames[i].astype(np.float32)
        if i in fills:
            hard = masks[i] > 0
            af = cv2.GaussianBlur(cv2.dilate(masks[i], np.ones((odd(4), odd(4)), np.uint8)).astype(np.float32),
                                  (0, 0), feather) if feather > 0 else hard.astype(np.float32)
            af[hard] = 1.0
            out = out * (1 - af[..., None]) + fills[i].astype(np.float32) * af[..., None]
        writer.write(np.clip(out, 0, 255).astype(np.uint8))
        if dbg is not None:
            d = frames[i].copy()
            sel = masks[i] > 0
            d[sel] = (0.5 * d[sel] + [0, 0, 127]).astype(np.uint8)
            dbg.write(d)
    writer.release()
    if dbg is not None:
        dbg.release()
    if tmp_path:                                  # H.264 + the original audio
        cmd = [ffmpeg, "-v", "error", "-y", "-i", tmp_path, "-i", args.input, "-map", "0:v", "-map", "1:a?",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "copy",
               args.output]
        r = subprocess.run(cmd)
        if r.returncode == 0:
            os.remove(tmp_path)
        else:
            os.replace(tmp_path, args.output)
            print("ffmpeg failed; wrote MPEG-4 video without audio instead")
    print(f"Done -> {args.output}")


if __name__ == "__main__":
    main()