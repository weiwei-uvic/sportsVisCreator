#!/usr/bin/env python3
"""
swim_vis.py
===========
Embedded donut rings and bars for two swimmers in a swimming broadcast clip
with a moving (turning / zooming) camera.

* The pool is calibrated once on the first frame (pool metres <-> pixels),
  then the camera is followed frame to frame and kept on course by snapping
  to the detected lane ropes (across the pool) and red buoys (along it).
* Swimmers: you mark each target swimmer on a few frames (default: the first
  and the last). Each mark is converted to a position along the pool with
  that frame's camera mapping, and the swimmer moves along the lane at
  constant speed between marks. This works even when the swimmers are
  mostly underwater. Swimmers hold a near-constant speed over a few seconds
  mid-race; add marks around a start, turn or finish.
  (--sam3 finds them with SAM 3 segmentation instead.)
* The ring lies flat on the water, centred on the lane's centre line at the
  swimmer's position, and whatever does not look like water inside it
  (splash, arms, head, cap) is drawn over it. The bar faces the camera,
  floats above the swimmer and is sized for the swimmer's distance.

Placement behind the swimmer
----------------------------
By default the rings and bars sit ON the swimmer. Use --behind METRES to
shift them behind the swimmer (opposite to their direction of travel),
so they trail the feet in the same lane. --behind-smooth 0..1 damps the
direction flip at a turn.

Standalone: needs OpenCV, NumPy and tqdm (SAM 3 only with --sam3).

Pool coordinates
----------------
Metres on the water surface. x runs ALONG the pool, measured from one line
of red buoys on the lane ropes (choose any visible one as x = 0). y runs
ACROSS the pool: rope k (counted from the far side, rope 0 being the first
rope after the far wall's outer lane) is at y = k x lane width. Lane n lies
between ropes n-1 and n, so with 2.5 m lanes lane 4 is between y = 7.5 and 10.

Calibration
-----------
--calib "u,v=x,y;u,v=x,y;..."   at least 4 points on the FIRST clip frame,
on at least 2 ropes and 2 buoy lines. Red buoys on the ropes are ideal: at
the Rio 2016 pool they are 10 m apart along the pool. Without --calib, click
the points and type their coordinates in the terminal.

Marking the swimmers
--------------------
Without --keyframes the first and last frames are shown (or the frames in
--click-frames) with the lanes drawn: click the centre of the swimmer in
each target lane. The script prints a --keyframes string to reuse:
    --keyframes "4@0=480,320;4@124=415,338;7@0=880,484;7@124=690,525"
(LANE@FRAME=u,v, FRAME = video frame number, u,v = pixel). Without a display,
read the pixel positions in an image viewer and type them like this.

Usage
-----
    python swim_vis.py clip.mp4 out.mp4 --lanes 4 7 --values 0.25 0.6 \
        --calib "124.8,360.3=0,7.5;..." --ignore-box 925,640,240,60

    --style donuts | bars | both (default both)
    --values-csv file with columns frame,p1,p2 (p1 = first lane) for values over time
    --bar-length diameter (default, 2 m) | perimeter | lane | <metres>
    --behind 1.5      trail the graphics 1.5 m behind the swimmer (in the lane)
    --debug draws the tracked ropes, buoy lines, lane numbers, the swimmer
    positions (red crosses) and your marks (magenta circles): if the yellow
    rope lines stay on the real ropes, everything is placed right.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
from dataclasses import dataclass

# reduce CUDA memory fragmentation (must be set before torch is imported)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import cv2
import numpy as np
from tqdm import tqdm


# ===========================================================================
# SAM 3 image segmentation (frame by frame)
# ===========================================================================


@dataclass
class Detection:
    mask: np.ndarray  # bool HxW
    score: float


def load_sam3_image_weights(model, torch) -> None:
    """
    Load SAM 3's image-model weights with little RAM: the checkpoint is
    memory-mapped and only its 'detector.' entries (the image model) are
    copied into the model, one tensor at a time. Same key handling as
    sam3.model_builder._load_checkpoint.
    """
    import gc
    from sam3.model_builder import download_ckpt_from_hf

    path = download_ckpt_from_hf(version="sam3")      # already downloaded: just returns the path
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except (RuntimeError, TypeError):                 # very old checkpoint format: no mmap
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if "model" in ckpt and isinstance(ckpt["model"], dict):
        ckpt = ckpt["model"]
    state = {k.replace("detector.", "", 1): v for k, v in ckpt.items() if k.startswith("detector.")}
    if not state:                                     # unexpected layout: fall back to SAM 3's rule
        state = {k.replace("detector.", ""): v for k, v in ckpt.items() if "detector" in k}
    missing, _ = model.load_state_dict(state, strict=False)
    if missing:
        print(f"SAM 3: {len(missing)} weights not found in the checkpoint (e.g. {missing[0]})")
    del ckpt, state
    gc.collect()


class Sam3PersonSegmenter:
    """Thin wrapper around the official SAM 3 image API (facebookresearch/sam3)."""

    def __init__(self, prompt: str = "swimmer", device: str = "cuda", bf16_weights: bool = False):
        import torch
        from PIL import Image  # noqa: F401  (imported here so the module loads without SAM 3)
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        self.torch = torch
        self.prompt = prompt
        self.device = device
        # Low-RAM loading. SAM 3's own builder holds the full-precision model AND the
        # whole checkpoint file in RAM at once (~7 GB peak), which gets the process
        # killed on machines with little memory. Instead: build without weights,
        # halve the model first if asked, then read the checkpoint memory-mapped (only
        # the pages being copied are in RAM) and load just the image model's weights.
        model = build_sam3_image_model(device="cpu", load_from_HF=False, checkpoint_path=None)
        if bf16_weights:
            model.to(torch.bfloat16)          # halves the model in RAM and on the GPU
        load_sam3_image_weights(model, torch)
        if device.startswith("cuda") and torch.cuda.is_available():
            model = model.cuda()
        model.eval()
        if bf16_weights:
            model = cast_weights_bf16(model)  # dtype-matching hooks (see cast_weights_bf16)
        self.processor = Sam3Processor(model)
        self.use_amp = device.startswith("cuda") and torch.cuda.is_available()

    def __call__(self, frame_bgr: np.ndarray) -> list[Detection]:
        return self.segment(frame_bgr, [self.prompt])[self.prompt]

    def segment(self, frame_bgr: np.ndarray, prompts: list[str]) -> dict[str, list[Detection]]:
        """Run several text prompts on one frame; the image is encoded only once."""
        from PIL import Image

        torch = self.torch
        h, w = frame_bgr.shape[:2]
        image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

        ctx = (torch.autocast("cuda", dtype=torch.bfloat16) if self.use_amp
               else torch.autocast("cpu", enabled=False))
        results = {}
        with torch.inference_mode(), ctx:
            state = self.processor.set_image(image)
            for prompt in prompts:
                out = self.processor.set_text_prompt(state=state, prompt=prompt)
                results[prompt] = self._to_dets(out, h, w)
        return results

    @staticmethod
    def _to_dets(out, h: int, w: int) -> list[Detection]:
        masks = _to_numpy(out["masks"])
        scores = _to_numpy(out["scores"]).reshape(-1)
        if masks.size == 0:
            return []
        if masks.ndim == 4:          # (N, 1, H, W)
            masks = masks[:, 0]
        if masks.ndim == 2:          # single mask
            masks = masks[None]

        dets = []
        for m, s in zip(masks, scores):
            m = m.astype(np.float32)
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            dets.append(Detection(mask=m > 0.5, score=float(s)))
        return dets


def cast_weights_bf16(model):
    """
    Store a SAM 3 model's weights in bfloat16 (about half the GPU memory).

    SAM 3 turns automatic mixed precision off in a few places (e.g. its
    decoder's feed-forward layers), where a float32 input would then hit a
    bfloat16 weight and fail. A pre-hook on every layer that owns weights
    converts floating-point inputs to that layer's dtype, so the whole model
    runs consistently in bfloat16.
    """
    import torch

    model.to(torch.bfloat16)

    def match_dtype(module, args, kwargs):
        dt = module._weights_dtype

        def cast(x):
            if torch.is_tensor(x) and x.is_floating_point() and x.dtype != dt:
                return x.to(dt)
            return x

        return tuple(cast(a) for a in args), {k: cast(v) for k, v in kwargs.items()}

    for m in model.modules():
        p = next(m.parameters(recurse=False), None)
        if p is not None and p.is_floating_point():
            m._weights_dtype = p.dtype
            m.register_forward_pre_hook(match_dtype, with_kwargs=True)
    return model


def _to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().float().cpu().numpy()
    return np.asarray(x)


# ===========================================================================
# Per-frame SAM 3 cache
# ===========================================================================


def video_fingerprint(path: str, chunk: int = 4 << 20) -> str:
    """Fast identity check: file size + SHA-1 of the first and last 4 MB."""
    size = os.path.getsize(path)
    h = hashlib.sha1(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(chunk))
        if size > chunk:
            f.seek(max(chunk, size - chunk))
            h.update(f.read(chunk))
    return h.hexdigest()


class SegCache:
    """
    Stores raw SAM 3 detections (all masks + scores, before any player
    selection or thresholds) as one small compressed file per frame:

        <video name>.sam3cache/<prompt>/meta.json
        <video name>.sam3cache/<prompt>/frame_000123.npz

    Masks are cropped to their bounding box and bit-packed, so a frame with a
    few players takes only a few KB. Frames are keyed by absolute frame index,
    so --start/--max-frames runs and interrupted runs reuse whatever exists.
    If the video file changes, the cache for it is rebuilt automatically.
    """

    VERSION = 1

    def __init__(self, video_path: str, prompt: str, frame_shape, root: str | None = None,
                 refresh: bool = False):
        slug = re.sub(r"[^a-z0-9]+", "-", prompt.lower()).strip("-") or "prompt"
        root = root or os.path.splitext(video_path)[0] + ".sam3cache"
        self.dir = os.path.join(root, slug)
        self.shape = tuple(frame_shape[:2])
        meta = {"version": self.VERSION, "video": os.path.basename(video_path),
                "fingerprint": video_fingerprint(video_path), "prompt": prompt,
                "height": self.shape[0], "width": self.shape[1]}
        meta_path = os.path.join(self.dir, "meta.json")

        stale = False
        if os.path.exists(meta_path):
            try:
                with open(meta_path) as f:
                    old = json.load(f)
                stale = any(old.get(k) != meta[k] for k in ("version", "fingerprint", "height", "width"))
            except (OSError, ValueError):
                stale = True
        if (refresh or stale) and os.path.isdir(self.dir):
            shutil.rmtree(self.dir)
        os.makedirs(self.dir, exist_ok=True)
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

    def _path(self, idx: int) -> str:
        return os.path.join(self.dir, f"frame_{idx:06d}.npz")

    def count(self) -> int:
        return sum(1 for n in os.listdir(self.dir) if n.startswith("frame_") and n.endswith(".npz"))

    def load(self, idx: int) -> list[Detection] | None:
        p = self._path(idx)
        if not os.path.exists(p):
            return None
        try:
            z = np.load(p)
            scores, boxes, bits, offs = z["scores"], z["boxes"], z["bits"], z["offsets"]
        except Exception:
            return None                      # unreadable -> recompute this frame
        dets = []
        for i in range(len(scores)):
            y0, x0, y1, x1 = (int(v) for v in boxes[i])
            n = (y1 - y0) * (x1 - x0)
            crop = np.unpackbits(bits[offs[i]:offs[i + 1]], count=n).reshape(y1 - y0, x1 - x0)
            mask = np.zeros(self.shape, bool)
            mask[y0:y1, x0:x1] = crop.astype(bool)
            dets.append(Detection(mask=mask, score=float(scores[i])))
        return dets

    def save(self, idx: int, dets: list[Detection]) -> None:
        scores, boxes, chunks, offs = [], [], [], [0]
        for d in dets:
            ys, xs = np.nonzero(d.mask)
            if len(ys) == 0:
                continue
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            packed = np.packbits(d.mask[y0:y1, x0:x1].ravel())
            scores.append(d.score)
            boxes.append((y0, x0, y1, x1))
            chunks.append(packed)
            offs.append(offs[-1] + len(packed))
        tmp = self._path(idx) + ".tmp.npz"
        np.savez_compressed(
            tmp,
            scores=np.float32(scores),
            boxes=np.int32(boxes).reshape(-1, 4),
            bits=np.concatenate(chunks) if chunks else np.zeros(0, np.uint8),
            offsets=np.int64(offs),
        )
        os.replace(tmp, self._path(idx))    # atomic: an interrupted run never leaves a broken file


# ===========================================================================
# Progress display
# ===========================================================================


class FrameProgress:
    """
    tqdm bar over frames. A background thread refreshes it every 0.2 s, so the
    current stage ("SAM 3 ...") and its running time stay live even while the
    main thread is blocked inside a SAM 3 call.
    """

    def __init__(self, total: int | None):
        self.bar = tqdm(total=total, unit="frame", dynamic_ncols=True,
                        desc="Processing", smoothing=0.1)
        self.lock = threading.Lock()
        self.stage = "starting"
        self.stage_t0 = time.perf_counter()
        self.sam_avg = None        # EMA of SAM 3 seconds per frame
        self.players = "-"
        self.n_cached = 0          # frames read from the cache
        self.n_sam = 0             # frames run through SAM 3
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def set_stage(self, stage: str):
        with self.lock:
            self.stage = stage
            self.stage_t0 = time.perf_counter()

    def record_seg(self, n_players: int, sam_seconds: float | None):
        """sam_seconds=None means the detections came from the cache."""
        with self.lock:
            if sam_seconds is None:
                self.n_cached += 1
            else:
                self.n_sam += 1
                self.sam_avg = (sam_seconds if self.sam_avg is None
                                else 0.8 * self.sam_avg + 0.2 * sam_seconds)
            self.players = str(n_players)

    def step(self):
        with self.lock:
            self.bar.update(1)
            self._refresh_locked()

    def write(self, msg: str):
        with self.lock:
            self.bar.write(msg)

    def _refresh_locked(self):
        running = time.perf_counter() - self.stage_t0
        sam = "-" if self.sam_avg is None else f"{self.sam_avg:.2f}s/frame"
        self.bar.set_description(f"{self.stage} {running:4.1f}s", refresh=False)
        self.bar.set_postfix_str(f"cached {self.n_cached}, SAM 3 {self.n_sam} ({sam}), "
                                 f"players {self.players}", refresh=False)
        self.bar.refresh()

    def _run(self):
        while not self._stop.wait(0.2):
            with self.lock:
                self._refresh_locked()

    def close(self):
        self._stop.set()
        self._thread.join()
        with self.lock:
            self.stage = "done"
            self._refresh_locked()
            self.bar.close()


# ===========================================================================
# Values
# ===========================================================================


def load_values_csv(path):
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows[int(r["frame"])] = (float(r["p1"]), float(r["p2"]))
    return rows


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
# Colours
# ===========================================================================


WHITE = np.array([193, 193, 195], np.float32)  # #E6E6E6
RED = np.array([56, 7, 233], np.float32)       # #E90738 (OpenCV stores BGR)
BLACK = np.array([60, 60, 60], np.float32)        # #3C3C3C


# ===========================================================================
# Pool geometry & calibration
# ===========================================================================
def to_img(H: np.ndarray, pts) -> np.ndarray:
    """Pool metres -> image pixels."""
    return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), H).reshape(-1, 2)


def to_pool(H_inv: np.ndarray, pts) -> np.ndarray:
    """Image pixels -> pool metres (on the water surface)."""
    return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), H_inv).reshape(-1, 2)


def parse_calib(s: str) -> tuple[np.ndarray, np.ndarray]:
    img, pool = [], []
    for pair in s.split(";"):
        if not pair.strip():
            continue
        uv, xy = pair.split("=")
        img.append(tuple(map(float, uv.split(","))))
        pool.append(tuple(map(float, xy.split(","))))
    if len(img) < 4:
        sys.exit("--calib needs at least 4 'u,v=x,y' points")
    return np.float64(img), np.float64(pool)


def click_calibration(frame: np.ndarray) -> str:
    """Click points on the first frame and type their pool coordinates in the terminal."""
    print("\nCalibration: click a point on the first frame (a red buoy on a lane rope is ideal),\n"
          "then type its pool position 'x,y' in metres in this terminal:\n"
          "  x = distance along the pool from a red-buoy line you choose as 0 (e.g. 0, 10, 20)\n"
          "  y = rope number x lane width (rope 0 = far rope; rope 3 -> 7.5 with 2.5 m lanes)\n"
          "Click at least 4 points on at least 2 ropes and 2 buoy lines. Press Enter in the image window when done.")
    pts: list[str] = []
    clicked: list[tuple[int, int]] = []
    win = "Calibration: click a point, then type x,y in the terminal (Enter = done)"

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked.append((x, y))

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        vis = frame.copy()
        for p in pts:
            u, v = map(float, p.split("=")[0].split(","))
            cv2.circle(vis, (int(u), int(v)), 6, (0, 165, 255), 2, cv2.LINE_AA)
            cv2.putText(vis, p.split("=")[1], (int(u) + 8, int(v) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 165, 255), 2, cv2.LINE_AA)
        cv2.imshow(win, vis)
        k = cv2.waitKey(30) & 0xFF
        if clicked:
            u, v = clicked.pop(0)
            xy = input(f"pool position of ({u},{v}) as x,y in metres (empty = skip): ").strip()
            if xy:
                pts.append(f"{u},{v}={xy}")
        if k in (13, 10) and len(pts) >= 4:
            break
        if k == 27:
            sys.exit("Aborted.")
    cv2.destroyWindow(win)
    s = ";".join(pts)
    print(f'Calibration: --calib "{s}"  (pass this next time to skip clicking)')
    return s


def pixels_per_metre(H: np.ndarray, pos: np.ndarray) -> float:
    """
    Scale of an upright object at a pool position. The homography's local
    stretch is largest along the direction parallel to the image plane,
    which is not foreshortened, and that equals the camera's pixels per
    metre at that distance.
    """
    e = 0.05
    p = to_img(H, [pos, pos + [e, 0], pos + [0, e]])
    J = np.stack([(p[1] - p[0]) / e, (p[2] - p[0]) / e], 1)
    return float(np.linalg.svd(J, compute_uv=False)[0])


# ===========================================================================
# Lane ropes and red buoys (for keeping the camera tracking on the ropes)
# ===========================================================================
def res_scale(im_or_shape) -> float:
    """Pixel thresholds below are tuned for 720p; scale them with the video height."""
    h = im_or_shape.shape[0] if hasattr(im_or_shape, "shape") else im_or_shape[0]
    return max(h / 720.0, 0.5)


def colour_masks(im: np.ndarray):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    Hh, S, V = cv2.split(hsv)
    yellow = (Hh >= 15) & (Hh <= 35) & (S > 120) & (V > 150)
    blue = (Hh >= 105) & (Hh <= 130) & (S > 150) & (V > 60) & (V < 230)
    green = (Hh >= 40) & (Hh <= 90) & (S > 80) & (V > 60)
    red = ((Hh <= 8) | (Hh >= 168)) & (S > 110) & (V > 100)
    return yellow, blue, green, red


def detect_lines(im: np.ndarray, ignore: np.ndarray, min_len: int | None = None) -> list[np.ndarray]:
    """Long straight coloured lines: lane ropes (and pool-floor lines) as (vx, vy, x0, y0)."""
    sc = res_scale(im)
    min_len = int(200 * sc) if min_len is None else min_len
    y, b, g, _ = colour_masks(im)
    mask = (y | b | g).astype(np.uint8) * 255
    mask[ignore] = 0
    lines = cv2.HoughLinesP(mask, 1, np.pi / 720, threshold=int(110 * sc), minLineLength=min_len,
                            maxLineGap=int(40 * sc))
    if lines is None:
        return []
    segs = np.asarray(lines, float).reshape(-1, 4)
    ang = np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0])
    segs, ang = segs[np.abs(np.cos(ang)) > 0.3], ang[np.abs(np.cos(ang)) > 0.3]   # drop near-vertical
    if len(segs) == 0:
        return []
    yc = segs[:, 1] + (im.shape[1] / 2 - segs[:, 0]) * np.tan(ang)
    o = np.argsort(yc)
    clusters: list[dict] = []
    for s, v, a in zip(segs[o], yc[o], ang[o]):
        if clusters and abs(v - clusters[-1]["y"][-1]) < 10 * sc and abs(a - clusters[-1]["a"]) < 0.05:
            clusters[-1]["s"].append(s)
            clusters[-1]["y"].append(v)
        else:
            clusters.append({"s": [s], "y": [v], "a": a})
    out = []
    for c in clusters:
        a = np.array(c["s"])
        pts = np.concatenate([a[:, :2], a[:, 2:]]).astype(np.float32)
        out.append(cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel())
    return out


def red_buoys(im: np.ndarray, ignore: np.ndarray) -> np.ndarray:
    red = colour_masks(im)[3].astype(np.uint8)
    red[ignore] = 0
    n, _, st, cen = cv2.connectedComponentsWithStats(red, 8)
    min_area = 8 * res_scale(im) ** 2
    return np.array([cen[i] for i in range(1, n) if st[i][4] >= min_area]).reshape(-1, 2)


def weighted_homography(src: np.ndarray, dst: np.ndarray, wts: np.ndarray) -> np.ndarray:
    """Weighted DLT with Hartley normalisation (src: pool metres, dst: pixels)."""
    def norm(p):
        c = p.mean(0)
        s = np.sqrt(2) / max(np.mean(np.linalg.norm(p - c, axis=1)), 1e-9)
        return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    Ts, Td = norm(src), norm(dst)
    s = (Ts @ np.c_[src, np.ones(len(src))].T).T
    d = (Td @ np.c_[dst, np.ones(len(dst))].T).T
    A = []
    for (x, y, _), (u, v, _), wt in zip(s, d, np.sqrt(wts)):
        A.append(wt * np.array([-x, -y, -1, 0, 0, 0, u * x, u * y, u]))
        A.append(wt * np.array([0, 0, 0, -x, -y, -1, v * x, v * y, v]))
    Hn = np.linalg.svd(np.array(A))[2][-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


def refine_on_ropes(H: np.ndarray, frame: np.ndarray, ignore: np.ndarray, lane_w: float, n_ropes: int,
                    buoy_spacing: float, match_px: float | None = None, iters: int = 2) -> tuple[np.ndarray, int, int]:
    """
    Correct a tracked homography: snap every visible lane rope onto its
    detected line (fixes drift across the pool) and every visible red buoy
    onto its blob (fixes drift along the pool). A weak prior keeps the
    tracked prediction where nothing is detected.
    """
    h, w = frame.shape[:2]
    sc = res_scale(frame)
    match_px = 9.0 * sc if match_px is None else match_px
    buoy_px = 12.0 * sc
    margin = 15 * sc
    det = detect_lines(frame, ignore)
    blobs = red_buoys(frame, ignore) if buoy_spacing > 0 else np.zeros((0, 2))
    gx, gy = np.meshgrid(np.linspace(-30, 80, 14), np.linspace(0, n_ropes * lane_w, 6))
    prior = np.c_[gx.ravel(), gy.ravel()]
    n_rope = n_buoy = 0
    for _ in range(iters):
        src, dst, wts = [prior], [to_img(H, prior)], [np.full(len(prior), 0.05)]
        n_rope = n_buoy = 0
        for k in range(0, n_ropes + 1):
            xs = np.linspace(-60, 110, 1200)            # dense: near ropes show only a few metres
            W = np.stack([xs, np.full_like(xs, k * lane_w)], 1)
            P = to_img(H, W)
            inside = (P[:, 0] > margin) & (P[:, 0] < w - margin) & (P[:, 1] > margin) & (P[:, 1] < h - margin)
            W, P = W[inside], P[inside]
            if len(P) < 10 or np.linalg.norm(P[-1] - P[0]) < 100 * sc:
                continue
            keep = np.linspace(0, len(P) - 1, min(len(P), 80)).astype(int)   # same weight per rope
            W, P = W[keep], P[keep]
            d_pred = P[-1] - P[0]
            best, best_d = None, match_px
            for vx, vy, x0, y0 in det:
                cosang = abs(vx * d_pred[0] + vy * d_pred[1]) / (np.linalg.norm(d_pred) + 1e-9)
                if cosang < np.cos(np.radians(3)):
                    continue
                dist = np.median(np.abs((P[:, 0] - x0) * vy - (P[:, 1] - y0) * vx))
                if dist < best_d:
                    best, best_d = (vx, vy, x0, y0), dist
            if best is None:
                continue
            vx, vy, x0, y0 = best
            t = (P[:, 0] - x0) * vx + (P[:, 1] - y0) * vy
            src.append(W)
            dst.append(np.stack([x0 + t * vx, y0 + t * vy], 1))
            wts.append(np.full(len(W), 1.0))
            n_rope += 1
        if len(blobs):
            for j in range(-10, 11):
                xm = j * buoy_spacing
                for k in range(0, n_ropes + 1):
                    p = to_img(H, [[xm, k * lane_w]])[0]
                    if not (10 < p[0] < w - 10 and 10 < p[1] < h - 10):
                        continue
                    d = np.linalg.norm(blobs - p, axis=1)
                    if d.min() < buoy_px:
                        src.append(np.array([[xm, k * lane_w]]))
                        dst.append(blobs[d.argmin()][None])
                        wts.append(np.array([8.0]))
                        n_buoy += 1
        if n_rope >= 2:
            H = weighted_homography(np.vstack(src), np.vstack(dst), np.concatenate(wts))
    return H, n_rope, n_buoy


# ===========================================================================
# Camera tracking
# ===========================================================================
class CameraTracker:
    """
    Follows the water-plane homography from frame to frame. Corners are
    tracked with optical flow from a keyframe (swimmers, splash and static TV
    graphics masked out), the keyframe-to-frame homography is found with
    RANSAC and chained onto the keyframe's mapping. With a camera that turns
    and zooms from a fixed spot, the whole picture (stands included) moves
    by one homography, so all background points help.
    """

    def __init__(self, H0, gray0, exclude0, static_mask, min_inliers=40, refresh_below=250, max_corners=1500):
        self.static_mask = static_mask
        self.current = H0
        self.min_inliers, self.refresh_below, self.max_corners = min_inliers, refresh_below, max_corners
        self.lost = False
        self._new_keyframe(H0, gray0, exclude0)

    def _feat_mask(self, ex):
        return np.where(ex | self.static_mask, 0, 255).astype(np.uint8)

    def _new_keyframe(self, H, gray, ex):
        p = cv2.goodFeaturesToTrack(gray, self.max_corners, 0.005, 7 * res_scale(gray), mask=self._feat_mask(ex))
        p = np.zeros((0, 2), np.float32) if p is None else p.reshape(-1, 2)
        self.key_H, self.key_pts, self.cur_pts, self.prev = H, p, p.copy(), gray

    def update(self, gray, ex) -> np.ndarray | None:
        if len(self.cur_pts) < self.min_inliers:
            self._new_keyframe(self.key_H if self.lost else self.current, gray, ex)
            return None
        lk = dict(winSize=(21, 21), maxLevel=4,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        p1, s1, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, self.cur_pts.reshape(-1, 1, 2), None, **lk)
        p0b, s2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, p1, None, **lk)
        p1, p0b = p1.reshape(-1, 2), p0b.reshape(-1, 2)
        h, w = gray.shape
        sc = res_scale(gray)
        ok = (s1.ravel() == 1) & (s2.ravel() == 1) & (np.linalg.norm(p0b - self.cur_pts, axis=1) < 0.8 * sc)
        ok &= (p1[:, 0] >= 0) & (p1[:, 0] < w - 1) & (p1[:, 1] >= 0) & (p1[:, 1] < h - 1)
        xi, yi = p1[:, 0].astype(int).clip(0, w - 1), p1[:, 1].astype(int).clip(0, h - 1)
        ok &= ~(ex | self.static_mask)[yi, xi]
        key, cur = self.key_pts[ok], p1[ok]
        if len(key) < self.min_inliers:
            self.lost = True
            return None
        G, inl = cv2.findHomography(key, cur, cv2.RANSAC, 1.5 * sc)
        if G is None or inl.sum() < self.min_inliers:
            self.lost = True
            return None
        inl = inl.ravel().astype(bool)
        H = G @ self.key_H
        H /= H[2, 2]
        self.key_pts, self.cur_pts, self.prev = key[inl], cur[inl], gray
        self.current, self.lost = H, False
        if inl.sum() < self.refresh_below:
            self._new_keyframe(H, gray, ex)
        return H

    def correct(self, H_tracked: np.ndarray, H_corrected: np.ndarray) -> None:
        """Make the tracker continue from a corrected homography."""
        G = H_tracked @ np.linalg.inv(self.key_H)
        self.key_H = np.linalg.solve(G, H_corrected)
        self.current = H_corrected


# ===========================================================================
# Swimmers
# ===========================================================================
def water_like(frame: np.ndarray) -> np.ndarray:
    """Pixels that look like pool water (also the pool-floor lines seen through it)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    Hh, S, _ = cv2.split(hsv)
    return (Hh >= 85) & (Hh <= 125) & (S >= 95)


def splash_mask(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    _, S, V = cv2.split(hsv)
    return (S < 95) & (V > 170)


@dataclass
class SwimmerObs:
    lane: int
    x: float          # metres along the pool
    area: int
    det: Detection


def swimmer_observations(dets: list[Detection], H_inv: np.ndarray, lane_w: float, n_lanes: int,
                         thresh: float) -> dict[int, list[SwimmerObs]]:
    """
    Pool position of each SAM 3 swimmer: the median of its mask pixels
    projected onto the water. The median ignores a raised arm, which would
    otherwise project too far away. Returns every candidate per lane,
    largest first.
    """
    cands: dict[int, list[SwimmerObs]] = {}
    for d in dets:
        if d.score < thresh:
            continue
        ys, xs = np.nonzero(d.mask)
        if len(ys) < 20:
            continue
        step = max(1, len(ys) // 400)
        P = to_pool(H_inv, np.stack([xs[::step], ys[::step]], 1).astype(np.float32))
        x, y = float(np.median(P[:, 0])), float(np.median(P[:, 1]))
        lane = int(np.floor(y / lane_w)) + 1
        if not (1 <= lane <= n_lanes):
            continue
        cands.setdefault(lane, []).append(SwimmerObs(lane, x, len(ys), d))
    for lst in cands.values():
        lst.sort(key=lambda o: (-o.det.score, -o.area))       # most confident, then largest
    return cands


class AlongTrack:
    """
    Alpha-beta filter on a swimmer's position along the pool (steady
    swimming speed). Each frame it takes the candidate in its lane closest to
    where the swimmer is expected; candidates further than `gate` metres
    (splash from elsewhere, a wrong mask) are ignored. Only when nothing
    plausible has been seen for `restart_after` frames does it jump to the
    largest candidate.
    """

    def __init__(self, alpha=0.35, beta=0.05, hold=12, gate=1.5, restart_after=8):
        self.alpha, self.beta, self.hold, self.gate, self.restart_after = alpha, beta, hold, gate, restart_after
        self.x = None
        self.v = 0.0
        self.missing = 0
        self.used: SwimmerObs | None = None

    def update(self, cands: list[SwimmerObs]):
        self.used = None
        if self.x is None:
            if cands:
                self.used = cands[0]
                self.x, self.v, self.missing = cands[0].x, 0.0, 0
            return
        pred = self.x + self.v
        near = [c for c in cands if abs(c.x - pred) <= self.gate]
        if not near:
            self.missing += 1
            if cands and self.missing >= self.restart_after:     # lost it: start again
                self.used = cands[0]
                self.x, self.v, self.missing = cands[0].x, 0.0, 0
                return
            self.x = pred
            if self.missing > self.hold:
                self.x = None
            return
        best = min(near, key=lambda c: abs(c.x - pred))
        self.used = best
        r = best.x - pred
        self.x = pred + self.alpha * r
        self.v = self.v + self.beta * r
        self.missing = 0


def build_occluder(frame: np.ndarray, dets: list[Detection], static_mask: np.ndarray, thresh: float,
                   reach_px: int = 12) -> np.ndarray:
    """
    What is drawn OVER the rings and bars: inside (and just around) every
    swimmer's SAM 3 mask, only pixels that do not look like water: splash,
    skin, caps, raised arms. Underwater body parts and pool-floor lines look
    like water, so the ring is drawn over them. Static TV graphics are always
    on top.
    """
    near = np.zeros(frame.shape[:2], np.uint8)
    for d in dets:
        if d.score >= thresh:
            near |= d.mask.astype(np.uint8)
    if reach_px > 0:
        near = cv2.dilate(near, np.ones((2 * reach_px + 1, 2 * reach_px + 1), np.uint8))
    occ = (near.astype(bool) & ~water_like(frame)).astype(np.uint8)
    occ = cv2.morphologyEx(occ, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    occ = cv2.GaussianBlur(occ.astype(np.float32), (0, 0), 0.8)
    occ[static_mask] = 1.0
    return np.clip(occ, 0, 1)


def tracking_exclusion(frame: np.ndarray, dets: list[Detection], static_mask: np.ndarray) -> np.ndarray:
    """Areas the camera tracker must not use: swimmers, splash (moving) and TV graphics."""
    m = splash_mask(frame).astype(np.uint8)
    for d in dets:
        m |= d.mask.astype(np.uint8)
    k = int(21 * res_scale(frame)) | 1
    m = cv2.dilate(m, np.ones((k, k), np.uint8)).astype(bool)
    return m | static_mask


# ===========================================================================
# Ring and bar renderers
# ===========================================================================
@dataclass
class RingStyle:
    r: float = 1.0           # m, outer radius of the white/red band
    band: float = 0.28       # m
    outline: float = 0.045   # m
    start_deg: float = 90.0  # red arc start, clockwise from 12 o'clock (90 = 3 o'clock)
    soften: float = 0.6
    ss: int = 4


def render_ring(frame: np.ndarray, occ: np.ndarray, H: np.ndarray, c: np.ndarray, value: float,
                st: RingStyle) -> None:
    """Ring lying flat on the water around pool point c, covered by `occ`."""
    h, w = frame.shape[:2]
    value = float(np.clip(value, 0, 1))
    R_out, r_in = st.r + st.outline, st.r - st.band

    def circle(rr, a0=0.0, a1=2 * np.pi, n=256, wedge=False):
        t = np.linspace(a0, a1, n)
        pts = np.stack([c[0] + rr * np.sin(t), c[1] - rr * np.cos(t)], 1)
        return np.vstack([[c], pts]) if wedge else pts

    box = to_img(H, circle(R_out, n=64))
    x0, y0 = np.floor(box.min(0)).astype(int) - 3
    x1, y1 = np.ceil(box.max(0)).astype(int) + 3
    x0c, y0c, x1c, y1c = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1c <= x0c or y1c <= y0c:
        return
    rw, rh, ss = x1 - x0, y1 - y0, st.ss

    def fill(pts):
        m = np.zeros((rh * ss, rw * ss), np.uint8)
        p = (to_img(H, pts) - [x0, y0]) * ss
        cv2.fillPoly(m, [np.round(p * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)
        return m.astype(np.float32) / 255

    a_all = np.clip(fill(circle(R_out)) - fill(circle(r_in - st.outline)), 0, 1)
    a_band = np.clip(fill(circle(st.r)) - fill(circle(r_in)), 0, 1)
    if value >= 0.999:
        a_red = a_band
    elif value <= 0.001:
        a_red = np.zeros_like(a_band)
    else:
        a0 = np.radians(st.start_deg)
        a_red = a_band * fill(circle(R_out * 1.5, a0, a0 + 2 * np.pi * value, wedge=True))
    down = lambda a: cv2.resize(a, (rw, rh), interpolation=cv2.INTER_AREA)
    a_all, a_band, a_red = down(a_all), down(a_band), down(a_red)
    if st.soften > 0:
        a_all = cv2.GaussianBlur(a_all, (0, 0), st.soften)
    _composite(frame, occ, a_all, a_band, a_red, x0, y0, x0c, y0c, x1c, y1c)


@dataclass
class BarStyle:
    length: float = 2.0      # m (default = ring diameter)
    band: float = 0.28       # m
    outline: float = 0.045   # m
    height: float = 0.6      # m above the water
    soften: float = 0.6
    ss: int = 4


def render_bar(frame: np.ndarray, occ: np.ndarray, H: np.ndarray, c: np.ndarray, value: float,
               st: BarStyle) -> None:
    """Bar facing the camera, `height` m above pool point c, sized for its distance."""
    h, w = frame.shape[:2]
    value = float(np.clip(value, 0, 1))
    ppm = pixels_per_metre(H, c)
    u, v = to_img(H, [c])[0]
    L, T, o = st.length * ppm, st.band * ppm, st.outline * ppm
    left, bottom = u - L / 2 - o, v - st.height * ppm
    top = bottom - (T + 2 * o)
    x0, y0 = int(np.floor(left)) - 3, int(np.floor(top)) - 3
    x1, y1 = int(np.ceil(left + L + 2 * o)) + 3, int(np.ceil(bottom)) + 3
    x0c, y0c, x1c, y1c = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1c <= x0c or y1c <= y0c:
        return
    rw, rh, ss = x1 - x0, y1 - y0, st.ss

    def rect(a, b, c2, d):
        m = np.zeros((rh * ss, rw * ss), np.uint8)
        if c2 - a <= 0 or d - b <= 0:
            return np.zeros((rh, rw), np.float32)
        pts = (np.float32([[a, b], [c2, b], [c2, d], [a, d]]) - [x0, y0]) * ss
        cv2.fillPoly(m, [np.round(pts * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)
        return cv2.resize(m.astype(np.float32) / 255, (rw, rh), interpolation=cv2.INTER_AREA)

    a_all = rect(left, top, left + L + 2 * o, bottom)
    a_band = rect(left + o, top + o, left + o + L, bottom - o)
    a_red = rect(left + o, top + o, left + o + L * value, bottom - o)
    if st.soften > 0:
        a_all = cv2.GaussianBlur(a_all, (0, 0), st.soften)
    _composite(frame, occ, a_all, a_band, a_red, x0, y0, x0c, y0c, x1c, y1c)


def _composite(frame, occ, a_all, a_band, a_red, x0, y0, x0c, y0c, x1c, y1c):
    rh, rw = a_all.shape
    col = np.empty((rh, rw, 3), np.float32)
    col[:] = BLACK
    col = col * (1 - a_band[..., None]) + WHITE * a_band[..., None]
    col = col * (1 - a_red[..., None]) + RED * a_red[..., None]
    sx, sy = x0c - x0, y0c - y0
    ex, ey = sx + (x1c - x0c), sy + (y1c - y0c)
    alpha = a_all[sy:ey, sx:ex] * (1 - occ[y0c:y1c, x0c:x1c])
    bg = frame[y0c:y1c, x0c:x1c].astype(np.float32)
    out = bg * (1 - alpha[..., None]) + col[sy:ey, sx:ex] * alpha[..., None]
    frame[y0c:y1c, x0c:x1c] = np.clip(out, 0, 255).astype(np.uint8)


def draw_debug(vis, H, lane_w, n_ropes, buoy_spacing, obs, tracks, lanes):
    h, w = vis.shape[:2]
    for k in range(0, n_ropes + 1):
        P = to_img(H, np.stack([np.linspace(-60, 110, 120), np.full(120, k * lane_w)], 1))
        cv2.polylines(vis, [np.int32(P)], False, (0, 255, 255), 1, cv2.LINE_AA)
    if buoy_spacing > 0:
        for j in range(-10, 11):
            P = to_img(H, [[j * buoy_spacing, 0], [j * buoy_spacing, n_ropes * lane_w]])
            cv2.line(vis, tuple(np.int32(P[0])), tuple(np.int32(P[1])), (0, 165, 255), 1, cv2.LINE_AA)
    for lane in range(1, n_ropes + 1):
        for xm in np.arange(-20, 80, 15):
            p = to_img(H, [[xm, (lane - 0.5) * lane_w]])[0]
            if 0 < p[0] < w and 0 < p[1] < h:
                cv2.putText(vis, str(lane), (int(p[0]), int(p[1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (255, 255, 255), 1, cv2.LINE_AA)
    for lane, o in obs.items():
        cnts, _ = cv2.findContours(o.det.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        col = (0, 0, 255) if lane in lanes else (0, 255, 0)
        cv2.drawContours(vis, cnts, -1, col, 1, cv2.LINE_AA)
        p = to_img(H, [[o.x, (lane - 0.5) * lane_w]])[0]
        cv2.drawMarker(vis, (int(p[0]), int(p[1])), col, cv2.MARKER_CROSS, 10, 2)


# ===========================================================================
# Manual swimmer positions (keyframes + constant speed)
# ===========================================================================
def parse_keyframes(s: str) -> list[tuple[int, int, float, float]]:
    """'LANE@FRAME=u,v;...' -> [(lane, frame, u, v)]; FRAME is the video frame number."""
    out = []
    for item in s.split(";"):
        item = item.strip()
        if not item:
            continue
        try:
            left, uv = item.split("=")
            lane, frame = left.split("@")
            u, v = uv.split(",")
            out.append((int(lane), int(frame), float(u), float(v)))
        except ValueError:
            sys.exit(f"Bad keyframe '{item}': expected LANE@FRAME=u,v, e.g. 4@0=480,320")
    return out


def click_keyframes(frames: dict[int, np.ndarray], Hs: dict[int, np.ndarray], lanes: list[int],
                    lane_w: float, n_ropes: int) -> str:
    """Show each keyframe with the lanes drawn; click the swimmer in each target lane."""
    items: list[str] = []
    win = "Click the swimmer (S = skip this lane, Esc = quit)"
    clicked: list[tuple[int, int]] = []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked.append((x, y))

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    for idx in sorted(frames):
        for lane in lanes:
            clicked.clear()
            while True:
                vis = frames[idx].copy()
                for k in range(0, n_ropes + 1):
                    P = to_img(Hs[idx], np.stack([np.linspace(-60, 110, 120), np.full(120, k * lane_w)], 1))
                    cv2.polylines(vis, [np.int32(P)], False, (0, 255, 255), 1, cv2.LINE_AA)
                band = to_img(Hs[idx], np.stack([np.linspace(-60, 110, 120), np.full(120, (lane - 0.5) * lane_w)], 1))
                cv2.polylines(vis, [np.int32(band)], False, (0, 0, 255), 2, cv2.LINE_AA)
                msg = f"frame {idx}: click the centre of the swimmer in lane {lane} (red line)"
                cv2.putText(vis, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(vis, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow(win, vis)
                k = cv2.waitKey(30) & 0xFF
                if clicked:                                   # one click per lane, then the next
                    u, v = clicked[-1]
                    items.append(f"{lane}@{idx}={u},{v}")
                    break
                if k in (ord("s"), ord("S")):
                    break
                if k == 27:
                    sys.exit("Aborted.")
    cv2.destroyWindow(win)
    s = ";".join(items)
    print(f'Keyframes: --keyframes "{s}"  (pass this next time to skip clicking)')
    return s


class LanePath:
    """
    A swimmer's position along the pool over time, from keyframes: straight
    lines between keyframes (constant speed), extended at the ends with the
    nearest segment's speed. One keyframe plus --speed also works.
    """

    def __init__(self, keys: list[tuple[int, float]], fps: float, speed: float | None = None):
        self.keys = sorted(keys)
        self.fps = fps
        self.speed = speed

    def x_at(self, frame: int) -> float | None:
        k = self.keys
        if not k:
            return None
        if len(k) == 1:
            v = (self.speed or 0.0) / self.fps
            return k[0][1] + v * (frame - k[0][0])
        if frame <= k[0][0]:
            (f0, x0), (f1, x1) = k[0], k[1]
        elif frame >= k[-1][0]:
            (f0, x0), (f1, x1) = k[-2], k[-1]
        else:
            j = next(i for i in range(1, len(k)) if frame <= k[i][0])
            (f0, x0), (f1, x1) = k[j - 1], k[j]
        return x0 + (x1 - x0) * (frame - f0) / (f1 - f0)

    def speeds(self) -> list[float]:
        return [(x1 - x0) / ((f1 - f0) / self.fps) for (f0, x0), (f1, x1) in zip(self.keys, self.keys[1:])]


def ring_area_occluder(frame: np.ndarray, H: np.ndarray, centres: list[np.ndarray], r_out: float,
                       static_mask: np.ndarray, min_blob: int = 12) -> np.ndarray:
    """
    Without segmentation: inside each ring's footprint on the water, every
    pixel that does not look like water (splash, arms, head, cap) is drawn
    over the ring. Small isolated specks (sun glints) are ignored. Pool-floor
    lines look like water, so they stay under the ring.
    """
    h, w = frame.shape[:2]
    area = np.zeros((h, w), np.uint8)
    t = np.linspace(0, 2 * np.pi, 96)
    for c in centres:
        poly = to_img(H, np.stack([c[0] + (r_out + 0.1) * np.sin(t), c[1] - (r_out + 0.1) * np.cos(t)], 1))
        cv2.fillPoly(area, [np.int32(np.round(poly))], 1)
    occ = (area.astype(bool) & ~water_like(frame)).astype(np.uint8)
    occ = cv2.morphologyEx(occ, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(occ, 8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_blob
    occ = keep[lab].astype(np.float32)
    occ = cv2.GaussianBlur(occ, (0, 0), 0.8)
    occ[static_mask] = 1.0
    return np.clip(occ, 0, 1)


def track_camera(cap, start: int, n: int, H0: np.ndarray, static: np.ndarray, lane_w: float, n_ropes: int,
                 buoy_spacing: float, correct: bool, seg_cache=None, frames_wanted=()) -> tuple[list, dict]:
    """Camera pass over the clip: water-plane homography per frame (None if lost)."""
    Hs, kept = [], {}
    tracker = None
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for i in tqdm(range(n), desc="Following the camera", unit="frame", dynamic_ncols=True):
        ok, frame = cap.read()
        if not ok:
            break
        dets = (seg_cache.load(start + i) or []) if seg_cache else []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        excl = tracking_exclusion(frame, dets, static)
        if tracker is None:
            tracker, H = CameraTracker(H0, gray, excl, static), H0
        else:
            H = tracker.update(gray, excl)
        if H is not None and correct:
            Hc, n_rope, _ = refine_on_ropes(H, frame, static.copy(), lane_w, n_ropes, buoy_spacing)
            if n_rope >= 2:
                if i > 0:
                    tracker.correct(H, Hc)
                H = Hc
        Hs.append(H)
        if start + i in frames_wanted:
            kept[start + i] = frame.copy()
    return Hs, kept


# ===========================================================================
# Placing the graphics behind the swimmer
# ===========================================================================
class TrailingPlacer:
    """
    Shifts a swimmer's on-water centre BEHIND them (opposite to their
    direction of travel) along the lane, so the ring/bar trails the feet.

    The direction is smoothed per lane so it does not flip abruptly at a
    turn: `smooth` in [0, 1] is how much of the previous direction is kept
    each frame (0 = instant flip, 0.9 = very slow). If the direction is
    unknown (single keyframe without --speed), it falls back to `default_dir`
    so the user still gets a consistent placement.
    """

    def __init__(self, behind: float, smooth: float = 0.8, default_dir: float = 1.0):
        self.behind = max(0.0, behind)
        self.smooth = float(np.clip(smooth, 0.0, 0.99))
        self.default_dir = 0.0 if default_dir == 0 else np.sign(default_dir)
        self.dir: dict[int, float] = {}

    def offset(self, lane: int, raw_dir: float) -> float:
        """Return the signed metres to add to the swimmer's x (negative = behind +x)."""
        if self.behind == 0.0:
            return 0.0
        d = raw_dir if raw_dir != 0.0 else self.default_dir
        prev = self.dir.get(lane, d)
        d = self.smooth * prev + (1.0 - self.smooth) * d
        # dead-band: if the smoothed direction is near zero, keep the previous sign
        if abs(d) < 0.15:
            d = prev if prev != 0.0 else self.default_dir
        self.dir[lane] = d
        return -self.behind * np.sign(d)


def raw_direction(lane: int, idx: int, args, paths: dict[int, "LanePath"],
                  tracks: dict[int, "AlongTrack"]) -> float:
    """Signed direction of travel along +x for a lane: +1, -1, or 0 if unknown."""
    if args.sam3:
        t = tracks.get(lane)
        if t is None or t.x is None or abs(t.v) < 1e-6:
            return 0.0
        return float(np.sign(t.v))
    p = paths.get(lane)
    if p is None:
        return 0.0
    if len(p.keys) >= 2:
        a, b = p.x_at(idx - 1), p.x_at(idx)
        if a is None or b is None:
            return 0.0
        return float(np.sign(b - a))
    if args.speed:
        return float(np.sign(args.speed))
    return 0.0


# ===========================================================================
# Main
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--lanes", type=int, nargs=2, required=True, metavar=("LANE1", "LANE2"),
                    help="lanes of the two target swimmers, counted from the far side (lane 1 = between ropes 0 and 1)")
    ap.add_argument("--values", type=float, nargs=2, default=[0.25, 0.25], metavar=("V1", "V2"),
                    help="red fraction (0..1) for LANE1 and LANE2")
    ap.add_argument("--values-csv", help="CSV with columns frame,p1,p2 (interpolated)")
    ap.add_argument("--style", choices=["both", "donuts", "bars"], default="both")
    # swimmer positions
    ap.add_argument("--keyframes", help="swimmer positions you marked: 'LANE@FRAME=u,v;...' (FRAME = video "
                                        "frame number, u,v = pixel of the swimmer's centre in that frame). "
                                        "Two or more per lane give its speed; positions in between are "
                                        "interpolated at constant speed")
    ap.add_argument("--click-frames", type=int, nargs="+", metavar="FRAME",
                    help="frames on which to click the swimmers (default: first and last frame of the clip)")
    ap.add_argument("--speed", type=float, help="m/s along the pool (+x) for lanes with a single keyframe")
    ap.add_argument("--sam3", action="store_true",
                    help="find the swimmers with SAM 3 segmentation instead of keyframes "
                         "(weak when swimmers are mostly underwater)")
    # calibration & camera
    ap.add_argument("--calib", help="pool points on the first clip frame: 'u,v=x,y;...' (pixels = metres); "
                                    "x along the pool from a red-buoy line, y = rope number x lane width")
    ap.add_argument("--lane-width", type=float, default=2.5)
    ap.add_argument("--lanes-total", type=int, default=10, help="lanes in the pool (ropes 0..lanes-2 between them)")
    ap.add_argument("--buoy-spacing", type=float, default=10.0,
                    help="metres between the red-buoy lines on the ropes, used to keep tracking "
                         "on course along the pool (0 = don't use buoys)")
    ap.add_argument("--ignore-box", action="append", default=[], metavar="x,y,w,h",
                    help="static TV graphics (clock, score bug): ignored for tracking and kept on top "
                         "of rings and bars; repeatable")
    ap.add_argument("--no-rope-correction", action="store_true", help="track the camera without snapping to ropes")
    # placement of the graphics
    ap.add_argument("--behind", type=float, default=0.0, metavar="METRES",
                    help="shift the rings/bars this many metres BEHIND the swimmer (opposite to "
                         "their direction of travel, still in the same lane) so they trail the "
                         "feet instead of sitting on top of the body. Default 0 = on the swimmer")
    ap.add_argument("--behind-smooth", type=float, default=0.8, metavar="0..1",
                    help="smooth the travel direction used for --behind so it does not flip "
                         "abruptly at a turn (0 = instant flip, 0.8 = default)")
    ap.add_argument("--behind-default-dir", choices=["+x", "-x"], default="+x",
                    help="travel direction to assume behind the feet when it is unknown "
                         "(single keyframe and no --speed); default +x")
    # SAM 3 (only with --sam3)
    ap.add_argument("--prompt", default="swimmer")
    ap.add_argument("--det-thresh", type=float, default=0.3, help="min SAM 3 score for a swimmer")
    ap.add_argument("--bf16-weights", action="store_true", help="half-precision SAM 3 weights (~1.7 GB)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cache-dir")
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--hold", type=int, default=12, help="(--sam3) frames to keep drawing when a swimmer is missed")
    # clip
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=0)
    # look
    ap.add_argument("--radius", type=float, default=1.0, help="ring radius (m); keep <= 1.15 m in 2.5 m lanes")
    ap.add_argument("--ring-width", type=float, default=0.28)
    ap.add_argument("--outline", type=float, default=0.045)
    ap.add_argument("--start-deg", type=float, default=90.0,
                    help="red arc start, clockwise from 12 o'clock (12 = far side, 3 = along the pool)")
    ap.add_argument("--bar-length", default="diameter",
                    help="bar length: 'diameter' (2 x radius), 'perimeter' (2 pi x radius), 'lane' "
                         "(lane width) or a number in metres")
    ap.add_argument("--bar-height", type=float, default=0.6, help="bar height above the water (m)")
    ap.add_argument("--no-occlusion", action="store_true",
                    help="draw the rings on top of swimmers and splash (only TV graphics stay on top)")
    ap.add_argument("--debug", action="store_true", help="draw ropes, buoy lines, lane numbers and swimmer positions")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        sys.exit(f"Cannot open {args.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start = args.start
    n = total - start if total > 0 else 0
    if args.max_frames:
        n = min(n, args.max_frames) if n > 0 else args.max_frames
    if n <= 0:
        sys.exit("Empty clip: check --start / --max-frames.")
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    ok, first = cap.read()
    if not ok:
        sys.exit("Cannot read the first frame of the clip.")
    h, w = first.shape[:2]
    lane_w, n_ropes = args.lane_width, args.lanes_total - 2

    static = np.zeros((h, w), bool)
    for b in args.ignore_box:
        x, y, bw, bh = (int(v) for v in b.split(","))
        static[max(0, y):y + bh, max(0, x):x + bw] = True

    # ---- 1. calibration on the first clip frame ------------------------------
    calib = args.calib or click_calibration(first)
    img_pts, pool_pts = parse_calib(calib)
    H0, _ = cv2.findHomography(pool_pts, img_pts, 0)
    err = np.linalg.norm(to_img(H0, pool_pts) - img_pts, axis=1)
    print(f"Calibration: {len(img_pts)} points, fit error mean {err.mean():.1f} px, max {err.max():.1f} px")
    if err.max() > 15:
        print("Warning: a calibration point is more than 15 px off; check its pool coordinates.")

    # ---- 2. (optional) SAM 3, frame by frame (cached) --------------------------
    cache = None
    if args.sam3:
        cache = SegCache(args.input, args.prompt, first.shape, root=args.cache_dir, refresh=args.refresh_cache)
        todo = [start + i for i in range(n) if not os.path.exists(cache._path(start + i))]
        print(f"SAM 3 cache: {cache.dir} ({n - len(todo)}/{n} clip frames already done)")
        if todo:
            segmenter = None
            progress = FrameProgress(len(todo))
            todo_set = set(todo)
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            for i in range(n):
                ok, frame = cap.read()
                if not ok:
                    break
                if start + i not in todo_set:
                    continue
                if segmenter is None:
                    progress.set_stage("Loading SAM 3")
                    segmenter = Sam3PersonSegmenter(prompt=args.prompt, device=args.device,
                                                    bf16_weights=args.bf16_weights)
                progress.set_stage("SAM 3 warm-up" if progress.n_sam == 0 else "SAM 3")
                t0 = time.perf_counter()
                dets = segmenter(frame)
                cache.save(start + i, dets)
                progress.record_seg(sum(d.score >= args.det_thresh for d in dets), time.perf_counter() - t0)
                progress.step()
            progress.close()
            del segmenter

    # ---- 3. follow the camera ----------------------------------------------------
    keyframes = parse_keyframes(args.keyframes) if args.keyframes else None
    click_frames = []
    if not args.sam3 and keyframes is None:
        click_frames = args.click_frames or [start, start + n - 1]
        bad = [f for f in click_frames if not start <= f < start + n]
        if bad:
            sys.exit(f"--click-frames {bad} are outside the clip (frames {start}..{start + n - 1}).")
    Hs, kept = track_camera(cap, start, n, H0, static, lane_w, n_ropes, args.buoy_spacing,
                            not args.no_rope_correction, cache, set(click_frames))
    n = len(Hs)
    lost = sum(H is None for H in Hs)
    if lost:
        print(f"Camera tracking was lost on {lost} frames; nothing is drawn there.")

    # ---- 4. swimmer positions ----------------------------------------------------
    paths: dict[int, LanePath] = {}
    if not args.sam3:
        if keyframes is None:
            keyframes = parse_keyframes(click_keyframes(kept, {f: Hs[f - start] for f in kept},
                                                        list(args.lanes), lane_w, n_ropes))
        per_lane: dict[int, list[tuple[int, float]]] = {lane: [] for lane in args.lanes}
        for lane, f, u, v in keyframes:
            if lane not in per_lane:
                continue
            if not start <= f < start + n or Hs[f - start] is None:
                print(f"Warning: keyframe {lane}@{f} is outside the clip or on a lost frame; ignored.")
                continue
            x, y = to_pool(np.linalg.inv(Hs[f - start]), [(u, v)])[0]
            lane_of_click = int(np.floor(y / lane_w)) + 1
            if lane_of_click != lane:
                print(f"Warning: keyframe {lane}@{f} at ({u:.0f},{v:.0f}) is in lane {lane_of_click}, "
                      f"not lane {lane}; using only its position along the pool.")
            per_lane[lane].append((f, float(x)))
        for lane, keys in per_lane.items():
            if not keys:
                sys.exit(f"No keyframe for lane {lane}: mark that swimmer on at least one frame.")
            if len(keys) == 1 and args.speed is None:
                print(f"Warning: lane {lane} has one keyframe and no --speed: its ring will not move.")
            paths[lane] = LanePath(keys, fps, args.speed)
            sp = paths[lane].speeds()
            print(f"Lane {lane}: {len(keys)} keyframe(s)"
                  + (f", speed {', '.join(f'{s:+.2f}' for s in sp)} m/s along the pool" if sp else ""))

    # ---- 5. render -----------------------------------------------------------------
    ring_st = RingStyle(r=args.radius, band=args.ring_width, outline=args.outline, start_deg=args.start_deg)
    bl = {"diameter": 2 * args.radius, "perimeter": 2 * np.pi * args.radius, "lane": lane_w}
    bar_len = bl[args.bar_length] if args.bar_length in bl else float(args.bar_length)
    bar_st = BarStyle(length=bar_len, band=args.ring_width, outline=args.outline, height=args.bar_height)
    table = load_values_csv(args.values_csv) if args.values_csv else None
    tracks = {lane: AlongTrack(hold=args.hold) for lane in args.lanes} if args.sam3 else {}

    # trailing placement: shift the rings/bars behind the swimmer (behind the feet)
    placer = TrailingPlacer(behind=args.behind, smooth=args.behind_smooth,
                            default_dir=1.0 if args.behind_default_dir == "+x" else -1.0)
    if args.behind > 0:
        print(f"Graphics trailing the swimmers by {args.behind:.2f} m "
              f"(smooth={args.behind_smooth:.2f}, default dir {args.behind_default_dir})")

    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for i in tqdm(range(n), desc="Rendering", unit="frame", dynamic_ncols=True):
        ok, frame = cap.read()
        if not ok:
            break
        idx = start + i
        H = Hs[i]
        out = frame.copy()
        if H is None:
            for t in tracks.values():
                t.update([])
            writer.write(out)
            continue
        H_inv = np.linalg.inv(H)
        obs = {}
        if args.sam3:
            dets = cache.load(idx) or []
            cands = swimmer_observations(dets, H_inv, lane_w, n_ropes + 1, args.det_thresh)
            for lane, t in tracks.items():
                t.update(cands.get(lane, []))
            obs = {lane: tracks[lane].used for lane in tracks if tracks[lane].used is not None}
            xs = {lane: tracks[lane].x for lane in args.lanes}
        else:
            xs = {lane: paths[lane].x_at(idx) for lane in args.lanes}

        # shift the on-water centre behind the swimmer (opposite to travel), still in the lane
        centres = {}
        for lane, x in xs.items():
            if x is None:
                continue
            x_draw = x + placer.offset(lane, raw_direction(lane, idx, args, paths, tracks))
            centres[lane] = np.array([x_draw, (lane - 0.5) * lane_w])

        if args.no_occlusion:
            occ = static.astype(np.float32)                       # rings on top of everything but TV graphics
        elif args.sam3:
            # widen the occluder so splash trailing behind the swimmer can still cover a shifted ring
            reach = int(12 + (args.behind + 0.2) * 30)
            occ = build_occluder(frame, dets, static, args.det_thresh, reach_px=reach)
        else:
            occ = ring_area_occluder(frame, H, list(centres.values()), args.radius + args.outline, static)
        vals = values_at(idx, table, tuple(args.values))
        order = sorted(range(2), key=lambda k: args.lanes[k])      # far lane first
        if args.style in ("both", "donuts"):
            for k in order:
                if args.lanes[k] in centres:
                    render_ring(out, occ, H, centres[args.lanes[k]], vals[k], ring_st)
        if args.style in ("both", "bars"):
            bar_occ = static.astype(np.float32)                   # bars float above all but TV graphics
            for k in order:
                if args.lanes[k] in centres:
                    render_bar(out, bar_occ, H, centres[args.lanes[k]], vals[k], bar_st)
        if args.debug:
            draw_debug(out, H, lane_w, n_ropes, args.buoy_spacing, obs, tracks, args.lanes)
            for lane, c in centres.items():
                p = to_img(H, [c])[0]
                cv2.drawMarker(out, (int(p[0]), int(p[1])), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
            if keyframes:
                for lane, f, u, v in keyframes:
                    if f == idx:
                        cv2.circle(out, (int(u), int(v)), 9, (255, 0, 255), 2, cv2.LINE_AA)
        writer.write(out)
    cap.release()
    writer.release()
    print(f"Done -> {args.output}")


if __name__ == "__main__":
    main()