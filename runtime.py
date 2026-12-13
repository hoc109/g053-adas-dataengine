"""Memory-bounded CPU runtime for the G053 Streamlit dashboard."""
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
import json

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageOps

from engine import ROOT, infer_pair, session

DATA = ROOT / "data"
EXAMPLES = ROOT / "examples"
_compute = Lock()
_video = Lock()
_sessions = OrderedDict()


def predict(rgb, a, b):
    """Share only the two most recently used networks. Never cache uploads globally."""
    with _compute:
        for key in (a, b):
            if key not in _sessions:
                if len(_sessions) >= 2:
                    _sessions.popitem(last=False)
                _sessions[key] = session(key)
            _sessions.move_to_end(key)
        result = infer_pair(rgb, [_sessions[k] for k in dict.fromkeys((a, b))], side=960)
        return result[0], result[-1]


def image_rgb(source):
    with Image.open(source, formats=("JPEG", "PNG", "WEBP")) as img:
        w, h = img.size
        if w*h > 16_000_000 or min(w, h) < 8 or max(w,h) > 30*min(w,h):
            raise ValueError("Ảnh vượt giới hạn 16 megapixel hoặc có tỉ lệ không phù hợp.")
        return np.array(ImageOps.exif_transpose(img).convert("RGB"))


def filtered(boxes, threshold):
    return boxes[boxes[:, 4] > threshold]


@contextmanager
def video_job():
    if not _video.acquire(blocking=False):
        raise ValueError("Máy chủ đang xử lý một video khác. Vui lòng thử lại sau ít phút.")
    try:
        yield
    finally:
        _video.release()


def _open(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    if not cap.isOpened():
        cap.release()
        raise ValueError("Không đọc được video. Hãy thử tệp MP4 mã hóa H.264.")
    return cap


def _frames(cap, count):
    for _ in range(count):
        ok, bgr = cap.read()
        if not ok:
            return
        yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), None


def _examples(names):
    for name in names:
        yield image_rgb(EXAMPLES / name), name


@contextmanager
def read_video(folder, upload, count):
    if upload is None:
        import csv
        with (DATA / "rescued.csv").open(encoding="utf-8") as f:
            names = [row["name"] for row in csv.DictReader(f)][:min(count, 30)]
        yield _examples(names), 2.0, len(names)
        return
    if upload.size > 20 * 1024**2:
        raise ValueError("Vui lòng chọn video dung lượng tối đa 20 MB.")
    head = bytes(upload.getbuffer()[:16])
    avi = head[:4] == b"RIFF" and head[8:12] == b"AVI "
    if not avi and head[4:8] not in (b"ftyp", b"moov", b"mdat", b"wide", b"free"):
        raise ValueError("Hãy chọn video MP4, MOV hoặc AVI hợp lệ.")
    src = folder / ("input.avi" if avi else "input.mp4")
    src.write_bytes(upload.getbuffer())
    cap = _open(src)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not (min(w,h) >= 8 and w*h <= 4096*2160 and max(w,h) <= 30*min(w,h)):
            raise ValueError("Hãy dùng video có kích thước tối đa 4K và tỉ lệ khung hình thông thường.")
        yield _frames(cap, count), (fps if 0.5 <= fps <= 240 else 20.0), min(count, total) if total > 0 else count
    finally:
        cap.release()


def panel(rgb, boxes, key, color, draw):
    h, w = rgb.shape[:2]
    factor = min(640/w, 360/h)
    sw, sh = max(1, round(w*factor)), max(1, round(h*factor))
    x, y = (640-sw)//2, (360-sh)//2
    canvas = np.full((360, 640, 3), (11,18,32), dtype=np.uint8)
    canvas[y:y+sh, x:x+sw] = cv2.resize(draw(rgb, boxes), (sw, sh))
    caption = f"{key.replace('·', '-')} ({len(boxes)} obj)"
    cv2.rectangle(canvas, (0, 0), (640, 35), (11,18,32), -1)
    cv2.putText(canvas, caption, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .63, color, 2, cv2.LINE_AA)
    return canvas


def render_video(upload, count, left, right, models, confidence, draw, progress, use_sample):
    """Stream through a single frame pair, returning only compressed H.264 and counts."""
    a, b = models[left], models[right]
    stats = []
    with video_job(), TemporaryDirectory(prefix="g053-") as tmp:
        folder = Path(tmp)
        target = folder / "comparison.mp4"
        stored = None
        if upload is None and use_sample:
            stored = json.loads((DATA / "sample_video.json").read_text(encoding="utf-8"))
        with read_video(folder, upload, count) as (frames, fps, total):
            encoder = imageio_ffmpeg.write_frames(
                str(target), (1280, 360), fps=fps, codec="libx264", macro_block_size=1,
                pix_fmt_out="yuv420p", quality=None, ffmpeg_log_level="error",
                output_params=["-threads", "1", "-preset", "veryfast", "-crf", "19",
                               "-movflags", "+faststart", "-g", "15"],
            )
            encoder.send(None)
            try:
                for i, (rgb, name) in enumerate(frames, 1):
                    if stored is not None:
                        ra, rb = [np.asarray(stored[k][name], dtype=np.float32).reshape(-1,6) for k in (a,b)]
                    else:
                        (ra,_), (rb,_) = predict(rgb, a, b)
                    ra, rb = filtered(ra,confidence), filtered(rb,confidence)
                    pa = panel(rgb,ra,left,(255,255,255),draw)
                    pb = panel(rgb,rb,right,(52,211,153),draw)
                    encoder.send(np.hstack([pa,pb]))
                    stats.append({"frame":i, left:len(ra), right:len(rb)})
                    progress.progress(min(i/total,1.), text=f"Frame {i}/{total}")
            finally:
                encoder.close()
        if not stats or not target.exists() or not target.stat().st_size:
            raise ValueError("Không tạo được video. Vui lòng thử clip MP4 khác.")
        return target.read_bytes(), stats


def preview_frame(blob, idx):
    with TemporaryDirectory(prefix="g053-preview-") as tmp:
        path = Path(tmp) / "preview.mp4"
        path.write_bytes(blob)
        cap = _open(path)
        try:
            if idx:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok:
                return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()
    raise ValueError("Không xem được khung hình này.")
