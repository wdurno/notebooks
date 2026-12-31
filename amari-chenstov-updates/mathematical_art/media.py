"""Post-export media checks and thumbnails; no access to model state."""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import struct
import subprocess

import numpy as np
from PIL import Image, ImageOps


def inspect(video, seconds, width, height, fps, *, quiet_hold=None, write_images=True):
    metadata = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(video)]
    ))
    streams = metadata["streams"]
    if len(streams) != 1:
        raise ValueError("expected a silent video with exactly one stream")
    track = streams[0]
    if (track["codec_name"] != "h264" or "Baseline" not in track.get("profile", "")
            or track["pix_fmt"] != "yuv420p"
            or (track["width"], track["height"]) != (width, height)
            or Fraction(track["avg_frame_rate"]) != fps
            or int(track["nb_frames"]) != round(seconds*fps)):
        raise ValueError(f"unexpected encoded format: {track}")
    with Path(video).open("rb") as stream:
        while header := stream.read(8):
            size, box = struct.unpack(">I4s", header)
            if box in {b"moov", b"mdat"}:
                break
            if size < 8:
                raise ValueError("Invalid MP4 box while checking fast start")
            stream.seek(size-8, 1)
        else:
            raise ValueError("MP4 has no movie metadata")
        if box != b"moov":
            raise ValueError("MP4 movie metadata must precede media data for fast start")
    # Sample the final hold after the last caption has faded, including in
    # the two-second smoke clips where one frame is a material time offset.
    points = np.asarray([0.05, .24, .44, .64, .83, .96, .995]) * (seconds - 1/fps)
    def frame_at(t):
        raw = subprocess.check_output([
            "ffmpeg", "-v", "error", "-ss", str(t), "-i", str(video), "-frames:v", "1",
            "-vf", "scale=180:-1", "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"
        ])
        return np.frombuffer(raw, dtype=np.uint8).reshape(-1, 180, 3)

    thumbnails = [frame_at(t) for t in points]
    stack = np.asarray(thumbnails, dtype=np.float32)
    change = float(np.mean(np.abs(np.diff(stack[:5], axis=0))))
    tail = stack[-2:]
    if quiet_hold is not None:
        if not 4/fps <= quiet_hold < seconds:
            raise ValueError("Quiet hold must contain four frames and be shorter than the clip")
        # A separately authored trail fade can start after the general-purpose
        # contact sheet's penultimate frame, so measure inside that hold.
        samples = (seconds-quiet_hold+1.5/fps, seconds-1.5/fps)
        tail = np.asarray([frame_at(t) for t in samples], dtype=np.float32)
    hold = float(np.mean(np.abs(tail[-1]-tail[-2])))
    if stack.std() < 2 or change < 0.25 or hold >= change:
        raise ValueError(f"decoded frames lack expected motion/hold: {change:.3g}/{hold:.3g}")
    if write_images:
        sheet = Image.fromarray(np.concatenate(thumbnails, axis=1))
        sheet.save(Path(video).with_name("contact.png"))
        poster = Path(video).with_name("poster.png")
        if not poster.exists():
            subprocess.run(["ffmpeg", "-v", "error", "-ss", str(points[-1]), "-i", str(video),
                            "-frames:v", "1", "-threads", "1", str(poster)], check=True)
        with Image.open(poster) as image:
            ImageOps.contain(image, (170, 310)).save(poster.with_name("thumbnail.png"))
    return {"frames": int(track["nb_frames"]), "mean_rgb_change": change,
            "final_rgb_change": hold, "codec_profile": track.get("profile"),
            "dimensions": [width, height], "fps": fps, "duration": seconds,
            "audio": False, "bytes": Path(video).stat().st_size}
