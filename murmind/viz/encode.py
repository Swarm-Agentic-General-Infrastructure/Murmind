"""Frame sinks: MP4 (libx264) and GIF through ffmpeg, or PNG frames.

Frames are piped to ffmpeg as raw RGB, so nothing is written to disk on the way. The GIF uses one
palette for the whole clip (palettegen max_colors=96, stats_mode=full, no dithering), which keeps
flat dark backgrounds clean and the file small. Without ffmpeg the frames are saved as PNGs in
`<out>_frames/` and a warning says so.
"""

from __future__ import annotations

import shutil
import subprocess
import warnings
from pathlib import Path

from PIL import Image


def ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


class FrameWriter:
    """write(img) for each frame, then close(). The kind follows the suffix of `out`: .mp4, .gif,
    or anything else for a directory of PNG frames. frames_dir: also keep the PNG frames there."""

    def __init__(self, out: str | Path, fps: float = 10.0, gif_width: int | None = None, crf: int = 18,
                 frames_dir: str | Path | None = None):
        self.out, self.fps, self.gif_width, self.crf = Path(out), fps, gif_width, crf
        self.kind = self.out.suffix.lower().lstrip(".") if self.out.suffix.lower() in (".mp4", ".gif") else "png"
        self.frames_dir = Path(frames_dir) if frames_dir else None
        self.proc = None
        self.n = 0
        self.size = None
        if self.kind != "png" and ffmpeg() is None:
            warnings.warn(f"ffmpeg not found: writing PNG frames to {self.out.with_suffix('')}_frames/ instead of {self.out}")
            self.frames_dir = Path(f"{self.out.with_suffix('')}_frames")
            self.kind = "none"
        if self.kind == "png":
            self.frames_dir = self.out
        if self.frames_dir:
            self.frames_dir.mkdir(parents=True, exist_ok=True)

    def _open(self, w: int, h: int) -> None:
        self.out.parent.mkdir(parents=True, exist_ok=True)
        src = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-framerate", f"{self.fps:g}", "-i", "-"]
        if self.kind == "mp4":
            args = [*src, "-c:v", "libx264", "-crf", str(self.crf), "-preset", "medium", "-pix_fmt", "yuv420p",
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart"]
        else:
            scale = f"scale={self.gif_width}:-1:flags=lanczos," if self.gif_width and self.gif_width != w else ""
            args = [*src, "-vf", f"{scale}split[a][b];[a]palettegen=max_colors=96:stats_mode=full:reserve_transparent=0[p];"
                    "[b][p]paletteuse=dither=none", "-gifflags", "-offsetting-transdiff", "-loop", "0"]
        self.proc = subprocess.Popen([ffmpeg(), "-loglevel", "error", "-y", *args, str(self.out)], stdin=subprocess.PIPE)

    def write(self, img: Image.Image) -> None:
        img = img.convert("RGB")
        if self.size is None:
            self.size = img.size
            if self.kind in ("mp4", "gif"):
                self._open(*img.size)
        if self.frames_dir:
            img.save(self.frames_dir / f"{self.n:05d}.png")
        if self.proc is not None:
            self.proc.stdin.write(img.tobytes())
        self.n += 1

    def close(self) -> Path:
        if self.proc is not None:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise RuntimeError(f"ffmpeg failed writing {self.out}")
            self.proc = None
        return self.out if self.kind in ("mp4", "gif") else self.frames_dir

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
