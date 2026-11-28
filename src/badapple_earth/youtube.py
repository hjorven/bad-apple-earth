"""Upload master + thumbnail for YouTube: ``bae youtube <viewer video>``.

Re-encodes a rendered viewer video into an upload-ready master:

* H.264 High profile, yuv420p, CRF 14 (``--crf``), preset slow, 30 fps,
  a keyframe every 2 s (``-g 60``), 2 B-frames, ``+faststart``
* BT.709 colour: the input is converted with its own matrix (untagged input is
  assumed BT.601, which is what ffmpeg uses for an untagged RGB pipe) and the
  output is tagged ``bt709 / tv range``
* AAC-LC 48 kHz 320 kbit/s stereo (from the input, or from ``$BAE_VIDEO`` if
  the input has no audio)
* ``--upscale``: 1080p input is scaled to 2560x1440 with lanczos. YouTube
  gives 1440p uploads the much better VP9/AV1 encodes even on 1080p screens,
  but rendering the viewer natively with ``bae viewer --scale 1.3333`` is
  sharper than upscaling.

It also writes a 1280x720 JPEG thumbnail (< 2 MB) from ``--thumb-frame`` with
a large "BAD APPLE!!" title, and with ``--preview`` low-bitrate 480p/360p
simulations of what viewers on small connections will see. Finally the
ffprobe summary of the master is printed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from badapple_earth import paths

FPS = 30
THUMB_W, THUMB_H = 1280, 720
THUMB_MAX_BYTES = 2_000_000
TITLE = "BAD APPLE!!"
SUBTITLE = "drawn with real satellite images"
# mosaic area of the viewer layout, as fractions of the frame (see viewer.BASE)
MOSAIC_FRAC = (20 / 1920, 64 / 1080, 1280 / 1920, 960 / 1080)
PREVIEWS = ((480, 854, "900k"), (360, 640, "500k"))   # (height, width, video bitrate)
# tag the frames too: recent ffmpeg takes colour tags from the frames, not only the options
SETPARAMS = "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
BT709 = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
         "-color_range", "tv"]


def ffprobe(path: Path) -> dict[str, Any]:
    r = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format",
                        "-show_streams", str(path)], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def video_stream(info: dict[str, Any]) -> dict[str, Any]:
    for s in info["streams"]:
        if s["codec_type"] == "video":
            return s
    raise SystemExit("input has no video stream")


def has_audio(info: dict[str, Any]) -> bool:
    return any(s["codec_type"] == "audio" for s in info["streams"])


def input_matrix(vs: dict[str, Any]) -> str:
    """swscale matrix name of the input; untagged input is ffmpeg's default RGB->YUV (BT.601)."""
    return "bt709" if vs.get("color_space") == "bt709" else "bt601"


def summary(path: Path) -> str:
    info = ffprobe(path)
    lines = [f"{path}  ({int(info['format']['size']) / 1e6:.1f} MB, "
             f"{float(info['format']['duration']):.2f} s, "
             f"{int(info['format'].get('bit_rate', 0)) / 1e6:.2f} Mbit/s)"]
    for s in info["streams"]:
        if s["codec_type"] == "video":
            lines.append(f"  video: {s['codec_name']} {s.get('profile', '')}  "
                         f"{s['width']}x{s['height']}  {s.get('pix_fmt')}  "
                         f"{s.get('r_frame_rate')} fps  "
                         f"color {s.get('color_space', '?')}/{s.get('color_primaries', '?')}/"
                         f"{s.get('color_transfer', '?')} range {s.get('color_range', '?')}  "
                         f"B-frames {s.get('has_b_frames', '?')}")
        elif s["codec_type"] == "audio":
            lines.append(f"  audio: {s['codec_name']} {s.get('profile', '')}  "
                         f"{s.get('sample_rate')} Hz  {s.get('channels')} ch  "
                         f"{int(s.get('bit_rate', 0)) / 1000:.0f} kbit/s")
    with open(path, "rb") as f:
        head = f.read(1 << 16)
    moov, mdat = head.find(b"moov"), head.find(b"mdat")
    lines.append(f"  faststart: {'yes' if 0 <= moov and (mdat < 0 or moov < mdat) else 'no'}")
    return "\n".join(lines)


def encode_master(a: argparse.Namespace, src: Path, out: Path, info: dict[str, Any]) -> None:
    vs = video_stream(info)
    w, h = int(vs["width"]), int(vs["height"])
    scale = ""
    if a.upscale:
        if h == 1080:
            scale = "scale=2560:1440:flags=lanczos:"
            print("upscaling 1080p -> 1440p (lanczos); rendering natively with "
                  "`bae viewer --scale 1.3333` gives a sharper result", flush=True)
        else:
            print(f"--upscale ignored: input is {w}x{h}, not 1080p", flush=True)
    vf = (f"{scale or 'scale='}in_color_matrix={input_matrix(vs)}:"
          f"out_color_matrix=bt709:out_range=tv,format=yuv420p,{SETPARAMS}")
    if has_audio(info):
        audio_in: list[str] = []
        amap = ["-map", "0:a:0"]
    elif paths.VIDEO.exists():
        print(f"input has no audio, taking it from {paths.VIDEO}", flush=True)
        audio_in = ["-i", str(paths.VIDEO)]
        amap = ["-map", "1:a:0", "-shortest"]
    else:
        print("warning: no audio available", flush=True)
        audio_in, amap = [], []
    cmd = (["ffmpeg", "-y", "-v", "error", "-stats", "-i", str(src)] + audio_in +
           ["-map", "0:v:0"] + amap +
           ["-vf", vf, "-r", str(FPS),
            "-c:v", "libx264", "-profile:v", "high", "-preset", a.preset, "-crf", str(a.crf),
            "-pix_fmt", "yuv420p", "-g", str(2 * FPS), "-keyint_min", str(2 * FPS),
            "-sc_threshold", "0", "-bf", "2", "-x264-params", "open-gop=0"] + BT709 +
           (["-c:a", "aac", "-profile:a", "aac_low", "-ar", "48000", "-ac", "2", "-b:a", "320k"]
            if amap else []) +
           ["-movflags", "+faststart", str(out)])
    subprocess.run(cmd, check=True)


# ---------------------------------------------------------------- thumbnail --
def grab_frame(src: Path, frame: int) -> np.ndarray:
    """Frame ``frame`` of ``src`` as BGR (seeks by time)."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{frame / FPS:.3f}", "-i", str(src),
                        "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                       capture_output=True, check=True)
    img = cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"could not read frame {frame} from {src}")
    return img


def thumb_crop(img: np.ndarray, source: str) -> np.ndarray:
    """16:9 crop: the whole frame, or the centre of the mosaic area of the viewer."""
    h, w = img.shape[:2]
    if source == "mosaic":
        x0, y0 = int(MOSAIC_FRAC[0] * w), int(MOSAIC_FRAC[1] * h)
        mw, mh = int(MOSAIC_FRAC[2] * w), int(MOSAIC_FRAC[3] * h)
        ch = int(round(mw * 9 / 16))
        y0 += (mh - ch) // 2
        img = img[y0:y0 + ch, x0:x0 + mw]
    return cv2.resize(img, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)


def make_thumbnail(src: Path, frame: int, source: str, out: Path) -> None:
    from badapple_earth.viewer import font

    img = thumb_crop(grab_frame(src, frame), source).astype(np.float32)
    # darken the lower part smoothly so the title stays legible on any imagery
    ramp = np.clip((np.arange(THUMB_H) - THUMB_H * 0.42) / (THUMB_H * 0.4), 0, 1) ** 1.3
    img *= (1 - 0.78 * ramp)[:, None, None]
    pim = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)[..., ::-1])
    d = ImageDraw.Draw(pim)
    x = 56
    f_title = font("sans-black", 150)
    f_sub = font("sans-bold", 50)
    y_sub = THUMB_H - 64
    d.text((x, y_sub), SUBTITLE, font=f_sub, fill=(255, 190, 64), anchor="ls",
           stroke_width=2, stroke_fill=(10, 10, 10))
    d.text((x - 6, y_sub - 72), TITLE, font=f_title, fill=(255, 255, 255), anchor="ls",
           stroke_width=4, stroke_fill=(10, 10, 10))
    for q in (92, 88, 84, 80, 75, 70):
        pim.save(out, "JPEG", quality=q, optimize=True, progressive=True)
        if out.stat().st_size < THUMB_MAX_BYTES:
            break
    print(f"thumbnail: {out}  ({out.stat().st_size / 1e3:.0f} kB, frame {frame})", flush=True)


def make_previews(master: Path, stem: Path) -> list[Path]:
    """Low-bitrate 480p/360p encodes that approximate YouTube's small renditions."""
    outs = []
    for h, w, rate in PREVIEWS:
        out = stem.with_name(f"{stem.name}_preview{h}p.mp4")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(master),
                        "-vf", f"scale={w}:{h}:flags=bicubic", "-c:v", "libx264",
                        "-preset", "medium", "-b:v", rate, "-maxrate", rate,
                        "-bufsize", rate, "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
                        str(out)], check=True)
        print(f"preview {h}p @ {rate}bit/s: {out}", flush=True)
        outs.append(out)
    return outs


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="bae youtube", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="rendered viewer video (e.g. from `bae viewer --video`)")
    p.add_argument("--out", default="", help="master file (default: $BAE_DATA/out/<input>_youtube.mp4)")
    p.add_argument("--crf", type=int, default=14, help="x264 CRF of the master")
    p.add_argument("--preset", default="slow", help="x264 preset")
    p.add_argument("--upscale", action="store_true", help="scale 1080p input to 1440p (lanczos)")
    p.add_argument("--thumb-frame", type=int, default=1500, help="frame index for the thumbnail")
    p.add_argument("--thumb-source", choices=["mosaic", "full"], default="mosaic",
                   help="crop the mosaic area of the viewer, or use the whole frame")
    p.add_argument("--no-thumb", action="store_true")
    p.add_argument("--preview", action="store_true",
                   help="also write low-bitrate 480p/360p previews for quality checks")
    p.add_argument("--skip-master", action="store_true",
                   help="reuse an existing master (thumbnail / previews only)")
    a = p.parse_args(argv)
    paths.ensure_dirs()

    src = Path(a.input).expanduser().resolve()
    if not src.exists():
        raise SystemExit(f"input not found: {src}")
    info = ffprobe(src)
    out = Path(a.out).expanduser() if a.out else paths.OUT / f"{src.stem}_youtube.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not a.skip_master:
        encode_master(a, src, out, info)
    if not a.no_thumb:
        n = int(video_stream(info).get("nb_frames") or
                float(info["format"]["duration"]) * FPS)
        frame = min(max(0, a.thumb_frame), max(0, n - 1))
        make_thumbnail(src, frame, a.thumb_source, out.with_name(out.stem + "_thumb.jpg"))
    if a.preview:
        make_previews(out, out.with_suffix(""))
    print(summary(out))


if __name__ == "__main__":
    main()
