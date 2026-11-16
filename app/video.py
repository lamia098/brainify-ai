"""Media side of the video review: probe, frames, image/audio metrics and TikTok technical checks.

Everything here is deterministic (ffmpeg + Pillow), so the technical score never depends on the LLM.
"""
import base64
import io
import json
import re
import subprocess
from dataclasses import dataclass, field

from PIL import Image, ImageChops, ImageFilter, ImageStat

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"

FORMATS = ("mp4", "mov", "webm", "matroska", "quicktime")

# Hard limits (fail) and best-practice ranges (warn) per platform.
# TikTok: Content Posting API media transfer guide. X: docs.x.com media best practices.
# Snapchat Spotlight: vertical 9:16 (min 3:4), MP4/MOV H.264, min 540x960, max 1 GB, up to 60 s.
PLATFORMS = {
    "tiktok": {"name": "تيك توك", "min_s": 3, "max_s": 600, "ideal_s": (7, 60), "min_side": 360,
               "fps": (23, 60), "max_mb": 4096, "formats": ("mp4", "mov", "webm", "quicktime"),
               "min_aspect": None, "aspect_range": None},
    "snapchat": {"name": "سناب شات", "min_s": 5, "max_s": 60, "ideal_s": (10, 30), "min_side": 540,
                 "fps": (24, 60), "max_mb": 1024, "formats": ("mp4", "mov", "quicktime"),
                 "min_aspect": 4 / 3, "aspect_range": None},
    "x": {"name": "إكس", "min_s": 0.5, "max_s": 140, "ideal_s": (6, 45), "min_side": 32,
          "fps": (1, 60), "max_mb": 512, "formats": ("mp4", "mov", "quicktime"),
          "min_aspect": None, "aspect_range": (1 / 3, 3)},
}


class MediaError(Exception):
    """The file can't be read as a video."""


def _run(args: list[str], timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, timeout=timeout, check=False)


@dataclass
class Media:
    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool
    video_codec: str
    format_name: str
    size_bytes: int

    @property
    def vertical(self) -> bool:
        return self.height > self.width

    @property
    def aspect(self) -> float:
        return round(self.height / self.width, 3) if self.width else 0


def probe(path: str) -> Media:
    out = _run([FFPROBE, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path])
    if out.returncode != 0:
        raise MediaError("تعذّر قراءة الملف كمقطع فيديو.")
    data = json.loads(out.stdout or b"{}")
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if not video:
        raise MediaError("الملف لا يحتوي على مسار فيديو.")

    width, height = int(video.get("width", 0)), int(video.get("height", 0))
    rotation = 0
    for side in video.get("side_data_list", []) or []:
        rotation = int(side.get("rotation", 0) or 0)
    rotation = int((video.get("tags") or {}).get("rotate", rotation) or 0)
    if abs(rotation) in (90, 270):
        width, height = height, width

    num, _, den = (video.get("avg_frame_rate") or video.get("r_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    fmt = data.get("format", {})
    return Media(
        duration=float(fmt.get("duration") or video.get("duration") or 0),
        width=width, height=height, fps=round(fps, 2),
        has_audio=any(s.get("codec_type") == "audio" for s in data.get("streams", [])),
        video_codec=video.get("codec_name", ""),
        format_name=fmt.get("format_name", ""),
        size_bytes=int(fmt.get("size") or 0),
    )


def frame_times(duration: float, count: int = 8) -> list[float]:
    """3 frames inside the hook (first ~3 s), the rest spread across the video."""
    if duration <= 0:
        return [0.0]
    hook = [t for t in (0.2, 1.2, 2.4) if t < duration]
    rest = max(0, count - len(hook))
    start, end = min(3.0, duration * 0.4), max(duration - 0.3, 0.3)
    spread = [round(start + (end - start) * (i + 1) / (rest + 1), 2) for i in range(rest)] if end > start else []
    return hook + spread


def grab_frame(path: str, t: float, height: int = 512) -> Image.Image | None:
    out = _run([FFMPEG, "-v", "error", "-ss", f"{t:.2f}", "-i", path, "-frames:v", "1",
                "-vf", f"scale=-2:{height}", "-f", "image2pipe", "-vcodec", "mjpeg", "-"], timeout=60)
    if out.returncode != 0 or not out.stdout:
        return None
    return Image.open(io.BytesIO(out.stdout)).convert("RGB")


@dataclass
class FrameStats:
    t: float
    brightness: float
    contrast: float
    sharpness: float


def frame_stats(t: float, img: Image.Image) -> FrameStats:
    gray = img.convert("L")
    stat = ImageStat.Stat(gray)
    edges = ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES))
    return FrameStats(t=t, brightness=round(stat.mean[0], 1), contrast=round(stat.stddev[0], 1),
                      sharpness=round(edges.var[0], 1))


def motion(a: Image.Image, b: Image.Image) -> float:
    """0–100: how different two frames are (cheap scene-change signal)."""
    small = (64, 64)
    diff = ImageChops.difference(a.convert("L").resize(small), b.convert("L").resize(small))
    return round(ImageStat.Stat(diff).mean[0] * 100 / 255, 1)


def audio_levels(path: str) -> dict:
    out = _run([FFMPEG, "-v", "info", "-i", path, "-vn", "-af", "volumedetect", "-f", "null", "-"], timeout=180)
    text = out.stderr.decode("utf-8", "ignore")
    mean = re.search(r"mean_volume:\s*(-?[\d.]+) dB", text)
    peak = re.search(r"max_volume:\s*(-?[\d.]+) dB", text)
    return {"mean_db": float(mean.group(1)) if mean else None, "max_db": float(peak.group(1)) if peak else None}


def extract_audio(path: str, out_path: str, seconds: int = 600) -> bool:
    out = _run([FFMPEG, "-v", "error", "-y", "-i", path, "-t", str(seconds), "-vn", "-ac", "1", "-ar", "16000",
                "-b:a", "48k", out_path], timeout=300)
    return out.returncode == 0


def to_data_url(img: Image.Image, quality: int = 80) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@dataclass
class Check:
    key: str
    label: str
    status: str  # pass | warn | fail
    detail: str


@dataclass
class Technical:
    media: Media
    frames: list[FrameStats]
    hook_motion: float
    audio: dict
    checks: list[Check] = field(default_factory=list)
    score: int = 0


def _fmt_s(x: float) -> str:
    return f"{x:g}"


def technical_review(media: Media, frames: list[FrameStats], hook_motion: float, audio: dict,
                     platform: str = "tiktok") -> Technical:
    """Hard platform limits (fail) + marketing best practice (warn)."""
    spec = PLATFORMS.get(platform, PLATFORMS["tiktok"])
    name = spec["name"]
    checks: list[Check] = []

    def add(key, label, status, detail):
        checks.append(Check(key, label, status, detail))

    fmt_ok = any(f in media.format_name for f in spec["formats"])
    container = "MP4" if "mp4" in media.format_name else "WebM" if "webm" in media.format_name else media.format_name.split(",")[0].upper()
    add("format", "الصيغة", "pass" if fmt_ok else "fail",
        f"{container} بترميز {media.video_codec.upper()}" if fmt_ok else "الصيغة غير مدعومة. استخدم MP4 بترميز H.264.")

    d = media.duration
    lo_s, hi_s = spec["min_s"], spec["max_s"]
    ideal_lo, ideal_hi = spec["ideal_s"]
    if d < lo_s or d > hi_s:
        add("duration", "المدة", "fail", f"{d:.0f} ثانية. {name} يقبل من {_fmt_s(lo_s)} إلى {_fmt_s(hi_s)} ثانية.")
    elif ideal_lo <= d <= ideal_hi:
        add("duration", "المدة", "pass", f"{d:.0f} ثانية، ضمن المدة المناسبة على {name}.")
    else:
        add("duration", "المدة", "warn", f"{d:.0f} ثانية. الأنسب على {name} من {ideal_lo} إلى {ideal_hi} ثانية.")

    size_mb = media.size_bytes / 1048576
    if size_mb > spec["max_mb"]:
        add("size", "الحجم", "fail", f"{size_mb:.0f} ميجابايت. الحد الأقصى على {name} {spec['max_mb']} ميجابايت.")

    short = min(media.width, media.height)
    if short < spec["min_side"]:
        add("resolution", "الدقة", "fail", f"{media.width}×{media.height}. الحد الأدنى على {name} {spec['min_side']} بكسل.")
    elif short < 720:
        add("resolution", "الدقة", "warn", f"{media.width}×{media.height}. يُفضّل 1080×1920 لجودة أوضح.")
    else:
        add("resolution", "الدقة", "pass", f"{media.width}×{media.height}")

    ratio = media.height / media.width if media.width else 0
    if spec["min_aspect"] and ratio < spec["min_aspect"]:
        add("aspect", "الاتجاه", "fail", f"{name} يقبل المقاطع العمودية فقط (9:16، وأقل نسبة 3:4).")
    elif spec["aspect_range"] and not (spec["aspect_range"][0] <= ratio <= spec["aspect_range"][1]):
        add("aspect", "الاتجاه", "fail", f"نسبة الأبعاد خارج المسموح على {name} (من 1:3 إلى 3:1).")
    elif media.vertical and media.aspect >= 1.6:
        add("aspect", "الاتجاه", "pass", "عمودي 9:16، يملأ شاشة الجوال.")
    elif media.vertical:
        add("aspect", "الاتجاه", "warn", "عمودي لكن ليس 9:16، ستظهر أشرطة حول المقطع.")
    elif platform == "x":
        add("aspect", "الاتجاه", "pass", "أفقي، مناسب للعرض في خط زمني إكس.")
    else:
        add("aspect", "الاتجاه", "warn", f"أفقي. المقاطع العمودية تحقق مشاهدة أعلى على {name}.")

    lo, hi = spec["fps"]
    fps_ok = lo <= media.fps <= hi + 0.5
    add("fps", "معدل الإطارات", "pass" if fps_ok else "fail",
        f"{media.fps:g} إطار/ثانية" + ("" if fps_ok else f". المطلوب على {name} حتى {hi}."))

    if frames:
        bright = sum(f.brightness for f in frames) / len(frames)
        sharp = sorted(f.sharpness for f in frames)[len(frames) // 2]
        if bright < 55:
            add("lighting", "الإضاءة", "warn", "المقطع معتم. زد الإضاءة على المنتج أو الوجه.")
        elif bright > 215:
            add("lighting", "الإضاءة", "warn", "المقطع ساطع جدًا وقد تضيع التفاصيل.")
        else:
            add("lighting", "الإضاءة", "pass", "الإضاءة متوازنة.")
        add("sharpness", "الوضوح", "pass" if sharp >= 120 else "warn",
            "الصورة واضحة." if sharp >= 120 else "الصورة غير حادة. ثبّت الكاميرا ونظّف العدسة.")

    add("hook_motion", "حركة أول 3 ثوانٍ", "pass" if hook_motion >= 6 else "warn",
        "فيها حركة أو تغيير مشهد يشد الانتباه." if hook_motion >= 6 else "البداية ثابتة. أضف حركة أو نصًا أو لقطة مفاجئة في أول ثانيتين.")

    mean_db = audio.get("mean_db")
    if not media.has_audio:
        add("audio", "الصوت", "fail" if platform == "snapchat" else "warn",
            "لا يوجد صوت. Spotlight في سناب شات لا يقبل مقاطع بدون صوت." if platform == "snapchat"
            else "لا يوجد صوت. أضف تعليقًا صوتيًا أو موسيقى.")
    elif mean_db is not None and mean_db < -35:
        add("audio", "الصوت", "warn", f"الصوت منخفض ({mean_db:.0f} dB). ارفعه أو سجّل قريبًا من المايك.")
    else:
        add("audio", "الصوت", "pass", "الصوت واضح المستوى." if mean_db is not None else "يوجد صوت.")

    weights = {"pass": 1.0, "warn": 0.55, "fail": 0.0}
    score = round(100 * sum(weights[c.status] for c in checks) / len(checks)) if checks else 0
    if any(c.status == "fail" for c in checks):
        score = min(score, 45)
    return Technical(media=media, frames=frames, hook_motion=hook_motion, audio=audio, checks=checks, score=score)
