"""Brainify Designer: on-brand post designs (copy + AI image), motion-graphics scripts, and Sora videos.

The image is generated WITHOUT text; Laravel's front end lays the Arabic headline over it in a brand template,
so the lettering is always correct.
"""
import base64
import os
import re

import httpx
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from .config import TIMEOUT, friendly_error
from .pipeline import BrainifyError
from .prompts import brand_context, language_instructions
from .schemas import Brand

API = "https://api.openai.com/v1"
IMAGE_MODEL = os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-1-mini")
IMAGE_QUALITY = os.getenv("OPENAI_IMAGE_QUALITY", "medium")
VIDEO_MODEL = os.getenv("OPENAI_VIDEO_MODEL", "sora-2")

SIZES = {"square": "1024x1024", "story": "1024x1536"}


class DesignCopy(BaseModel):
    headline: str = Field(description="عنوان قصير جدًا للتصميم، 2 إلى 6 كلمات")
    subline: str = Field(default="", description="سطر داعم قصير، أقل من 12 كلمة")
    cta: str = Field(default="", description="دعوة لاتخاذ إجراء من 1 إلى 3 كلمات")
    image_prompt: str = Field(description="English prompt for a photo/illustration with NO text, letters or logos in it")


class Scene(BaseModel):
    text: str = Field(description="جملة قصيرة تظهر على الشاشة، 2 إلى 7 كلمات")
    sub: str = Field(default="", description="سطر صغير اختياري")


class MotionScript(BaseModel):
    scenes: list[Scene] = Field(description="من 3 إلى 5 مشاهد")
    cta: str = Field(description="دعوة ختامية قصيرة")
    sora_prompt: str = Field(default="", description="English cinematic prompt for a short vertical video, no text on screen")


_design_prompt = ChatPromptTemplate.from_messages([
    ("system", "أنت مدير فني ومسوّق. تكتب نصوص تصاميم السوشال ميديا لعلامة تجارية، قصيرة وقوية، وتكتب وصف صورة بالإنجليزية للمصمم.\n"
               "{brand_context}\n{language_instructions}\n"
               "وصف الصورة: صورة احترافية تناسب العلامة والفكرة، بدون أي كتابة أو حروف أو شعارات داخل الصورة، "
               "مع مساحة هادئة لوضع العنوان. النمط: {style}."),
    ("human", "فكرة التصميم: {idea}\nالمقاس: {fmt}"),
])

_motion_prompt = ChatPromptTemplate.from_messages([
    ("system", "أنت كاتب فيديوهات موشن جرافيكس قصيرة (10 إلى 15 ثانية) لتيك توك وسناب.\n"
               "{brand_context}\n{language_instructions}\n"
               "اكتب مشاهد قصيرة جدًا كل واحد جملة تظهر على الشاشة، تبدأ بخطّاف قوي وتنتهي بدعوة. "
               "واكتب أيضًا وصفًا سينمائيًا بالإنجليزية لفيديو عمودي قصير بدون أي كتابة على الشاشة."),
    ("human", "فكرة الفيديو: {idea}"),
])


class Creative:
    def __init__(self, llm):
        self.llm = llm

    def _structured(self, prompt, schema, inputs):
        try:
            return (prompt | self.llm.with_structured_output(schema)).invoke(inputs)
        except Exception as error:
            raise BrainifyError(f"ما قدرت أكتب نص التصميم: {friendly_error(error)}") from error

    # ---------- designs ----------
    def design(self, brand: Brand, idea: str, fmt: str = "square", style: str = "", language: str = "Arabic",
               with_image: bool = True) -> dict:
        copy: DesignCopy = self._structured(_design_prompt, DesignCopy, {
            "brand_context": brand_context(brand),
            "language_instructions": language_instructions(language, brand.dialect),
            "idea": idea.strip(), "fmt": "مربع للمنشور" if fmt == "square" else "عمودي للستوري",
            "style": style or "editorial product photography, soft natural light",
        })
        image = self.image(copy.image_prompt, fmt) if with_image else None
        return {"copy": copy.model_dump(), "image_b64": image, "image_model": IMAGE_MODEL if image else None}

    @staticmethod
    def image(prompt: str, fmt: str = "square") -> str:
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise BrainifyError("أضيفي OPENAI_API_KEY عشان أرسم الصور.")
        body = {"model": IMAGE_MODEL, "prompt": prompt + ". No text, no letters, no logos, no watermarks.",
                "size": SIZES.get(fmt, SIZES["square"]), "quality": IMAGE_QUALITY, "n": 1}
        try:
            res = httpx.post(f"{API}/images/generations", json=body, timeout=max(TIMEOUT, 180),
                             headers={"Authorization": f"Bearer {key}"})
            if res.status_code >= 400:
                raise RuntimeError(f"{res.status_code} {res.text[:300]}")
            item = res.json()["data"][0]
            if item.get("b64_json"):
                return item["b64_json"]
            return base64.b64encode(httpx.get(item["url"], timeout=60).content).decode()
        except BrainifyError:
            raise
        except Exception as error:
            raise BrainifyError(f"ما قدرت أرسم الصورة: {friendly_error(error)}") from error

    # ---------- motion ----------
    def motion(self, brand: Brand, idea: str, language: str = "Arabic") -> dict:
        script: MotionScript = self._structured(_motion_prompt, MotionScript, {
            "brand_context": brand_context(brand),
            "language_instructions": language_instructions(language, brand.dialect),
            "idea": idea.strip(),
        })
        script.scenes = script.scenes[:5]
        return script.model_dump()


# ---------- Sora (OpenAI video API) ----------
def _key() -> str:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise BrainifyError("أضيفي OPENAI_API_KEY عشان أسوي الفيديو.")
    return key


def video_create(prompt: str, seconds: int = 8, size: str = "720x1280") -> dict:
    seconds = 4 if seconds <= 4 else 8 if seconds <= 8 else 12
    try:
        res = httpx.post(f"{API}/videos", timeout=60, headers={"Authorization": f"Bearer {_key()}"},
                         json={"model": VIDEO_MODEL, "prompt": prompt, "seconds": str(seconds), "size": size})
        if res.status_code >= 400:
            raise RuntimeError(f"{res.status_code} {res.text[:300]}")
        data = res.json()
        return {"id": data["id"], "status": data.get("status", "queued"), "progress": data.get("progress", 0)}
    except BrainifyError:
        raise
    except Exception as error:
        raise BrainifyError(f"ما قدرت أبدأ الفيديو: {friendly_error(error)}") from error


def _check_id(video_id: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_-]{4,100}", video_id or ""):
        raise BrainifyError("رقم الفيديو غير صحيح.")


def video_status(video_id: str) -> dict:
    _check_id(video_id)
    try:
        res = httpx.get(f"{API}/videos/{video_id}", timeout=30, headers={"Authorization": f"Bearer {_key()}"})
        if res.status_code >= 400:
            raise RuntimeError(f"{res.status_code} {res.text[:300]}")
        data = res.json()
        err = (data.get("error") or {}).get("message") if isinstance(data.get("error"), dict) else None
        return {"id": video_id, "status": data.get("status"), "progress": data.get("progress", 0), "error": err}
    except BrainifyError:
        raise
    except Exception as error:
        raise BrainifyError(f"ما قدرت أتابع الفيديو: {friendly_error(error)}") from error


def video_content(video_id: str):
    """Streams the finished MP4 from OpenAI."""
    _check_id(video_id)
    client = httpx.Client(timeout=300, headers={"Authorization": f"Bearer {_key()}"})
    req = client.build_request("GET", f"{API}/videos/{video_id}/content")
    res = client.send(req, stream=True)
    if res.status_code >= 400:
        res.close()
        client.close()
        raise BrainifyError("الفيديو مو جاهز أو انتهت صلاحيته.")

    def body():
        try:
            yield from res.iter_bytes(1024 * 256)
        finally:
            res.close()
            client.close()
    return body()
