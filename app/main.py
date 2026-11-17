"""Brainify AI service — FastAPI wrapper around the LangChain pipeline.

Laravel calls this service over HTTP; it never stores data itself.
Run:  uvicorn app.main:app --port 8001
"""
import hmac
import json
import os
import shutil
import tempfile

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

from . import config
from .pipeline import BrainifyError, MarketingAssistant
from .creative import Creative, video_content, video_create, video_status
from .review import VideoReviewer
from .schemas import ImageRequest, DesignRequest, MotionRequest, VideoCreateRequest, VideoMeta, MultiPostRequest, PlanRequest, PostRequest, RefineRequest, ValidateRequest
from .tools import PLATFORM_LIMITS, validate_content

app = FastAPI(title="Brainify AI Service", version="1.0.0")


def require_key(x_brainify_key: str = Header(default="")):
    if config.SERVICE_KEY and not hmac.compare_digest(x_brainify_key, config.SERVICE_KEY):
        raise HTTPException(status_code=401, detail="مفتاح الخدمة غير صحيح")


def assistant(provider: str | None) -> MarketingAssistant:
    try:
        return MarketingAssistant(config.build_llm(provider))
    except (RuntimeError, ValueError, ImportError) as error:
        raise BrainifyError(str(error)) from error


@app.exception_handler(BrainifyError)
async def brainify_error(_, exc: BrainifyError):
    return JSONResponse(status_code=422, content={"ok": False, "message": str(exc)})


@app.get("/health")
def health():
    return {
        "ok": True,
        "providers": config.available_providers(),
        "default": config.DEFAULT_PROVIDER,
        "models": {p: config.model_name(p) for p in config.PROVIDERS},
        "platforms": PLATFORM_LIMITS,
    }


@app.post("/v1/post", dependencies=[Depends(require_key)])
def generate_post(req: PostRequest):
    data = assistant(req.provider).generate_post(
        req.brand, req.product, req.platform, req.language, req.tone, req.audience, req.goal)
    return {"ok": True, **data}


@app.post("/v1/multi", dependencies=[Depends(require_key)])
def generate_multi(req: MultiPostRequest):
    data = assistant(req.provider).generate_multi(
        req.brand, req.product, list(req.platforms), req.language, req.tone, req.audience, req.goal)
    return {"ok": True, **data}


@app.post("/v1/plan", dependencies=[Depends(require_key)])
def generate_plan(req: PlanRequest):
    data = assistant(req.provider).generate_plan(
        req.brand, req.product, list(req.platforms), req.days, req.language, req.tone, req.audience)
    return {"ok": True, **data}


@app.post("/v1/refine", dependencies=[Depends(require_key)])
def refine(req: RefineRequest):
    data = assistant(req.provider).refine(
        req.brand, [m.model_dump() for m in req.history], req.instruction, req.language)
    return {"ok": True, **data}


@app.post("/v1/validate", dependencies=[Depends(require_key)])
def validate(req: ValidateRequest):
    return {"ok": True, "validation": validate_content(req.text, req.platform, req.max_hashtags)}


@app.post("/v1/video/review", dependencies=[Depends(require_key)])
def review_video(file: UploadFile = File(...), meta: str = Form(...)):
    """Multipart: `file` = the video, `meta` = JSON matching VideoMeta (brand, caption, language, goal, provider)."""
    try:
        info = VideoMeta.model_validate(json.loads(meta))
    except (ValueError, TypeError) as error:
        raise BrainifyError("بيانات المقطع غير مكتملة.") from error

    suffix = os.path.splitext(file.filename or "")[1].lower() or ".mp4"
    limit = config.MAX_VIDEO_MB * 1024 * 1024
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "video" + suffix)
        with open(path, "wb") as out:
            shutil.copyfileobj(file.file, out, length=1024 * 1024)
        if os.path.getsize(path) > limit:
            raise BrainifyError(f"حجم المقطع أكبر من {config.MAX_VIDEO_MB} ميجابايت.")
        try:
            llm = config.build_llm(info.provider, vision=True)
        except (RuntimeError, ValueError, ImportError) as error:
            raise BrainifyError(str(error)) from error
        report = VideoReviewer(llm).review(path, info)
    return {"ok": True, "report": report}


# ---------- Designer: post designs, motion scripts, Sora videos ----------
def creative(provider: str | None) -> Creative:
    try:
        return Creative(config.build_llm(provider))
    except (RuntimeError, ValueError, ImportError) as error:
        raise BrainifyError(str(error)) from error


@app.post("/v1/design", dependencies=[Depends(require_key)])
def design(req: DesignRequest):
    return {"ok": True, **creative(req.provider).design(req.brand, req.idea, req.format, req.style, req.language, req.with_image)}


@app.post("/v1/motion", dependencies=[Depends(require_key)])
def motion(req: MotionRequest):
    return {"ok": True, **creative(req.provider).motion(req.brand, req.idea, req.language)}


@app.post("/v1/sora", dependencies=[Depends(require_key)])
def sora_create(req: VideoCreateRequest):
    return {"ok": True, **video_create(req.prompt, req.seconds)}


@app.get("/v1/sora/{video_id}", dependencies=[Depends(require_key)])
def sora_status(video_id: str):
    return {"ok": True, **video_status(video_id)}


@app.get("/v1/sora/{video_id}/content", dependencies=[Depends(require_key)])
def sora_content(video_id: str):
    return StreamingResponse(video_content(video_id), media_type="video/mp4")


@app.post("/v1/image", dependencies=[Depends(require_key)])
def image(req: ImageRequest):
    return {"ok": True, "image_b64": Creative.image(req.prompt, req.format)}
