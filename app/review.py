"""Marketing-quality review of a video before it goes to TikTok, Snapchat Spotlight or X.

1. Media checks (video.py): the chosen platform's limits + lighting, sharpness, hook motion, audio level.
2. Speech-to-text of the voice-over (when an OpenAI key is set).
3. A vision model looks at frames from the hook and the body, with the transcript, caption and
   brand profile, and scores 8 marketing criteria as structured output (Pydantic parser).
The final score blends the deterministic technical score with the creative score.
"""
import os
import tempfile

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser

from . import config
from .config import friendly_error
from .pipeline import BrainifyError
from .prompts import brand_context, language_instructions, GOALS
from .schemas import VideoMeta, VideoReview
from .video import (PLATFORMS, MediaError, extract_audio, frame_stats, frame_times, grab_frame, motion, probe,
                    audio_levels, technical_review, to_data_url)

review_parser = PydanticOutputParser(pydantic_object=VideoReview)

CRITERIA = {
    "hook": "قوة البداية (أول 3 ثوانٍ)",
    "message": "وضوح الرسالة",
    "brand_fit": "التوافق مع هوية العلامة",
    "visual": "جاذبية الصورة",
    "audio": "الصوت والتعليق",
    "cta": "الدعوة لاتخاذ إجراء",
    "caption": "الوصف والهاشتاقات",
    "format": "ملاءمة أسلوب المنصة",
}

CAPTION_RULES = {
    "tiktok": "الوصف حتى 2200 حرف؛ اجعله من سطرين إلى أربعة مع 4 إلى 6 هاشتاقات.",
    "snapchat": "الوصف في سناب قصير جدًا: جملة واحدة لا تتجاوز 100 حرف مع 2 إلى 3 هاشتاقات.",
    "x": "منشور إكس لا يتجاوز 280 حرفًا شاملة الهاشتاقات؛ اكتب جملة أو جملتين مع هاشتاقين على الأكثر.",
}

SYSTEM = """أنت مدير إبداعي متخصص في المحتوى التسويقي على {platform_name}. تقيّم المقاطع قبل نشرها بصراحة ودقة.
معيار format يقيس ملاءمة المقطع لأسلوب {platform_name} وجمهورها تحديدًا.
قواعد الوصف المقترح: {caption_rules}
تحكم على ما تراه في الإطارات وما يُقال في النص المفرّغ فقط، ولا تخترع تفاصيل غير موجودة.
الإطارات الثلاثة الأولى من أول 3 ثوانٍ (الهوك)، والبقية موزعة على المقطع.
قيّم هذه المعايير الثمانية بالضبط، كل معيار من 100، بنفس المفاتيح:
{criteria}
كن صارمًا: 85+ للممتاز فقط، و50 أو أقل لما يحتاج إعادة عمل.
اكتب الملاحظات والتحسينات بالعربية الفصحى المبسطة، محددة وقابلة للتنفيذ (مثال: "ابدأ بلقطة المنتج في يدك بدل الشعار").
لغة ولهجة الوصف المقترح (suggested_caption): {language_instructions}
لا تستخدم إيموجي."""


class VideoReviewer:
    def __init__(self, llm, transcriber=config.transcribe):
        self.llm = llm
        self.transcriber = transcriber

    def review(self, path: str, meta: VideoMeta) -> dict:
        try:
            media = probe(path)
        except MediaError as error:
            raise BrainifyError(str(error)) from error

        times = frame_times(media.duration, 8)
        shots = [(t, img) for t in times if (img := grab_frame(path, t)) is not None]
        if not shots:
            raise BrainifyError("تعذّر استخراج لقطات من المقطع.")

        stats = [frame_stats(t, img) for t, img in shots]
        hook = [img for t, img in shots if t < 3]
        hook_motion = max((motion(a, b) for a, b in zip(hook, hook[1:])), default=0.0)
        audio = audio_levels(path) if media.has_audio else {"mean_db": None, "max_db": None}
        technical = technical_review(media, stats, hook_motion, audio, meta.platform)

        transcript = None
        if media.has_audio:
            with tempfile.TemporaryDirectory() as tmp:
                mp3 = os.path.join(tmp, "audio.mp3")
                if extract_audio(path, mp3):
                    transcript = self.transcriber(mp3)

        creative = self._creative(shots, transcript, meta, technical)
        creative_score = round(sum(c["score"] for c in creative["criteria"]) / len(creative["criteria"]))
        overall = round(0.3 * technical.score + 0.7 * creative_score)
        if any(c.status == "fail" for c in technical.checks):
            overall = min(overall, 49)

        return {
            "platform": meta.platform,
            "score": overall,
            "verdict": self.verdict(overall, technical),
            "technical_score": technical.score,
            "creative_score": creative_score,
            "media": {
                "duration": round(media.duration, 1), "width": media.width, "height": media.height,
                "fps": media.fps, "has_audio": media.has_audio, "codec": media.video_codec,
                "size_mb": round(media.size_bytes / 1048576, 1),
            },
            "checks": [c.__dict__ for c in technical.checks],
            "transcript": transcript,
            **creative,
        }

    @staticmethod
    def verdict(score: int, technical) -> dict:
        if any(c.status == "fail" for c in technical.checks):
            return {"level": "blocked", "label": "لا يمكن نشره بعد", "text": "في المقطع مشكلة تقنية تمنع نشره على المنصة المختارة. أصلحها أولًا."}
        if score >= 80:
            return {"level": "ready", "label": "جاهز للنشر", "text": "المقطع قوي تسويقيًا ويمكن نشره كما هو."}
        if score >= 60:
            return {"level": "improve", "label": "جيد مع تحسينات", "text": "يمكن نشره، لكن التحسينات المقترحة سترفع أداءه."}
        return {"level": "rework", "label": "يحتاج إعادة عمل", "text": "ننصح بتعديل المقطع قبل نشره."}

    def _creative(self, shots, transcript, meta: VideoMeta, technical) -> dict:
        system = SYSTEM.format(
            platform_name=PLATFORMS[meta.platform]["name"],
            caption_rules=CAPTION_RULES[meta.platform],
            criteria="\n".join(f"- {k}: {v}" for k, v in CRITERIA.items()),
            language_instructions=language_instructions(meta.language, meta.brand.dialect),
        )
        facts = "\n".join(f"- {c.label}: {c.detail}" for c in technical.checks)
        text = f"""هوية العلامة التجارية:
{brand_context(meta.brand)}

هدف المقطع: {GOALS.get(meta.goal, meta.goal)}
الوصف الذي كتبه صاحب الحساب: {meta.caption or "(لم يكتب وصفًا)"}
النص المنطوق في المقطع: {transcript or "(لا يوجد تفريغ صوتي)"}
مدة المقطع: {technical.media.duration:.0f} ثانية

نتائج الفحص التقني (حقائق مقاسة، لا تناقضها):
{facts}

اللقطات بالترتيب، مع توقيت كل لقطة بالثواني: {", ".join(f"{t:.1f}" for t, _ in shots)}

{review_parser.get_format_instructions()}
أعد JSON صالحًا فقط."""
        content = [{"type": "text", "text": text}] + [
            {"type": "image_url", "image_url": {"url": to_data_url(img), "detail": "low"}} for _, img in shots
        ]
        messages = [SystemMessage(content=system), HumanMessage(content=content)]

        review = None
        for _ in range(2):
            try:
                review = review_parser.invoke(self.llm.invoke(messages))
                break
            except (OutputParserException, ValueError):
                continue
            except Exception as error:
                raise BrainifyError(f"تعذّر الاتصال بنموذج التحليل: {friendly_error(error)}") from error
        if review is None:
            raise BrainifyError("جاء رد التحليل بصيغة غير صحيحة. حاول مرة أخرى.")

        by_key = {c.key: c for c in review.criteria}
        criteria = []
        for key, label in CRITERIA.items():
            c = by_key.get(key)
            criteria.append({"key": key, "label": label, "score": max(0, min(100, c.score)) if c else 50,
                             "note": c.note if c else "لم يُقيَّم هذا المعيار."})
        return {
            "summary": review.summary,
            "criteria": criteria,
            "strengths": review.strengths[:4],
            "improvements": review.improvements[:5],
            "suggested_caption": review.suggested_caption.strip(),
            "suggested_hashtags": [h.lstrip("#").strip() for h in review.suggested_hashtags if h.strip()][:8],
            "best_cover_second": max(0.0, min(review.best_cover_second, technical.media.duration)),
        }
