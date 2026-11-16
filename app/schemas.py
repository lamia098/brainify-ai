"""Request/response models (Pydantic) — shared by the API and the output parsers."""
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

Platform = Literal["Instagram", "TikTok", "X", "LinkedIn", "Snapchat"]
Language = Literal["Arabic", "English"]
Provider = Literal["openai"]


class Brand(BaseModel):
    """Any brand — this is what makes Brainify work for every business, not one."""
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=2000)
    tone: str = Field(default="ودية وواثقة", max_length=200)
    audience: str = Field(default="", max_length=500)
    industry: str = Field(default="", max_length=120)
    key_message: str = Field(default="", max_length=300)
    main_hashtag: str = Field(default="", max_length=60)
    dialect: str = Field(default="najdi", max_length=20)


# ---------- output parsers (structured LLM output) ----------
class PostOutput(BaseModel):
    platform: str = Field(description="اسم المنصة")
    hook: str = Field(default="", description="الجملة الافتتاحية الخاطفة")
    post: str = Field(description="نص المنشور الجاهز للنشر")
    hashtags: List[str] = Field(description="قائمة الهاشتاقات بدون علامة #")
    call_to_action: str = Field(default="", description="دعوة لاتخاذ إجراء")


class PlanItem(BaseModel):
    day: str = Field(description="اليوم")
    platform: str = Field(description="المنصة")
    idea: str = Field(description="فكرة المحتوى")
    content_type: str = Field(default="", description="نوع المحتوى: ريلز، كاروسيل، ستوري، ثريد...")
    suggested_text: str = Field(description="النص المقترح")


class ContentPlan(BaseModel):
    items: List[PlanItem]


# ---------- API requests ----------
class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class PostRequest(BaseModel):
    brand: Brand
    product: str = Field(min_length=2, max_length=1500)
    platform: Platform = "Instagram"
    language: Language = "Arabic"
    tone: Optional[str] = None
    audience: Optional[str] = None
    goal: str = Field(default="awareness", max_length=40)
    provider: Optional[Provider] = None


class MultiPostRequest(BaseModel):
    brand: Brand
    product: str = Field(min_length=2, max_length=1500)
    platforms: List[Platform] = Field(default_factory=lambda: ["Instagram", "TikTok", "X", "LinkedIn"])
    language: Language = "Arabic"
    tone: Optional[str] = None
    audience: Optional[str] = None
    goal: str = "awareness"
    provider: Optional[Provider] = None


class PlanRequest(BaseModel):
    brand: Brand
    product: str = Field(min_length=2, max_length=1500)
    platforms: List[Platform] = Field(default_factory=lambda: ["Instagram", "TikTok"])
    days: int = Field(default=7, ge=1, le=30)
    language: Language = "Arabic"
    tone: Optional[str] = None
    audience: Optional[str] = None
    provider: Optional[Provider] = None


class RefineRequest(BaseModel):
    brand: Brand
    history: List[HistoryMessage] = Field(min_length=1)
    instruction: str = Field(min_length=1, max_length=600)
    language: Language = "Arabic"
    provider: Optional[Provider] = None


class ValidateRequest(BaseModel):
    text: str
    platform: Platform
    max_hashtags: int = Field(default=10, ge=0, le=60)


# ---------- video review ----------
class Criterion(BaseModel):
    key: str = Field(description="hook | message | brand_fit | visual | audio | cta | caption | format")
    label: str = Field(description="اسم المعيار بالعربية")
    score: int = Field(ge=0, le=100, description="الدرجة من 100")
    note: str = Field(description="ملاحظة قصيرة ومحددة عن هذا المقطع")


class VideoReview(BaseModel):
    summary: str = Field(description="خلاصة التقييم في جملتين")
    criteria: List[Criterion] = Field(description="8 معايير بالضبط")
    strengths: List[str] = Field(description="2 إلى 4 نقاط قوة")
    improvements: List[str] = Field(description="3 إلى 5 تحسينات عملية مرتبة حسب الأثر")
    suggested_caption: str = Field(description="وصف مقترح للمقطع جاهز للنشر بدون هاشتاقات")
    suggested_hashtags: List[str] = Field(description="5 إلى 8 هاشتاقات بدون علامة #")
    best_cover_second: float = Field(default=1.0, description="أفضل ثانية لصورة الغلاف")


class VideoMeta(BaseModel):
    brand: Brand
    platform: Literal["tiktok", "snapchat", "x"] = "tiktok"
    caption: str = Field(default="", max_length=2200)
    language: Language = "Arabic"
    goal: str = "awareness"
    provider: Optional[Provider] = None
