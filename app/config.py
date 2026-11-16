"""Model provider for Brainify: OpenAI (text, vision and speech-to-text)."""
import os

from dotenv import load_dotenv

load_dotenv()

PROVIDERS = ("openai",)

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

# Video review: a model that can see images, and speech-to-text for the voice-over
OPENAI_VISION_MODEL = os.getenv("OPENAI_VISION_MODEL", OPENAI_MODEL)
OPENAI_TRANSCRIBE_MODEL = os.getenv("OPENAI_TRANSCRIBE_MODEL", "gpt-4o-mini-transcribe")
MAX_VIDEO_MB = int(os.getenv("MAX_VIDEO_MB", "500"))

DEFAULT_PROVIDER = os.getenv("DEFAULT_PROVIDER", "openai").lower()
SERVICE_KEY = os.getenv("BRAINIFY_SERVICE_KEY", "")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.8"))
TIMEOUT = int(os.getenv("LLM_TIMEOUT", "90"))


def available_providers() -> list[str]:
    found = []
    if os.getenv("OPENAI_API_KEY"):
        found.append("openai")
    return found


def model_name(provider: str) -> str:
    return OPENAI_MODEL


def build_llm(provider: str | None = None, vision: bool = False):
    provider = (provider or DEFAULT_PROVIDER).lower()
    if provider not in PROVIDERS:
        raise ValueError(f"المزوّد '{provider}' غير مدعوم. المتاح: openai")

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("أضيفي OPENAI_API_KEY في ملف .env")
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=OPENAI_VISION_MODEL if vision else OPENAI_MODEL,
                      temperature=0.4 if vision else TEMPERATURE, max_retries=2, timeout=TIMEOUT)


def transcribe(audio_path: str) -> str | None:
    """Speech-to-text for the voice-over. Needs OPENAI_API_KEY; returns None when unavailable."""
    if not os.getenv("OPENAI_API_KEY"):
        return None
    try:
        from openai import OpenAI

        with open(audio_path, "rb") as fh:
            result = OpenAI(timeout=TIMEOUT).audio.transcriptions.create(model=OPENAI_TRANSCRIBE_MODEL, file=fh)
        return (getattr(result, "text", "") or "").strip() or None
    except Exception:
        return None


def friendly_error(error: Exception) -> str:
    text = str(error)
    low = text.lower()
    if "insufficient_quota" in low or "429" in low or "rate limit" in low or "credits" in low:
        return "خلص الرصيد أو تعدّيتي الحد المسموح"
    if "401" in low or "api key" in low or "incorrect" in low:
        return "المفتاح مو صحيح"
    if "404" in low or "does not exist" in low or "not found" in low:
        return "النموذج مو متاح لحسابك"
    return text[:160].replace("\n", " ")
