"""Offline tests: a fake LLM stands in for OpenAI, so no keys are needed."""
import json

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.pipeline import MarketingAssistant
from app.prompts import prompt_chain
from app.schemas import Brand

BRAND = Brand(name="علامة الاختبار", industry="متجر إلكتروني", tone="دافئة وعصرية",
              audience="الشباب في الرياض", main_hashtag="#علامة_الاختبار")

POST = json.dumps({"platform": "Instagram", "hook": "بداية جديدة",
                   "post": "جرّب المنتج الجديد", "hashtags": ["علامة_الاختبار", "الرياض"],
                   "call_to_action": "زورونا اليوم"}, ensure_ascii=False)


def test_prompt_has_brand_and_rules():
    text = prompt_chain.invoke({"brand_context": "اسم العلامة: علامة الاختبار", "product": "منتج",
                                "platform": "X", "language": "Arabic", "dialect": "najdi",
                                "tone": "دافئة", "audience": "الشباب", "goal": "sales"}).to_string()
    assert "علامة الاختبار" in text and "280" in text and "النجدية" in text


def test_generate_post():
    out = MarketingAssistant(FakeListChatModel(responses=[POST])).generate_post(BRAND, "منتج", "Instagram")
    assert out["validation"]["valid"]
    assert "#علامة_الاختبار" in out["full_text"]


def test_generate_post_retries_bad_json():
    llm = FakeListChatModel(responses=["مو JSON", POST])
    out = MarketingAssistant(llm).generate_post(BRAND, "منتج", "Instagram")
    assert out["post"]["post"]


def test_plan():
    plan = json.dumps({"items": [{"day": "الأحد", "platform": "TikTok", "idea": "كواليس",
                                  "content_type": "ريلز", "suggested_text": "تعالوا شوفوا"}]}, ensure_ascii=False)
    out = MarketingAssistant(FakeListChatModel(responses=[plan])).generate_plan(BRAND, "منتج", ["TikTok"], days=1)
    assert out["items"][0]["publish_date"]


def test_refine():
    out = MarketingAssistant(FakeListChatModel(responses=["نص أقصر"])).refine(
        BRAND, [{"role": "assistant", "content": "نص طويل"}], "اختصر")
    assert out["text"] == "نص أقصر"
