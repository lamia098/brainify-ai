"""The marketing pipeline (from the notebook's MarketingAssistant), stateless so Laravel owns the data."""
from datetime import date, timedelta

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser

from .config import friendly_error
from .prompts import brand_context, language_instructions, multi_platform_prompts, plan_prompt, prompt_chain, refine_prompt
from .schemas import Brand, ContentPlan, PostOutput
from .tools import PLATFORM_LIMITS, validate_content

post_parser = PydanticOutputParser(pydantic_object=PostOutput)
plan_parser = PydanticOutputParser(pydantic_object=ContentPlan)

JSON_ONLY = "\nأعد الإجابة بصيغة JSON صالحة فقط بدون أي نص إضافي أو علامات ```."


class BrainifyError(Exception):
    """A user-facing error with a friendly Arabic message."""


def _safe_parse(parser, message):
    try:
        return parser.invoke(message)
    except (OutputParserException, ValueError):
        return None


def full_text(post: PostOutput) -> str:
    tags = " ".join("#" + t.lstrip("#") for t in post.hashtags)
    return f"{post.post}\n\n{tags}".strip()


class MarketingAssistant:
    def __init__(self, llm):
        self.llm = llm
        self.post_chain = prompt_chain | llm
        self.plan_chain = plan_prompt | llm
        self.refine_chain = refine_prompt | llm | StrOutputParser()

    # ---------- helpers ----------
    @staticmethod
    def _base_inputs(brand: Brand, product: str, language: str, tone, audience) -> dict:
        return {
            "brand_context": brand_context(brand),
            "product": product.strip(),
            "language": language,
            "dialect": brand.dialect,
            "tone": tone or brand.tone,
            "audience": audience or brand.audience or "عام",
        }

    def _invoke(self, chain, inputs):
        try:
            return chain.invoke(inputs)
        except ValueError as error:
            raise BrainifyError(str(error)) from error
        except Exception as error:  # network / provider errors
            raise BrainifyError(f"ما قدرت أتصل بالنموذج: {friendly_error(error)}") from error

    def _shorten(self, brand, post: PostOutput, platform: str, language: str) -> PostOutput:
        limit = PLATFORM_LIMITS[platform]
        history = [AIMessage(content=full_text(post))]
        shorter = self._invoke(self.refine_chain, {
            "brand_context": brand_context(brand),
            "language_instructions": language_instructions(language, brand.dialect),
            "history": history,
            "input": f"اختصر نص المنشور فقط ليكون أقل من {limit - 40} حرف، بدون هاشتاقات.",
        })
        post.post = shorter.strip()
        post.hashtags = post.hashtags[:2]
        return post

    # ---------- public API ----------
    def generate_post(self, brand: Brand, product: str, platform: str, language="Arabic",
                      tone=None, audience=None, goal="awareness") -> dict:
        inputs = {
            **self._base_inputs(brand, product, language, tone, audience),
            "platform": platform, "goal": goal,
            "format_instructions": post_parser.get_format_instructions(),
        }
        post = _safe_parse(post_parser, self._invoke(self.post_chain, inputs))
        if post is None:  # one retry with a stricter instruction
            inputs["format_instructions"] += JSON_ONLY
            post = _safe_parse(post_parser, self._invoke(self.post_chain, inputs))
        if post is None:
            raise BrainifyError("رد النموذج جا بصيغة غلط، جربي مرة ثانية.")

        post.platform = platform
        post.hashtags = [h.lstrip("#").strip() for h in post.hashtags if h.strip()]
        validation = validate_content(full_text(post), platform)
        if validation["character_count"] > validation["character_limit"]:
            post = self._shorten(brand, post, platform, language)
            validation = validate_content(full_text(post), platform)

        return {"post": post.model_dump(), "full_text": full_text(post), "validation": validation}

    def generate_multi(self, brand: Brand, product: str, platforms: list[str], language="Arabic",
                       tone=None, audience=None, goal="awareness") -> dict:
        """Builds all platform prompts in parallel (RunnableParallel), then batches the LLM calls."""
        base = {
            **self._base_inputs(brand, product, language, tone, audience),
            "goal": goal, "format_instructions": post_parser.get_format_instructions() + JSON_ONLY,
        }
        prompts = self._invoke(multi_platform_prompts(platforms), base)
        try:
            replies = self.llm.batch([prompts[p] for p in platforms], config={"max_concurrency": 4})
        except Exception as error:
            raise BrainifyError(f"ما قدرت أتصل بالنموذج: {friendly_error(error)}") from error

        results = {}
        for platform, reply in zip(platforms, replies):
            post = _safe_parse(post_parser, reply)
            if post is None:
                results[platform] = {"error": "الرد جا بصيغة غلط"}
                continue
            post.platform = platform
            post.hashtags = [h.lstrip("#").strip() for h in post.hashtags if h.strip()]
            validation = validate_content(full_text(post), platform)
            if validation["character_count"] > validation["character_limit"]:
                post = self._shorten(brand, post, platform, language)
                validation = validate_content(full_text(post), platform)
            results[platform] = {"post": post.model_dump(), "full_text": full_text(post), "validation": validation}
        return {"results": results}

    def generate_plan(self, brand: Brand, product: str, platforms: list[str], days=7,
                      language="Arabic", tone=None, audience=None) -> dict:
        inputs = {
            **self._base_inputs(brand, product, language, tone, audience),
            "language_instructions": language_instructions(language, brand.dialect),
            "platforms": ", ".join(platforms), "days": days,
            "format_instructions": plan_parser.get_format_instructions() + JSON_ONLY,
        }
        plan = _safe_parse(plan_parser, self._invoke(self.plan_chain, inputs))
        if plan is None or not plan.items:
            raise BrainifyError("الخطة جات بصيغة غلط، جربي مرة ثانية.")

        items = []
        for index, item in enumerate(plan.items[:days]):
            data = item.model_dump()
            if data["platform"] not in platforms:
                data["platform"] = platforms[index % len(platforms)]
            data["publish_date"] = (date.today() + timedelta(days=index + 1)).isoformat()
            items.append(data)
        return {"items": items}

    def refine(self, brand: Brand, history: list[dict], instruction: str, language="Arabic") -> dict:
        if not instruction.strip():
            raise BrainifyError("اكتبي طلب التعديل أول (مثل: اختصري)")
        messages = [
            HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
            for m in history[-12:]
        ]
        text = self._invoke(self.refine_chain, {
            "brand_context": brand_context(brand),
            "language_instructions": language_instructions(language, brand.dialect),
            "history": messages,
            "input": instruction.strip(),
        })
        return {"text": text.strip()}
