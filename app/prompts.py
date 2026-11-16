"""Prompt templates + LCEL chains (from Amal's part), generalized so they work for any brand."""
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnableParallel

from .schemas import Brand
from .tools import PLATFORM_LIMITS

PLATFORM_RULES = {
    "Instagram": """- Open with a scroll-stopping hook in the first line.
- Visual, warm storytelling that shows how the product fits the reader's life.
- Short paragraphs with line breaks; 5–10 relevant hashtags at the end.
- End with a soft call to action (save, share, visit link in bio).""",
    "TikTok": """- Very short, energetic, spoken-style caption that sounds natural out loud.
- First 3 words must create curiosity.
- Focus on the result / transformation / quick tip.
- 3–6 trending-style hashtags.""",
    "X": """- MUST stay under 280 characters including hashtags.
- One sharp idea: the product's single strongest benefit.
- Punchy hook + short call to action. Max 2 hashtags.""",
    "LinkedIn": """- Professional, insightful tone; open with an insight or a number.
- Explain the value for customers and the brand's story/mission.
- 3–5 short paragraphs, end with a question to invite discussion. 3 hashtags max.""",
    "Snapchat": """- MUST stay under 250 characters.
- Casual, friendly, like a message to a friend; urgency (today / limited).
- 1–2 hashtags max.""",
}

DIALECTS = {
    "najdi": (
        "اكتب باللهجة النجدية السعودية بأسلوب قريب وراقٍ وسهل، مو فصحى رسمية. "
        "استخدم مفردات طبيعية مثل: وش، ابغى، كذا، زين، الحين، تستاهل، لا تفوّت."
    ),
    "hijazi": "اكتب باللهجة الحجازية بأسلوب لطيف وقريب، مثل: إيش، مرة، كده، يا جماعة.",
    "gulf": "اكتب بلهجة خليجية بيضاء مفهومة لكل دول الخليج، بأسلوب ودود وعصري.",
    "msa": "اكتب بالعربية الفصحى المبسطة الحديثة، واضحة وجذابة وغير متكلفة.",
}

GOALS = {
    "awareness": "زيادة الوعي بالعلامة والتعريف بالمنتج",
    "sales": "دفع القارئ للشراء الآن (عرض، فائدة واضحة، إلحاح لطيف)",
    "engagement": "رفع التفاعل (سؤال، تحدي، رأي، مشاركة)",
    "launch": "الإعلان عن إطلاق منتج جديد وصناعة الحماس",
    "loyalty": "تعزيز ولاء العملاء الحاليين وشكرهم",
}


def language_instructions(language: str, dialect: str) -> str:
    if language == "English":
        return "Write the content in natural, modern English."
    return DIALECTS.get(dialect, DIALECTS["najdi"])


def brand_context(brand: Brand) -> str:
    lines = [f"اسم العلامة: {brand.name}"]
    if brand.industry:
        lines.append(f"المجال: {brand.industry}")
    if brand.description:
        lines.append(f"الوصف: {brand.description}")
    lines.append(f"النبرة: {brand.tone}")
    if brand.audience:
        lines.append(f"الجمهور: {brand.audience}")
    if brand.key_message:
        lines.append(f"الرسالة الأساسية: {brand.key_message}")
    if brand.main_hashtag:
        lines.append(f"الهاشتاق الرئيسي: {brand.main_hashtag.lstrip('#')}")
    return "\n".join(lines)


SYSTEM = """أنت Brainify — كاتب محتوى تسويقي محترف يكتب لأي علامة تجارية في أي مجال.
تحافظ على هوية العلامة ونبرتها، وتكتب محتوى أصلي غير مكرر، بدون مبالغات أو ادعاءات غير صحيحة.

تعليمات المنصة ({platform}، الحد الأقصى {limit} حرف):
{platform_instructions}

تعليمات اللغة:
{language_instructions}

لا تستخدم أي إيموجي إلا إذا طلب المستخدم ذلك صراحة."""

post_prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("human", """هوية العلامة التجارية:
{brand_context}

المنتج / الفكرة: {product}
النبرة المطلوبة: {tone}
الجمهور المستهدف: {audience}
هدف المنشور: {goal}

اكتب منشورًا واحدًا جاهزًا للنشر على {platform}.
{format_instructions}"""),
]).partial(format_instructions="")


def prepare_post_inputs(data: dict) -> dict:
    platform = data.get("platform")
    if platform not in PLATFORM_RULES:
        raise ValueError(f"المنصة '{platform}' غير مدعومة. المتاح: {', '.join(PLATFORM_RULES)}")
    language = data.get("language", "Arabic")
    if language not in ("Arabic", "English"):
        raise ValueError("اللغة غير مدعومة. المتاح: Arabic أو English")
    return {
        **data,
        "limit": PLATFORM_LIMITS[platform],
        "platform_instructions": PLATFORM_RULES[platform],
        "language_instructions": language_instructions(language, data.get("dialect", "najdi")),
        "goal": GOALS.get(data.get("goal", "awareness"), data.get("goal", "")),
    }


prompt_chain = RunnableLambda(prepare_post_inputs) | post_prompt


def multi_platform_prompts(platforms: list[str]):
    """RunnableParallel: one prompt per platform from the same input (Step 9 in the notebook)."""
    return RunnableParallel({
        p: RunnableLambda(lambda data, p=p: {**data, "platform": p}) | prompt_chain
        for p in platforms
    })


plan_prompt = ChatPromptTemplate.from_messages([
    ("system", """أنت خبير استراتيجية محتوى لمنصات التواصل.
نوّع المحتوى (تعريف بالمنتج، نصائح استخدام، قبل/بعد، كواليس، آراء العملاء، عروض، تفاعل).
حافظ على هوية العلامة والنبرة المطلوبة، ووزّع الأيام على المنصات المختارة بذكاء.
{language_instructions}
لا تستخدم إيموجي."""),
    ("human", """هوية العلامة التجارية:
{brand_context}

المنتج / الحملة: {product}
النبرة: {tone}
الجمهور المستهدف: {audience}
المنصات: {platforms}
عدد الأيام: {days}

أنشئ خطة محتوى من {days} عنصر (عنصر لكل يوم). لكل عنصر: اليوم، المنصة، نوع المحتوى، الفكرة، والنص المقترح.
{format_instructions}"""),
])

refine_prompt = ChatPromptTemplate.from_messages([
    ("system", """أنت محرر محتوى تسويقي للعلامة التالية:
{brand_context}

عدّل آخر نص في المحادثة حسب طلب المستخدم مع الحفاظ على هوية العلامة.
أعد النص المعدّل فقط بدون شرح أو مقدمات.
{language_instructions}"""),
    MessagesPlaceholder("history"),
    ("human", "{input}"),
])
