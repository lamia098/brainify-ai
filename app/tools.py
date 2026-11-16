"""Quality tools (from Rimas's part): character limits, hashtag extraction, validation."""
import re

PLATFORM_LIMITS = {
    "X": 280,
    "Instagram": 2200,
    "TikTok": 2200,
    "LinkedIn": 3000,
    "Snapchat": 250,
}

_HASHTAG = re.compile(r"(?<!\w)#([\w؀-ۿ]+)")


def count_characters(text: str) -> int:
    if not isinstance(text, str):
        raise TypeError("Post content must be text.")
    return len(text)


def extract_hashtags(text: str) -> list[str]:
    if not isinstance(text, str):
        raise TypeError("Post content must be text.")
    return _HASHTAG.findall(text)


def validate_content(text: str, platform: str, max_hashtags: int = 10) -> dict:
    if not isinstance(text, str):
        raise TypeError("Post content must be text.")
    if platform not in PLATFORM_LIMITS:
        raise ValueError("Unsupported social media platform.")
    if isinstance(max_hashtags, bool) or not isinstance(max_hashtags, int) or max_hashtags < 0:
        raise ValueError("max_hashtags must be a non-negative integer.")

    hashtags = extract_hashtags(text)
    character_count = count_characters(text)
    character_limit = PLATFORM_LIMITS[platform]
    errors = []
    if not text.strip():
        errors.append("المنشور فاضي")
    if character_count > character_limit:
        errors.append(f"تعدّى حد الأحرف: {character_count}/{character_limit}")
    if len(hashtags) > max_hashtags:
        errors.append(f"هاشتاقات كثير: {len(hashtags)}/{max_hashtags}")

    return {
        "valid": not errors,
        "platform": platform,
        "character_count": character_count,
        "character_limit": character_limit,
        "usage_percent": round(min(100, character_count * 100 / character_limit), 1),
        "hashtags": hashtags,
        "hashtag_count": len(hashtags),
        "errors": errors,
    }


try:
    from langchain_core.tools import tool

    @tool
    def validate_post_tool(text: str, platform: str) -> dict:
        """Check a social media post: character count, hashtags and platform limits."""
        try:
            return {"success": True, "result": validate_content(text, platform)}
        except (TypeError, ValueError) as error:
            return {"success": False, "message": str(error)}

except ImportError:  # pragma: no cover
    validate_post_tool = None
