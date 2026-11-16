"""Video review tests. Real clips are generated with ffmpeg; a fake LLM plays the vision model."""
import json
import shutil
import subprocess

import pytest

from app.video import probe, technical_review, frame_stats, grab_frame

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("clips")
    good, bad = d / "good.mp4", d / "bad.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=720x1280:rate=30:duration=8",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=8", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(good)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x101010:size=480x270:rate=30:duration=2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(bad)], check=True)
    return good, bad


def test_probe_and_checks(clips):
    good, bad = clips
    m = probe(str(good))
    assert m.vertical and m.has_audio and 7.5 < m.duration < 8.5
    stats = [frame_stats(t, grab_frame(str(good), t)) for t in (0.5, 4.0)]
    review = technical_review(m, stats, 10, {"mean_db": -20})
    assert not any(c.status == "fail" for c in review.checks)

    mb = probe(str(bad))
    rb = technical_review(mb, [], 0, {"mean_db": None})
    failed = {c.key for c in rb.checks if c.status == "fail"}
    assert {"duration", "resolution"} <= failed and rb.score <= 45


def test_platform_rules(clips):
    good, bad = clips
    m = probe(str(good))
    assert not any(c.status == "fail" for c in technical_review(m, [], 10, {"mean_db": -20}, "snapchat").checks)
    assert not any(c.status == "fail" for c in technical_review(m, [], 10, {"mean_db": -20}, "x").checks)
    mb = probe(str(bad))   # 2 s, horizontal, silent
    snap = {c.key for c in technical_review(mb, [], 0, {"mean_db": None}, "snapchat").checks if c.status == "fail"}
    assert {"duration", "aspect", "audio"} <= snap
    x = {c.key for c in technical_review(mb, [], 0, {"mean_db": None}, "x").checks if c.status == "fail"}
    assert "duration" not in x and "aspect" not in x   # X accepts 2 s horizontal


def test_full_review_with_fake_llm(clips):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from app.review import VideoReviewer
    from app.schemas import Brand, VideoMeta

    answer = json.dumps({
        "summary": "بداية واضحة ومنتج ظاهر.",
        "criteria": [{"key": k, "label": k, "score": 80, "note": "جيد"} for k in
                     ["hook", "message", "brand_fit", "visual", "audio", "cta", "caption", "format"]],
        "strengths": ["لقطة المنتج واضحة"], "improvements": ["أضف دعوة للشراء"],
        "suggested_caption": "جرّب المنتج الجديد", "suggested_hashtags": ["#منتج_جديد", "الرياض"],
        "best_cover_second": 2,
    }, ensure_ascii=False)
    reviewer = VideoReviewer(FakeListChatModel(responses=["ليس JSON", answer]), transcriber=lambda p: "أهلًا")
    meta = VideoMeta(brand=Brand(name="علامة الاختبار"), caption="منتج جديد", platform="x")
    report = reviewer.review(str(clips[0]), meta)
    assert report["creative_score"] == 80
    assert report["suggested_hashtags"][0] == "منتج_جديد" and report["platform"] == "x"
    assert report["transcript"] == "أهلًا" and report["verdict"]["level"] in {"ready", "improve"}
    assert len(report["criteria"]) == 8


def test_blocked_video_is_capped(clips):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from app.review import VideoReviewer
    from app.schemas import Brand, VideoMeta

    answer = json.dumps({"summary": "x", "criteria": [], "strengths": [], "improvements": [],
                         "suggested_caption": "", "suggested_hashtags": []})
    report = VideoReviewer(FakeListChatModel(responses=[answer]), transcriber=lambda p: None).review(
        str(clips[1]), VideoMeta(brand=Brand(name="س")))
    assert report["verdict"]["level"] == "blocked" and report["score"] <= 49
