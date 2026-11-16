from app.tools import count_characters, extract_hashtags, validate_content


def test_counts():
    assert count_characters("Hello") == 5
    assert extract_hashtags("Hello #Python #برمجة") == ["Python", "برمجة"]


def test_limits():
    assert validate_content("Hello #Python", "X")["valid"]
    assert not validate_content("A" * 281, "X")["valid"]
    assert not validate_content("A" * 251, "Snapchat")["valid"]
    assert not validate_content("#one #two #three", "Instagram", max_hashtags=2)["valid"]
    assert not validate_content("   ", "Instagram")["valid"]


def test_bad_platform():
    import pytest
    with pytest.raises(ValueError):
        validate_content("hi", "MySpace")
