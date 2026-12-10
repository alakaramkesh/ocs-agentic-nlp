import pytest
from tools.normalizer import OCSNormalizer


# Create a default normalizer instance for tests.
@pytest.fixture
def normalizer() -> OCSNormalizer:
    return OCSNormalizer()


# Check that all spec examples keep raw and normalized forms aligned.
@pytest.mark.parametrize(
    "raw_token,expected",
    [
        ("б҃же", "б҃же"),
        ("г҃мь", "г҃мь"),
        ("гⷬ҇дъ", "гⷬ҇дъ"),
        ("о͑тъ", "о͑тъ"),
        ("ѹ", "ѹ"),
        ("ꙋ", "ꙋ"),
        ("у", "у"),
        ("ѡ", "ѡ"),
        ("о", "о"),
        ("ѧ", "ѧ"),
        ("ꙗ", "ꙗ"),
        ("съмрь͗ти", "съмрь͗ти"),
        ("от[ъ]падъшѧ", "от[ъ]падъшѧ"),
        ("Бо́же", "Бо́же"),
    ],
)
def test_lucy_spec_examples_preserved(normalizer: OCSNormalizer, raw_token: str, expected: str) -> None:
    result = normalizer.normalize_text(raw_token)
    assert result.raw == raw_token
    assert result.normalized == expected


# Check that historical letter variants stay distinct under normalization.
def test_historical_variants_stay_distinct(normalizer: OCSNormalizer) -> None:
    uk_forms = [normalizer.normalize_text(ch).normalized for ch in ("ѹ", "ꙋ", "у")]
    assert len(set(uk_forms)) == 3

    yus_forms = [normalizer.normalize_text(ch).normalized for ch in ("ѧ", "ꙗ")]
    assert len(set(yus_forms)) == 2


# Check that Glagolitic letters and additional combining marks are preserved.
def test_glagolitic_and_extra_combining_marks_preserved(normalizer: OCSNormalizer) -> None:
    sample = "ⰰⰱⰲ a\u0346b\u0311c\u0487d"
    result = normalizer.normalize_text(sample)
    assert result.raw == sample
    assert result.normalized == sample


# Check that whitespace collapsing only modifies the normalized representation.
def test_whitespace_normalized_only_in_processed(normalizer: OCSNormalizer) -> None:
    raw = "  б҃же   нашь\n\tиже  "
    result = normalizer.normalize_text(raw)
    assert result.raw == raw
    assert result.normalized == "б҃же нашь иже"


# Check that invalid UTF-8 bytes raise UnicodeDecodeError.
def test_invalid_utf8_raises(normalizer: OCSNormalizer) -> None:
    with pytest.raises(UnicodeDecodeError):
        normalizer.normalize_text(b"\xff\xfe")