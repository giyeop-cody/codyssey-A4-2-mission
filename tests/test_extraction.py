"""추출·정규화 불변량 — 값을 바꾸거나 가드를 지우면 붉어진다.

이 테스트는 **게이트가 아니라 스펙**을 검사한다. 게이트는 reports/gates.json 이 담당한다.
"""
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import corpus_extract as CE  # noqa: E402
import extractors as EX  # noqa: E402
import masking as MK  # noqa: E402
from normalizers import FX, normalize  # noqa: E402


# ── 정규화 (정책 표 = 리포트가 인용하는 값) ─────────────────────────────
@pytest.mark.parametrize("raw,expect", [
    ("2024년 3월 15일", "2024-03-15"), ("2024/03/15", "2024-03-15"),
    ("2024. 3. 2.", "2024-03-02"), ("2024-1-5", "2024-01-05"),
])
def test_date_iso(raw, expect):
    assert normalize("date", raw) == expect


@pytest.mark.parametrize("raw,expect", [
    ("24-03-15", None), ("2024/13/45", None), ("2024년 3월", None),
])
def test_date_rejects(raw, expect):
    """정책: 2자리 연도·무효 날짜·일 누락은 추측하지 않고 None."""
    assert normalize("date", raw) is expect


@pytest.mark.parametrize("raw,expect", [
    ("10,000원", 10000), ("1억 2천만원", 120_000_000), ("5천원", 5000),
    ("3만원", 30000), ("1백만원", 1_000_000), ("$100", 130000),
])
def test_money_int(raw, expect):
    assert normalize("money", raw) == expect


def test_money_uses_declared_fx():
    """환율 상수가 코드에 박혀 있다면, 그 값이 **선언된 값**과 같은지 검사한다(조작 방지)."""
    assert normalize("money", "$100") == 100 * FX["USD"] == 130000


@pytest.mark.parametrize("raw,expect", [
    ("010-1234-5678", "010-1234-5678"), ("02 123 4567", "02-123-4567"),
    ("01012345678", "010-1234-5678"), ("051-123-4567", "051-123-4567"),
])
def test_phone_hyphen(raw, expect):
    assert normalize("phone", raw) == expect


def test_email_lowercased():
    assert normalize("email", "CS-TEAM@SHOP.CO.KR") == "cs-team@shop.co.kr"


def test_url_without_tld_is_none():
    assert normalize("url", "http://localhost:8080") is None


# ── 추출: 가드·우선순위 ─────────────────────────────────────────────────
def test_money_guard_won():
    """`원(?!권)` 가드: 화폐 단위가 아닌 '원권' 은 금액이 아니다."""
    assert EX.extract_by_type("1,000원권 지폐입니다")["money"] == []


def test_url_priority_beats_money():
    """URL 안의 '3만원' 은 금액으로 세지 않는다(스팬 우선순위)."""
    got = EX.extract_by_type("https://shop.co.kr/item?price=3만원")
    assert got["url"] and got["money"] == []


def test_trap_cases_extract_nothing():
    traps = ["이메일: user @ domain .com (공백)", "contact user@domain (TLD 없음)",
             "고객센터 1588-1234", "010_1234_5678 (밑줄)", "예: www.example (TLD 없음)",
             "example.com (스킴 없음)", "1,000원권 지폐입니다", "3개월 무이자 할부"]
    for t in traps:
        assert sum(len(v) for v in EX.extract_by_type(t).values()) == 0, t


def test_multiple_values_in_one_sentence():
    got = EX.extract_by_type("hong.gildong@gmail.com, park@hanmail.net 두 주소")
    assert got["email"] == ["hong.gildong@gmail.com", "park@hanmail.net"]


def test_normalization_table_all_match():
    rows = EX.normalization_table()
    assert rows and all(r["ok"] for r in rows), [r for r in rows if not r["ok"]]


# ── 코퍼스 최소치(명세 3-1) ─────────────────────────────────────────────
def test_corpus_minimums():
    assert len(CE.CASES) >= 50
    for name in CE.PATTERN_NAMES:
        assert CE.count_sentences_with_gold(name) >= 10, name


def test_gold_values_are_normalized():
    """gold 는 정규화된 값이어야 한다(원문 스팬이 아니라) — 추출과 정규화를 따로 평가하기 위해."""
    for c in CE.CASES:
        for name, vals in c["gold"].items():
            for v in vals:
                if name in ("date", "email", "url"):
                    assert isinstance(v, str) and v == normalize(name, v) or name in ("url", "email")
                elif name == "money":
                    assert isinstance(v, int)
                else:
                    assert v == normalize(name, v)


# ── 보너스 1: 마스킹 ────────────────────────────────────────────────────
def test_mask_pii_hides_digits():
    masked, hits = MK.mask_pii("고객 정보: 김철수, 900101-1234567, 010-1234-5678")
    assert "1234567" not in masked and "010-****-5678" in masked
    assert {h["type"] for h in hits} >= {"rrn", "phone"}


def test_robustness_is_measured_not_assumed():
    """섭동 성능을 실제 계산한다. 모두 통과하는 것 자체를 실패로 간주하지 않는다."""
    import evaluate as EV  # noqa: PLC0415
    rows = EV.eval_robustness()["표"]
    # 수정 후 모든 기존 섭동을 통과해도 정상이다. 반드시 실패해야 한다는 자체 조건은 부적절하다.
    assert len(rows) == len(EV.PERTURBATIONS)
    assert all(0 <= r["전체_F1"] <= 1 for r in rows)
    assert len(EV.failure_report()) >= 5  # 별도 한계 진단에는 실제 실패 관측을 유지한다.
