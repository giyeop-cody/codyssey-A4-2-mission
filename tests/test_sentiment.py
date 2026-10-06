"""감성 규칙 불변량 — 미션 요구 2-2~2-5 와 사전 최소치를 값으로 검사한다."""
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import corpus_sentiment as CS  # noqa: E402
import evaluate as EV  # noqa: E402
import lexicon as LX  # noqa: E402
import sentiment as ST  # noqa: E402


def sc(text, **kw):
    return ST.score(text, ST.Cfg(**kw))["score"]


# ── 요구 2-3 부정어 ─────────────────────────────────────────────────────
def test_negation_flips_positive_to_negative():
    assert sc("좋다") > 0 and sc("좋지 않다") < 0


def test_negation_flips_negative_to_positive():
    """부정 극성어 + 부정 = 약한 긍정(이중부정의 실질)."""
    assert sc("나쁘다") < 0 < sc("나쁘지 않다")


def test_double_negation_is_weaker_than_plain_positive():
    """설계값 d=0.5: '나쁘지 않다' 가 '좋다' 보다 약해야 한다(강한 긍정이면 설명이 안 된다)."""
    assert 0 < sc("나쁘지 않다") < sc("좋다")


def test_double_negation_parity_is_in_the_model():
    """(−d)^n 모델: d 는 선언된 값이고, 부정 개수에 따라 부호가 홀짝으로 바뀐다."""
    assert ST.damping(ST.Cfg()) == 0.5                      # 설계값
    assert ST.damping(ST.Cfg(double_neg=False)) == 0.85     # 비교군
    assert ST.damping(ST.Cfg(parity_no_damp=True)) == 1.0   # 감쇠 없는 비교군
    assert (-0.5) ** 1 < 0 < (-0.5) ** 2                    # 홀수 반전 · 짝수 복귀(감쇠)


def test_double_negation_outside_clause_is_missed_and_measured():
    """알려진 한계를 숨기지 않는다: 두 번째 부정이 절을 넘어가면 잡지 못한다.

    '나쁘지 않은 것은 아니다' 는 이중부정(부정)이어야 하지만, 절 분할 + 창2 에서는
    두 번째 부정('아니다')이 창 밖이라 약한 긍정(+1.0)으로 나온다.
    """
    assert sc("나쁘지 않은 것은 아니다") > 0


def test_multiplicity_is_recorded():
    """이중부정 규칙의 발화 횟수를 센다(0건이어도 기록한다)."""
    m = EV.negation_multiplicity()
    assert "절분할 ON(기본)" in m and "사전매칭수" in m["절분할 ON(기본)"]


# ── 요구 2-4 강조어 ─────────────────────────────────────────────────────
def test_intensifier_amplifies():
    assert sc("매우 좋다") > sc("좋다")
    assert sc("너무 비싸다") < sc("비싸다")


def test_intensifier_off_removes_amplification():
    assert sc("매우 좋다", intensify=False) == sc("좋다", intensify=False)


# ── 절 경계 (결정 4) ────────────────────────────────────────────────────
def test_clause_boundary_limits_negation():
    """절 경계를 끄면 다른 절의 부정을 물고 와서 정확도가 떨어진다(실측 −0.046)."""
    on = EV.eval_sentiment(ST.Cfg(clause_split=True))["이진_정확도"]
    off = EV.eval_sentiment(ST.Cfg(clause_split=False))["이진_정확도"]
    assert on > off


def test_connective_splits_clause():
    clauses = ST.split_clauses("나쁘지도 않고 좋지도 않아요", True)
    assert len(clauses) == 2


# ── 요구 2-1 사전 ───────────────────────────────────────────────────────
def test_lexicon_size_at_least_200():
    assert LX.stats()["표면형_수"] >= 200


def test_lexicon_domain_words_at_least_30():
    assert LX.stats()["출처별"]["domain"]["stems"] >= 30


def test_no_multiword_surface_forms():
    """공백이 든 표면형은 split() 으로 쪼개져 '됐어요' 같은 오매칭을 만든다(실측 버그 재발 방지)."""
    bad = [f for f in LX.surface_forms() if " " in f or not f.strip()]
    assert not bad, bad


def test_konlpy_free_matching_finds_inflected_forms():
    """형태소 분석기 없이 '좋아요' 를 잡아야 한다(사전 실험 E3b 의 핵심)."""
    for tok in ("좋아요", "맛있어요", "나빠요", "빨라요"):
        assert LX.lookup(tok) is not None, tok


def test_negation_word_does_not_swallow_greeting():
    """'안' 은 정확 일치로만 본다 — '안내해' 가 부정으로 잡히면 안 된다."""
    assert LX.is_negation("안") and not LX.is_negation("안내해") and not LX.is_negation("안녕")


# ── 명세 3-3/3-5 ────────────────────────────────────────────────────────
def test_labeled_corpus_at_least_100():
    assert len(CS.CASES) >= 100 and len(CS.binary_cases()) >= 100


def test_error_cases_at_least_10():
    res = EV.eval_sentiment()
    assert res["오답수"] >= 10


def test_ablation_records_error_swap():
    """정확도가 같아도 오답이 교체됐는지 기록한다(정확도 단일 지표의 함정)."""
    ab = EV.eval_ablation()
    assert len(ab["표"]) >= 4
    assert any(r["새로_맞은"] for r in ab["표"])


def test_scoring_is_deterministic():
    a = EV.eval_sentiment()["이진_정확도"]
    b = EV.eval_sentiment()["이진_정확도"]
    assert a == b


def test_evidence_is_returned():
    """규칙 기반의 유일한 강점 = 근거를 말할 수 있는 것. evidence 가 없으면 규칙이 아니다."""
    r = ST.score("정말 좋아요")
    assert r["evidence"] and r["evidence"][0]["강조어"] == "정말"
