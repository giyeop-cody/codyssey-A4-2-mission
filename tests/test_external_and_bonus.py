"""2026-12-08: 외부 실제 데이터 평가와 보너스 1/2/3 보강의 회귀 테스트.

외부 원본(청원·NSMC·KNU)은 커밋하지 않는다. 캐시(data/external/)가 있을 때만 재계산 일치를 확인하고,
없으면 커밋된 결과 JSON 의 구조·불변량만 확인한다(네트워크 없이도 통과해야 하므로 skip 하지 않는다).
"""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import extractors as EX  # noqa: E402
import masking as MK  # noqa: E402
import aspect as AS  # noqa: E402
import external_data as XD  # noqa: E402

REPORT = json.loads((ROOT / "reports" / "external.json").read_text(encoding="utf-8"))


# ── 금액 규칙 개선(외부 dev 세트에서 관측) ─────────────────────────────
@pytest.mark.parametrize("text,gold", [
    ("1조원 이상", [1_000_000_000_000]),
    ("약 1조 4286억원.", [1_428_600_000_000]),
    ("천만원 내외 최대 3천만원", [10_000_000, 30_000_000]),
    ("시급 만원을 줘도", [10_000]),
    ("불만원인 분석", []),
    ("몇만원", []),
    ("만원권 지폐", []),
])
def test_money_jo_unit_and_bare_units(text, gold):
    assert EX.extract_by_type(text)["money"] == gold


# ── 보너스 1: 마스킹 유효성 검증 ─────────────────────────────────────
def test_card_requires_luhn_and_word_boundary():
    assert MK.luhn_ok("4111111111111111") and not MK.luhn_ok("1234567890123456")
    masked, hits = MK.mask_pii("카드 4111-1111-1111-1111 / 1234-5678-9012-3456")
    assert "4111-****-****-1111" in masked and "1234-5678-9012-3456" in masked
    # 실제 청원 URL 안의 16자리(우연히 Luhn 통과)는 카드가 아니다.
    url = "http://www.yonhapnews.co.kr/bulletin/2017/09/11/0200000000AKR20170911148100001.HTML"
    assert not [h for h in MK.mask_pii(url)[1] if h["type"] == "card"]


def test_rrn_requires_real_birth_date_and_reports_checksum():
    masked, hits = MK.mask_pii("900101-1234567 / 991332-1234567 / 9001011234568")
    assert masked.count("******") == 2 and "991332-1234567" in masked
    assert [h["검증"]["체크섬"] for h in hits] == ["불일치(2020-10 이후 번호일 수 있음)", "일치"]


@pytest.mark.parametrize("text,kept", [
    ("주소: 서울시 마포구 연남로 3길 41 302호(연남동) 작성일", "서울시 마포구 ***"),
    ("주소: 창원시 의창구 북면 마산리 1317 서기조", "창원시 의창구 북면 ***"),
    ("경기도 의정부시 호원동 456-5 로 반품", "경기도 의정부시 ***"),
])
def test_address_keeps_region_and_masks_detail(text, kept):
    assert kept in MK.mask_pii(text)[0]


def test_masked_contacts_do_not_extract_again():
    masked, _ = MK.mask_pii("연락처 010-1234-5678, 이메일 hong@naver.com")
    again = EX.extract_by_type(masked)
    assert again["phone"] == [] and again["email"] == []


# ── 보너스 3: Aspect ─────────────────────────────────────────────────
@pytest.mark.parametrize("text,gold", [
    ("음식은 맛있는데 가격이 비싸요", {"음식": 1, "가격": -1}),
    ("배송은 빠른데 상품이 파손되어 왔어요", {"품질": -1}),   # '빠른' 미등록 → 배송은 극성 없음(알려진 한계)
    # 2026-12-08 2차: '했지만' 꼬리 추가 후 서비스(+)도 잡는다(이전에는 놓친 알려진 한계).
    ("직원들은 친절했지만 음식이 식어서 나왔어요", {"서비스": 1, "음식": -1}),
])
def test_aspect_examples(text, gold):
    pred = {r["aspect"]: r["라벨"] for r in AS.aspect_sentiment(text) if r["라벨"]}
    assert pred == gold


def test_aspect_report_has_three_gold_sets():
    rep = json.loads((ROOT / "reports" / "aspect.json").read_text(encoding="utf-8"))
    sets = rep["평가(자체 사전)"]
    assert set(sets) == {"customer", "movie", "movie_holdout"}
    assert all(sets[k]["문장수"] == 40 for k in sets)


# ── 외부 평가 결과 JSON 의 불변량 ────────────────────────────────────
def test_external_report_structure_and_claims():
    h = REPORT["추출_holdout2(최종 독립)"]
    assert h["문장수"] == 100 and h["세트"] == "holdout2"
    assert h["전체"]["TP"] + h["전체"]["FN"] == sum(h["gold_출현수"].values())
    sizes = [r["학습데이터"] for r in REPORT["보너스2_규칙vsTFIDF"]["TF-IDF+LR"]]
    assert {10, 100, 1000} <= set(sizes)
    assert REPORT["보너스1_마스킹_실데이터"]["마스킹_후_다시_추출된_연락처(누출)"] == 0
    n = REPORT["감성_NSMC"]["test"]
    # 외부 감성은 자체 데이터(0.89)보다 훨씬 낮다는 관측을 숨기지 않는다.
    assert n["자체(205어휘)"]["Accuracy"] < 0.5


def test_no_raw_contacts_committed():
    """외부 gold/결과에 실제 연락처 원문이 들어가지 않는다(해시만)."""
    email = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
    phone = re.compile(r"(?<![\w/=.])01[016789][-.\s]?\d{3,4}[-.\s]?\d{4}(?!\d)")  # URL 안 숫자열 제외
    for p in list((ROOT / "annotations").glob("external_*.json")) + [ROOT / "reports" / "external.json"]:
        text = p.read_text(encoding="utf-8")
        assert not email.search(text), p
        assert not phone.search(text), p


@pytest.mark.skipif(not XD.available("petitions_2017-12"), reason="외부 캐시 없음: 구조 검사만 수행")
def test_external_holdout_recomputes_identically():
    import external_eval as XE
    assert XE.eval_external_extraction("holdout2") == REPORT["추출_holdout2(최종 독립)"]
    assert XE.eval_external_extraction("holdout") == REPORT["추출_holdout(1차, 수정에 사용 → 독립 아님)"]


# ── 2026-12-08 2차: 한계 해결 회귀 ──────────────────────────────────
@pytest.mark.parametrize("text,kind,gold", [
    ("TEL : 02)123-4567 E-Mail", "phone", ["02-123-4567"]),      # holdout H016 형태
    ("문의 (031)123-4567", "phone", ["031-123-4567"]),
    ("(1)234-5678", "phone", []),
    ("오늘17.11.15일 오후", "date", ["2017-11-15"]),              # holdout H064 형태
    ("17.11.15 결과", "date", []),                               # '일' 없는 2자리 연도는 여전히 범위 밖
    ("24-03-15", "date", []),
    ("만원 버스 타고 출근", "money", []),
    ("시급 만원을 줘도", "money", [10_000]),
])
def test_second_round_extraction_fixes(text, kind, gold):
    assert EX.extract_by_type(text)[kind] == gold


@pytest.mark.parametrize("text,masked_has,raw_gone", [
    ("호원1동 119-247 제이 아트빌 101동301호 라고", "***", "101동301호"),
    ("서울 중구 을지로3가 12-3", "서울 중구 ***", "12-3"),
])
def test_address_unit_and_ga_jibun(text, masked_has, raw_gone):
    masked = MK.mask_pii(text)[0]
    assert masked_has in masked and raw_gone not in masked


@pytest.mark.parametrize("text", ["공군본부가 1989년 7월", "지하철 2호선 3동 출구", "원전 3호기"])
def test_address_false_positives_rejected(text):
    assert MK.mask_pii(text)[1] == []


def test_past_tense_connective_tails():
    import lexicon as LX
    for w in ("친절했지만", "만족했지만", "불편했지만", "좋았는데", "실망입니다"):
        assert LX.lookup(w) is not None, w


def test_second_round_report_claims():
    shop = REPORT["감성_쇼핑리뷰(고객 도메인)"]
    assert shop["test_표본"] == 2000
    own, best = shop["test"]["자체(205어휘)"], shop["test"]["자체+고객리뷰확장69+KNU"]
    assert best["Accuracy"] > own["Accuracy"] and best["커버리지(비중립 예측)"] > own["커버리지(비중립 예측)"]
    sizes = [r["학습데이터"] for r in REPORT["보너스2_규칙vsTFIDF_쇼핑"]["TF-IDF+LR"]]
    assert {10, 100, 1000} <= set(sizes)
    k = REPORT["감성_주석자_일치도"]
    assert k["문장수"] == 120 and k["일치"] + len(k["불일치"]) == 120 and 0 < k["Cohen_kappa"] <= 1
    assert REPORT["보너스1_마스킹_실데이터"]["PII_아닌데_가린_것"] == []
    import lexicon_movie as LM
    assert len(LM.MOVIE_DOMAIN) == 65 and len(LM.CUSTOMER_REVIEW) == 69
