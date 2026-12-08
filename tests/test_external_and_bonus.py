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
    h = REPORT["추출_holdout5(최종 독립)"]
    assert h["문장수"] == 100 and h["세트"] == "holdout5"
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


@pytest.mark.skipif(not all(XD.available(f"petitions_{m}") for m in ("2017-11", "2017-12", "2018-01", "2018-02", "2018-03")),
                    reason="외부 캐시 없음: 구조 검사만 수행")
def test_external_holdout_recomputes_identically():
    import external_eval as XE
    assert XE.eval_external_extraction("holdout5") == REPORT["추출_holdout5(최종 독립)"]
    assert XE.eval_external_extraction("holdout4") == REPORT["추출_holdout4(4차 독립, 5차 수정에 사용 → 독립 아님)"]
    assert XE.eval_external_extraction("holdout3") == REPORT["추출_holdout3(3차 독립, 4차 수정에 사용 → 독립 아님)"]
    assert XE.eval_external_extraction("holdout2") == REPORT["추출_holdout2(2차 독립, 3차 수정에 사용 → 독립 아님)"]
    assert XE.eval_external_extraction("holdout") == REPORT["추출_holdout(1차, 수정에 사용 → 독립 아님)"]


def test_final_holdout_is_the_frozen_first_evaluation():
    """최종 holdout5: 보고서 수치 = 주석 파일에 기록한 1회 평가(first_eval). 규칙을 바꾸면 이 테스트가 깨진다."""
    ann = lambda n: json.loads((ROOT / "annotations" / f"external_extraction_{n}.json").read_text(encoding="utf-8"))
    assert REPORT["추출_holdout5(최종 독립)"]["전체"] == ann("holdout5")["first_eval"]["전체"]
    assert ann("holdout4")["first_eval"]["전체"]["F1"] == 0.974 and "독립 아님" in ann("holdout4")["status"]
    assert ann("holdout3")["first_eval"]["전체"]["F1"] == 0.9193 and "독립 아님" in ann("holdout3")["status"]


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
    # holdout4 에서 처음 드러난 오탐 1건(S040: URL 안 15자리 ID 가 Luhn 통과 → 카드로 가림)은 마지막 세트라 고치지 않고 공개한다.
    assert REPORT["보너스1_마스킹_실데이터"]["PII_아닌데_가린_것"] == [{"id": "S040", "잘못 가린 유형": ["card"]}]
    import lexicon_movie as LM
    assert len(LM.MOVIE_DOMAIN) == 65 and len(LM.CUSTOMER_REVIEW) == 69


# ── 2026-12-08 3차: holdout2·holdout3 실패 수정 회귀, 불만 표지, 혼합 모델, 사람 주석 키트 ─────────
@pytest.mark.parametrize("text,kind,gold", [
    ("30~40만원", "money", [300000, 400000]),                       # holdout2 Q067
    ("6 ~ 7 억원", "money", [600000000, 700000000]),                # holdout2 Q077
    ("168억여원", "money", [16800000000]),                          # holdout2 Q075
    ("월 4~5000원 기본 3~7000원", "money", [4000, 5000, 3000, 7000]),  # holdout3 R079(4원·3원 오탐 수정)
    ("세대당 5,500 ~6,500원", "money", [5500, 6500]),               # holdout3 R079
    ("가격 5 ~ 10,000원", "money", [10000]),                        # 모호한 범위는 추측하지 않음
    ("2017~2018년 10,000원", "money", [10000]),                     # 연도 범위는 금액 아님
    ("월30여만원, 식대제외", "money", [300000]),                       # holdout3 R072
    ("천 원짜리 복권", "money", [1000]),                              # holdout3 R069
    ("십만팔백십오원(₩100815원.", "money", [100815, 100815]),          # holdout3 R019
    ("구천구백원", "money", [9900]),
    ("사원 구원 일원 조원 만원 버스", "money", []),                    # 한글 수사 오탐 방지
    ("(’17.11.15.)하기 전(’17.10.13.)부터", "date", ["2017-11-15", "2017-10-13"]),  # holdout3 R050
    ("’98.3.1 사건", "date", ["1998-03-01"]),
    ("저홈페이지(www.경제살리기.kr)에", "url", ["www.경제살리기.kr"]),   # holdout3 R017
    ("www.naver.com에서 검색", "url", ["www.naver.com"]),
])
def test_third_round_extraction_fixes(text, kind, gold):
    assert EX.extract_by_type(text)[kind] == gold


def test_annoyance_cue_flips_to_negative_with_evidence():
    import sentiment as ST
    assert ST.score("배송 빠르네요 ㅡㅡ")["label"] == -1
    assert "불만·반어 표지 'ㅡㅡ'" in ST.explain("배송 빠르네요 ㅡㅡ")
    assert ST.score("배송 빠르네요 ㅡㅡ", ST.Cfg(annoyance_cue=False))["label"] == 1
    assert ST.score("최고예요 ㅋㅋ")["label"] == 1          # 'ㅋㅋ'는 dev 에서 악화 → 불채택


def test_annoyance_cue_was_chosen_on_dev():
    r = REPORT["불만반어표지_dev채택"]
    for dev in ("NSMC dev", "쇼핑 dev"):
        assert r[dev]["표지 켬(채택)"]["Accuracy"] > r[dev]["표지 끔"]["Accuracy"]


def test_hybrid_uses_rule_first_then_statistics():
    from hybrid import HybridSentiment
    m = HybridSentiment().fit(["정말 좋아요", "최고예요 만족", "별로예요 실망", "최악 환불"], [1, 1, 0, 0])
    assert m.predict_one("정말 좋아요")["source"] == "규칙"
    neutral = m.predict_one("택배 상자")
    assert neutral["source"] == "통계" and neutral["label"] in (1, -1)
    assert [p["source"] for p in m.predict(["정말 좋아요", "택배 상자"])] == ["규칙", "통계"]


def test_hybrid_report_claims():
    """혼합은 학습 100개에서 TF-IDF 단독보다 낫고, 학습 1000개 쇼핑에서는 TF-IDF 단독이 앞선다(그대로 공개)."""
    for key in ("혼합_규칙+TFIDF_쇼핑", "혼합_규칙+TFIDF_NSMC"):
        small = REPORT[key]["학습크기별"][0]
        assert small["학습데이터"] == 100
        assert small["혼합(규칙→TF-IDF)"]["Accuracy_평균"] > small["TF-IDF 단독"]["Accuracy_평균"] + 0.05
    big = REPORT["혼합_규칙+TFIDF_쇼핑"]["학습크기별"][1]
    assert big["TF-IDF 단독"]["Accuracy_평균"] > big["혼합(규칙→TF-IDF)"]["Accuracy_평균"]


def test_human_annotation_kit_roundtrip(tmp_path):
    """빈 시트 생성 → (1차 라벨, 2차 라벨)로 채움 → κ 가 보고서의 0.9713 을 재현."""
    import csv
    import importlib.util
    import corpus_sentiment as CS
    spec = importlib.util.spec_from_file_location("kit", ROOT / "scripts" / "human_annotation_kit.py")
    kit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kit)
    blank = kit.make(tmp_path / "blank.csv")
    assert blank.read_text(encoding="utf-8-sig") == (ROOT / "annotations" / "human_kit" / "sentiment_120_blank.csv").read_text(encoding="utf-8-sig")
    first = {c["id"]: c["label"] for c in CS.CASES}
    second = json.loads((ROOT / "annotations" / "sentiment_second_annotator.json").read_text(encoding="utf-8"))["라벨"]
    for name, labels in (("a.csv", first), ("b.csv", second)):
        rows = list(csv.reader(open(blank, encoding="utf-8-sig")))
        with open(tmp_path / name, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(rows[0])
            for r in rows[1:]:
                w.writerow([r[0], r[1], str(labels[r[0]]), ""])
    out = kit.kappa(tmp_path / "a.csv", tmp_path / "b.csv")
    assert out["사람A_vs_사람B"]["Cohen_kappa"] == REPORT["감성_주석자_일치도"]["Cohen_kappa"]
    assert len(out["불일치(A≠B)"]) == 2


# ── 2026-12-08 4차: holdout4 실패 수정 회귀, 사용자 검토 기록 ─────────
@pytest.mark.parametrize("text,kind,gold", [
    ("제이메일kjh8956561@gmail.com 부탁", "email", ["kjh8956561@gmail.com"]),   # holdout4 S007
    ("문의 홍길동@example.com", "email", ["홍길동@example.com"]),               # 국제화 로컬파트는 유지
    (") Feb 5 2018 김", "date", ["2018-02-05"]),                               # holdout4 S029
    ("Sept. 3, 2017", "date", ["2017-09-03"]),
    ("Janet 5 2018", "date", []),
    ("독립 선언서에 서명한 1776년 7월 4일을", "date", ["1776-07-04"]),            # holdout4 S061
    ("버전 1776.7.4 배포", "date", []),                                         # 숫자 구분자는 1900~2100 유지
    ("기한 15 March 2024", "date", []),                                         # 일-월-연은 여전히 범위 밖
])
def test_fourth_round_extraction_fixes(text, kind, gold):
    assert EX.extract_by_type(text)[kind] == gold


def test_user_review_is_recorded_honestly():
    r = REPORT["감성_정답_사용자검토"]
    assert r["검토한_라벨이_현재_정답과_같음"] is True
    assert r["kappa"] is None and "맹검 아님" in r["방식"]
