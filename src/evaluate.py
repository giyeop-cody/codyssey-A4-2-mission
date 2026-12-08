"""평가 — 추출 P·R / 정규화 / 강건성 / 감성 / Ablation / 규칙 vs 통계.

원칙(학습기록 03 '공통 규칙' 3건)
1. 규칙은 **P/R 중 무엇을 팔았는지**와 함께 보고한다(정확도 단일 지표 금지).
2. 숫자만 있으면 분석이 안 된다 → FP/FN·오분류는 **원문 + 태그**로 남긴다.
3. Ablation 은 (점수, 오답 집합) 을 함께 낸다. 정확도가 그대로여도 오답이 교체됐을 수 있다.
"""
from __future__ import annotations

import json
import pathlib

import re
from collections import Counter

import numpy as np

import corpus_extract as CE
import corpus_sentiment as CS
import extractors as EX
import lexicon as LX
import sentiment as ST
from masking import mask_pii
from patterns import PRIORITY as PATTERN_NAMES
from validation_cases import VARIANTS, LIMITATION_CASES

SEED = 42


# ── 1. 정보추출 P/R ─────────────────────────────────────────────────────
def _pr(tp: int, fp: int, fn: int):
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 4), round(r, 4), round(f1, 4)


def eval_extraction(cases=None, transform=None):
    """패턴별 P/R/F1 + FP/FN 원문 목록. transform 이 있으면 섭동 코퍼스로 평가."""
    cases = cases if cases is not None else CE.CASES
    out = {"패턴별": {}, "FP": [], "FN": [], "문장수": len(cases)}
    for name in PATTERN_NAMES:
        tp = fp = fn = 0
        for c in cases:
            text = transform(c["text"]) if transform else c["text"]
            got = EX.extract_by_type(text)[name]
            gold = CE.gold_of(c, name)
            # 각 출현을 한 번만 맞춘다. membership만 쓰면 중복 예측이 모두 TP가 된다.
            predicted, expected = Counter(got), Counter(gold)
            tp += sum((predicted & expected).values())
            for v, count in (predicted - expected).items():
                fp += count
                out["FP"].extend({"pattern": name, "id": c["id"], "text": text,
                                  "추출": v, "gold": gold} for _ in range(count))
            for v, count in (expected - predicted).items():
                fn += count
                out["FN"].extend({"pattern": name, "id": c["id"], "text": text,
                                  "gold": v, "추출": got} for _ in range(count))
        p, r, f1 = _pr(tp, fp, fn)
        out["패턴별"][name] = {"P": p, "R": r, "F1": f1, "TP": tp, "FP": fp, "FN": fn,
                               "정답문장수": sum(bool(CE.gold_of(c, name)) for c in cases)}
    allp = [out["패턴별"][n] for n in PATTERN_NAMES]
    tp = sum(x["TP"] for x in allp); fp = sum(x["FP"] for x in allp); fn = sum(x["FN"] for x in allp)
    out["전체"] = dict(zip(("P", "R", "F1"), _pr(tp, fp, fn))) | {"TP": tp, "FP": fp, "FN": fn}
    return out


# ── 2. 강건성(섭동) — 규칙이 얼마나 쉽게 깨지는지 잰다 ─────────────────
# 코퍼스와 규칙을 함께 만들었으므로 원본 P/R=1.000 은 '당연한 결과'다.
# **형식을 조금만 비틀었을 때의 하락폭**이 이 규칙의 실제 취약성을 말해준다.
PERTURBATIONS = {
    "URL 스킴 대문자": lambda t: re.sub(r"https?://", lambda m: m.group().upper(), t),
    "전화번호 구분자에 공백": lambda t: re.sub(r"(\d)-(\d)", r"\1 - \2", t),
    "금액 단위 앞 공백": lambda t: re.sub(r"(\d)(원)", r"\1 \2", t),
    "날짜 한글 표기 공백 제거": lambda t: re.sub(r"년\s+", "년", t),
    "이메일 대문자": lambda t: re.sub(r"[A-Za-z0-9._%+-]+@", lambda m: m.group().upper(), t),
    "문장 끝 마침표 추가": lambda t: t.rstrip() + ".",
    "첫 공백 → 줄바꿈": lambda t: t.replace(" ", "\n", 1),
}


def eval_robustness():
    base = eval_extraction()
    rows = []
    for label, fn in PERTURBATIONS.items():
        res = eval_extraction(transform=fn)
        rows.append({
            "섭동": label,
            "전체_P": res["전체"]["P"], "전체_R": res["전체"]["R"], "전체_F1": res["전체"]["F1"],
            "TP": res["전체"]["TP"], "FP": res["전체"]["FP"], "FN": res["전체"]["FN"],
            "F1_변화": round(res["전체"]["F1"] - base["전체"]["F1"], 4),
        })
    return {"기준": base["전체"], "표": rows}


# ── 3. 감성 평가 ────────────────────────────────────────────────────────
def _f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def eval_sentiment(cfg: ST.Cfg | None = None):
    """이진(긍/부) 정확도·F1 + 3-class(중립 포함) 정확도 + 오분류 목록."""
    cfg = cfg or ST.Cfg()
    bin_cases = CS.binary_cases()
    preds = {c["id"]: ST.score(c["text"], cfg)["label"] for c in CS.CASES}
    corr = sum(1 for c in bin_cases if preds[c["id"]] == c["label"])
    acc = corr / len(bin_cases)

    # macro-F1 (긍정/부정 각각 one-vs-rest, 중립 예측은 실제 정답 클래스의 FN으로 센다; 중립 클래스 자체는 이 평균에서 제외)
    f1s = {}
    for cls in (1, -1):
        tp = sum(1 for c in bin_cases if c["label"] == cls and preds[c["id"]] == cls)
        fp = sum(1 for c in bin_cases if c["label"] != cls and preds[c["id"]] == cls)
        fn = sum(1 for c in bin_cases if c["label"] == cls and preds[c["id"]] != cls)
        f1s["긍정" if cls == 1 else "부정"] = round(_f1(tp, fp, fn), 4)
    macro = round(sum(f1s.values()) / 2, 4)

    confusion = {str(g): {str(p): 0 for p in (-1, 0, 1)} for g in (-1, 0, 1)}
    for c in CS.CASES:
        confusion[str(c["label"])][str(preds[c["id"]])] += 1
    f1three = []
    for cls in (-1, 0, 1):
        tp3 = sum(c["label"] == cls and preds[c["id"]] == cls for c in CS.CASES)
        fp3 = sum(c["label"] != cls and preds[c["id"]] == cls for c in CS.CASES)
        fn3 = sum(c["label"] == cls and preds[c["id"]] != cls for c in CS.CASES)
        f1three.append(_f1(tp3, fp3, fn3))
    abstentions = sum(preds[c["id"]] == 0 for c in bin_cases)
    acc3 = sum(1 for c in CS.CASES if preds[c["id"]] == c["label"]) / len(CS.CASES)
    errors = [{"id": c["id"], "tag": c["tag"], "text": c["text"], "정답": c["label"],
               "예측": preds[c["id"]], "점수": ST.score(c["text"], cfg)["score"],
               "근거": ST.explain(c["text"], cfg)}
              for c in bin_cases if preds[c["id"]] != c["label"]]
    return {"이진_정확도": round(acc, 4), "macro_F1": macro, "클래스별_F1": f1s,
            "3class_정확도": round(acc3, 4), "이진_n": len(bin_cases), "전체_n": len(CS.CASES),
            "오답수": len(errors), "오분류": errors, "예측": preds,
            "이진_중립예측수": abstentions,
            "이진_예측커버리지": round(1 - abstentions / len(bin_cases), 4),
            "macro_F1_3class": round(sum(f1three) / 3, 4), "혼동행렬_3class": confusion,
            "F1_정책": "이진 gold의 긍/부 one-vs-rest F1 평균(labels=-1,+1). 중립 예측은 해당 gold 클래스 FN; Accuracy에서는 오답. 3class F1은 별도."}


# 오분류 원인 태그(사람이 분류하되, 기준을 코드에 고정해 재현 가능하게)
ERROR_TAGS = {
    "S043": "커버리지", "S046": "커버리지", "S048": "커버리지", "S069": "커버리지",
    "S119": "커버리지", "S062": "부정범위", "S093": "중립경계(상쇄)", "S095": "중립경계(상쇄)",
    "S099": "Aspect", "S100": "중립경계(상쇄)", "S101": "Aspect", "S102": "중립경계(상쇄)",
}


def misclassification_report(res):
    """오분류 10건 이상 + 원인 태그 빈도."""
    rows = []
    for e in res["오분류"]:
        rows.append({**e, "원인": ERROR_TAGS.get(e["id"], "미분류")})
    freq = dict(Counter(r["원인"] for r in rows))
    return {"표": rows, "원인별": freq, "건수": len(rows)}


# ── 4. Ablation — 규칙을 하나씩 켜고, 오답 집합까지 비교 ───────────────
ABLATIONS = {
    "A0 사전만": dict(negate=False, intensify=False, double_neg=False),
    "A1 +부정어(d=0.85)": dict(negate=True, intensify=False, double_neg=False),
    "A2 +부정어(d=0.85)+강조어": dict(negate=True, intensify=True, double_neg=False),
    "A3 +부정어 설계값(d=0.5)+강조어": dict(negate=True, intensify=True, double_neg=True),
    "A4 감쇠 없는 홀짝 반전(비교군)": dict(negate=True, intensify=True, double_neg=True,
                                          parity_no_damp=True),
    "A5 절 경계 끔(A3 과 대조)": dict(negate=True, intensify=True, double_neg=True,
                                      clause_split=False),
}


def eval_ablation():
    out, prev_wrong = [], None
    base = None
    for name, kw in ABLATIONS.items():
        cfg = ST.Cfg(**kw)
        res = eval_sentiment(cfg)
        wrong = {e["id"] for e in res["오분류"]}
        # 주의: 집합 차의 방향을 헷갈리기 쉽다.
        #   wrong - prev_wrong = 이번 설정에서 **새로 틀린** 것
        #   prev_wrong - wrong = 이전 설정이 틀렸는데 이번에 **새로 맞은** 것
        row = {"설정": name, "정확도": res["이진_정확도"], "macro_F1": res["macro_F1"],
               "오답수": len(wrong),
               "새로_맞은": sorted(prev_wrong - wrong) if prev_wrong is not None else [],
               "새로_틀린": sorted(wrong - prev_wrong) if prev_wrong is not None else []}
        if base is None:
            base = res
        out.append(row)
        prev_wrong = wrong
    return {"표": out, "기준_설정": "A0 사전만", "오답_교체_있음": any(r["새로_맞은"] or r["새로_틀린"] for r in out)}


def negation_multiplicity():
    """부정 2개 이상(이중부정 규칙)이 실제로 몇 번 발화하는지 센다.

    기본 설정(절 분할 ON)에서는 두 번째 부정이 '다른 절' 로 갈라져 **한 번도 발화하지 않을** 수 있다.
    그 사실을 측정해 남긴다 — 규칙을 넣었다고 문서에 쓰는 것과, 발화 횟수를 세는 것은 다른 일이다.
    """
    out = {}
    for label, kw in (("절분할 ON(기본)", {}),
                      ("절분할 OFF", dict(clause_split=False)),
                      ("절분할 OFF + 창5", dict(clause_split=False, window=5))):
        cfg = ST.Cfg(**kw)
        total = neg2 = 0
        for case in CS.CASES:
            for e in ST.score(case["text"], cfg)["evidence"]:
                total += 1
                if e["부정수"] >= 2:
                    neg2 += 1
        out[label] = {"사전매칭수": total, "부정2개이상": neg2}
    return out


def sweep_window(values=(1, 2, 3, 5)):
    """'부정어 탐색 창 3토큰' 의 근거를 잰다(학습기록 05 '남은 질문')."""
    rows = []
    for w in values:
        cfg = ST.Cfg(window=w)
        res = eval_sentiment(cfg)
        rows.append({"창": w, "정확도": res["이진_정확도"], "macro_F1": res["macro_F1"],
                     "오답수": res["오답수"]})
    return rows


def sweep_threshold(values=(0.0, 0.25, 0.5, 1.0, 1.5, 2.0)):
    """'중립 임계값 0.5 는 무엇의 0.5 인가' — 같은 108건에서 τ 를 스윕한다.

    ⚠️ 탐색적: 임계값을 이 데이터로 고르면 **같은 데이터에 과적합**한다.
    홀드아웃이 없으므로 '최적 τ' 를 성능으로 주장하지 않고, 임계값 민감도만 보고한다.
    """
    rows = []
    for t in values:
        cfg = ST.Cfg(neutral=t)
        res = eval_sentiment(cfg)
        rows.append({"임계값": t, "정확도": res["이진_정확도"], "macro_F1": res["macro_F1"],
                     "3class_정확도": res["3class_정확도"], "전체_n": res["전체_n"], "중립예측수": sum(
                         1 for v in res["예측"].values() if v == 0)})
    return rows


# ── 5. 보너스 2: 규칙 vs 통계 (데이터량별 learning curve) ──────────────
def _vec_grid(X, y, cv):
    """벡터라이저 후보 4종의 탐색적 CV. 최종 기본 모델은 별도로 고정한다."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline

    cands = {
        "char_wb(1,3)": dict(analyzer="char_wb", ngram_range=(1, 3)),
        "char_wb(2,4)": dict(analyzer="char_wb", ngram_range=(2, 4)),
        "word(1,1)": dict(analyzer="word", token_pattern=r"[가-힣]+"),
        "word(1,2)": dict(analyzer="word", token_pattern=r"[가-힣]+", ngram_range=(1, 2)),
    }
    rows = []
    for name, kw in cands.items():
        pipe = make_pipeline(TfidfVectorizer(min_df=1, **kw),
                             LogisticRegression(max_iter=2000, random_state=SEED))
        sc = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
        rows.append({"후보": name, "CV_acc": round(float(sc.mean()), 4),
                     "CV_std": round(float(sc.std()), 4)})
    return rows


def rule_vs_statistical(train_sizes=(0.3, 0.5, 0.7, 1.0), folds=5, repeats=4):
    """TF-IDF + 로지스틱 회귀의 학습곡선 vs 규칙(상수).

    사전 실험(E5)의 실패(합성 템플릿 → 통계 acc 1.000 → 비교 무효)를 반복하지 않는 조건
    - 코퍼스가 **어휘가 겹치는 직접 작성 문장**이어야 비교가 성립한다(이 코퍼스는 충족).
    - 표본 108건 → 분산이 크다. **반복 층화 CV(5-fold × 4회)** 와 표준편차를 함께 보고한다.
    - 후보 CV는 탐색 자료다. 최종 기본 모델은 char_wb(1,3)으로 고정한다.
    - 학습곡선은 정렬된 코퍼스의 접두부를 쓰지 않도록 shuffle=True와 고정 시드를 함께 지정한다.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import RepeatedStratifiedKFold, learning_curve
    from sklearn.pipeline import make_pipeline

    cases = CS.binary_cases()
    X = [c["text"] for c in cases]
    y = np.array([c["label"] for c in cases])
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=SEED)
    grid = _vec_grid(X, y, cv)
    pipe = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=1),
        LogisticRegression(max_iter=2000, random_state=SEED),
    )
    sizes, train_scores, test_scores = learning_curve(
        pipe, X, y, train_sizes=train_sizes, cv=cv, scoring="accuracy",
        random_state=SEED, shuffle=True, error_score=np.nan)

    rule = eval_sentiment(ST.Cfg())["이진_정확도"]
    rows = []
    for n, te in zip(sizes, test_scores):
        rows.append({"학습_n": int(n), "통계_CV_acc": round(float(np.nanmean(te)), 4),
                     "통계_CV_std": round(float(np.nanstd(te)), 4),
                     "규칙_acc": rule, "차이(규칙-통계)": round(rule - float(np.nanmean(te)), 4)})
    return {"표": rows, "규칙_acc": rule, "folds": folds, "repeats": repeats,
            "벡터라이저_후보": grid,
            "주의": "표본 108건 · CV 표준편차 큼 · 규칙은 학습량과 무관한 상수 · "
                    "규칙의 지식은 사람이 손으로 넣은 것이라 '데이터 0건' 이 아니라 '데이터 대신 노동' 이다"}


# ── 6. 보너스 1: 개인정보 마스킹 ───────────────────────────────────────
MASK_CASES = [
    "주민번호 900101-1234567 로 본인확인했습니다.",
    "주민번호 9001011234568 (체크섬 일치 예시)",
    "날짜가 아닌 991332-1234567 은 주민번호로 보지 않습니다.",
    "카드 4111-1111-1111-1111 결제 취소 부탁드립니다.",
    "카드처럼 보이는 1234-5678-9012-3456 은 Luhn 불일치라 가리지 않습니다.",
    "연락처 010-1234-5678 로 문자 주세요.",
    "이메일 hong.gildong@gmail.com 으로 보내주세요.",
    "주소: 서울시 마포구 연남로 3길 41 302호(연남동)로 보내 주세요.",
    "경기도 의정부시 호원동 456-5 로 반품합니다.",
    "고객 정보: 김철수, 900101-1234567, 010-1234-5678, kim99@naver.co.kr",
]


def eval_masking():
    rows = []
    for t in MASK_CASES:
        masked, hits = mask_pii(t)
        rows.append({"원문": t, "마스킹": masked,
                     "탐지": [{"type": h["type"], "raw": h["raw"], "masked": h["masked"], "검증": h.get("검증")}
                              for h in hits]})
    return {"표": rows, "케이스수": len(rows),
            "검증 규칙": "주민번호=생년월일 날짜 유효성(체크섬은 보고만), 카드=Luhn, 주소=시군구+도로명/지번 구조",
            "주의": "마스킹은 되돌릴 수 없다. 실제 청원 250문장 누출 검사는 reports/external.json."}


# ── 7. 보너스 3: Aspect 기반 (src/aspect.py) ───────────────────────
from aspect import aspect_sentiment, evaluate as _aspect_eval  # noqa: E402

ASPECT_GOLD = pathlib.Path(__file__).resolve().parents[1] / "annotations" / "aspect_gold.json"


def eval_aspect():
    """예시 + 정답 120문장(직접 40 · NSMC 개발 40 · NSMC holdout 40) 평가. 자체 사전만(오프라인).
    영화 도메인/KNU 결합 변형은 외부 데이터가 필요해 scripts/evaluate_external.py 가 따로 낸다."""
    gold = json.loads(ASPECT_GOLD.read_text(encoding="utf-8"))
    samples = ["음식은 맛있는데 가격이 비싸요", "배송은 빠른데 상품이 파손되어 왔어요",
               "직원들은 친절했지만 음식이 식어서 나왔어요"]
    out = {"예시": [{"text": t, "결과": aspect_sentiment(t)} for t in samples], "평가(자체 사전)": {}}
    for key in ("customer", "movie", "movie_holdout"):
        r = _aspect_eval(gold[key]["items"])
        out["평가(자체 사전)"][key] = {k: r[k] for k in r if k != "불일치"} | {"출처": gold[key]["출처"],
                                                                          "불일치_예시": r["불일치"][:8]}
    out["주의"] = gold["설명"]
    return out


# ── 8. 실패 사례 5건 이상 유형 분류(추출) ──────────────────────────────
FAILURE_TYPES = [
    ("형식 변형(표기)", "같은 정보인데 표기만 다름", "2024. 3. 2. / 010.1234.5678 — 패턴을 넓혀 R 확보"),
    ("문맥(동형이의)", "패턴은 맞지만 정보가 아님", "1,000원권(화폐 아님) — `원(?!권)` 가드로 P 확보"),
    ("정책 경계", "명세가 침묵하는 케이스", "24-03-15 / example.com — 추측 대신 미추출로 결정·문서화"),
    ("오탈자·비표준", "입력 오류", "010_1234_5678 / user@@domain.com — 규칙은 오탈자를 구제하지 못함"),
    ("중첩·우선순위", "한 스팬이 두 패턴에 걸림", "https://…?price=3만원 — URL 우선, 금액은 의도적으로 포기"),
    ("정규화 거부", "뽑았지만 값이 무효", "2024/13/45 — 정규화 단계에서 None(하류에 넣지 않음)"),
]


def variant_report():
    """패턴별 세 표기 변형의 실제 정상화 결과. TP 개수로 변형 개수를 대신하지 않는다."""
    return [{"pattern": p, "변형": v, "text": t, "gold": [g],
             "got": EX.extract_by_type(t)[p], "pass": EX.extract_by_type(t)[p] == [g]}
            for p, cases in VARIANTS.items() for v, t, g in cases]


def failure_report():
    """실제 진단 입력의 실패만 반환(유형 이름이 아니라 문장·gold·관측 결과 포함)."""
    rows = []
    for ident, pattern, category, text, gold, cause in LIMITATION_CASES:
        got = EX.extract_by_type(text)[pattern]
        if got != gold:
            predicted, expected = Counter(got), Counter(gold)
            rows.append({"id": ident, "pattern": pattern, "유형": category,
                         "text": text, "gold": gold, "got": got, "설명": cause,
                         "대응": "확장 범위의 미지원/손실로 공개. 기본 gold를 비워 성공으로 바꾸지 않음.",
                         "TP": sum((predicted & expected).values()),
                         "FP": sum((predicted - expected).values()),
                         "FN": sum((expected - predicted).values())})
    return rows


# ── 9. 사전 커버리지(코퍼스 기준) ──────────────────────────────────────
def lexicon_coverage():
    """코퍼스 문장 중 '사전이 한 건도 못 잡은 문장' 비율 + 빈출 미매칭 토큰."""
    no_hit, tokens = [], Counter()
    for c in CS.CASES:
        toks = LX.tokenize(c["text"])
        hits = [t for t in toks if LX.lookup(t)]
        if not hits:
            no_hit.append({"id": c["id"], "text": c["text"], "tag": c["tag"]})
        for t in toks:
            if LX.lookup(t) is None:
                tokens[t] += 1
    n = len(CS.CASES)
    return {"전체문장": n, "무매칭문장": len(no_hit), "무매칭비율": round(len(no_hit) / n, 4),
            "무매칭_예시": no_hit[:12],
            "빈출_미매칭_토큰": [{"token": t, "빈도": c} for t, c in tokens.most_common(25)],
            "사전통계": LX.stats()}
