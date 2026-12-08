"""외부 실제 데이터 평가.

1) 정보추출: 청와대 국민청원 원문 150문장(시스템과 무관한 트리거로 표본 추출, 사람 gold).
2) 감성: NSMC 실제 영화 리뷰 test 표본(외부 holdout). 자체 사전 vs 자체+KNU 사전 비교.
3) 보너스 2: 같은 NSMC test 표본에서 규칙 vs TF-IDF+LR, 학습 데이터 10/100/1000(+10000)개.

원본 텍스트는 커밋하지 않는다. 이메일/전화 gold 는 해시로 비교한다.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import random
import sys
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import external_data as XD  # noqa: E402
import extractors as EX  # noqa: E402
import sentiment as ST  # noqa: E402
from patterns import PRIORITY  # noqa: E402

GOLD = {"dev": ROOT / "annotations" / "external_extraction_dev.json",
        "holdout": ROOT / "annotations" / "external_extraction_holdout.json"}
HASHED = ("email", "phone")


def _pr(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 4), round(r, 4), round(f, 4)


def _key(kind, value):
    return XD.value_hash(value) if kind in HASHED else value


# ── 1. 정보추출 ────────────────────────────────────────────────────────
def eval_external_extraction(name="holdout"):
    from sample_external_extraction import load_sample
    from masking import mask_pii
    gold = json.loads(GOLD[name].read_text(encoding="utf-8"))
    sample = load_sample(name)
    counts = {k: Counter() for k in PRIORITY}
    errors = []
    for item in gold["items"]:
        text = sample[item["id"]]["text"]
        assert hashlib.sha256(text.encode()).hexdigest()[:16] == item["text_sha256"], item["id"]
        pred = EX.extract_by_type(text)
        for kind in PRIORITY:
            g = Counter(item["gold"].get(kind, []))
            p = Counter(_key(kind, v) for v in pred[kind])
            tp = sum((g & p).values())
            fp = sum((p - g).values())
            fn = sum((g - p).values())
            counts[kind].update(tp=tp, fp=fp, fn=fn)
            if fp or fn:
                shown = (lambda vs: ["<해시>"] * len(vs)) if kind in HASHED else list
                errors.append({"id": item["id"], "type": kind, "FP": fp, "FN": fn,
                               "gold": shown(list(g.elements())), "pred": shown(pred[kind]),
                               # 원문은 커밋하지 않으므로 오류 분석용으로 연락처가 없는 경우만 발췌를 남긴다.
                               "발췌": None if kind in HASHED else mask_pii(text)[0][:160]})
    per = {}
    for kind, c in counts.items():
        p, r, f = _pr(c["tp"], c["fp"], c["fn"])
        per[kind] = {"P": p, "R": r, "F1": f, "TP": c["tp"], "FP": c["fp"], "FN": c["fn"]}
    tot = sum(counts.values(), Counter())
    p, r, f = _pr(tot["tp"], tot["fp"], tot["fn"])
    return {"세트": name, "상태": gold["status"], "출처": gold["source"], "문장수": len(gold["items"]),
            "gold_출현수": {k: per[k]["TP"] + per[k]["FN"] for k in per}, "주석": gold["annotator"],
            "정책": gold["policy"], "패턴별": per,
            "전체": {"P": p, "R": r, "F1": f, "TP": tot["tp"], "FP": tot["fp"], "FN": tot["fn"]},
            "오류": errors}


# ── 2. NSMC 감성 ───────────────────────────────────────────────────────
NSMC_TEST_N = 2000
SEED = 20261208


def nsmc_test_sample(n=NSMC_TEST_N, seed=SEED):
    rows = XD.load_nsmc(XD.fetch("nsmc_test"))
    return random.Random(seed).sample(rows, n)


def _binary_metrics(golds, preds):
    """gold ∈ {0,1}, pred ∈ {-1,0,+1}. 중립(0)은 Accuracy 오답, 긍/부 F1 에서는 FN."""
    y = [1 if g == 1 else -1 for g in golds]
    acc = sum(a == b for a, b in zip(y, preds)) / len(y)
    f1s = []
    for cls in (-1, 1):
        tp = sum(a == cls and b == cls for a, b in zip(y, preds))
        fp = sum(a != cls and b == cls for a, b in zip(y, preds))
        fn = sum(a == cls and b != cls for a, b in zip(y, preds))
        f1s.append(_pr(tp, fp, fn)[2])
    decided = [(a, b) for a, b in zip(y, preds) if b != 0]
    return {"Accuracy": round(acc, 4), "macro_F1": round(sum(f1s) / 2, 4),
            "커버리지(비중립 예측)": round(len(decided) / len(y), 4),
            "결정한_것의_Accuracy": round(sum(a == b for a, b in decided) / len(decided), 4) if decided else None,
            "중립예측": len(y) - len(decided)}


DEV_SEED = 7   # NSMC train 에서 뽑은 설계용 dev 표본(영화 도메인 단어 후보 선정에 사용)


def lexicon_variants():
    import lexicon_movie as LM
    knu = LM.load_knu(XD.fetch("knu_lexicon"))
    return {"자체(205어휘)": None,
            "자체+KNU": LM.CombinedLexicon(movie=False, knu=knu),
            "자체+영화도메인66": LM.CombinedLexicon(movie=True),
            "자체+영화도메인66+KNU": LM.CombinedLexicon(movie=True, knu=knu)}


def _eval_rows(rows, lex):
    golds = [g for _, _, g in rows]
    preds = [ST.score(t, lexicon=lex)["label"] for _, t, _ in rows]
    m = _binary_metrics(golds, preds)
    forced = [1 if p == 1 else -1 for p in preds]   # 중립을 부정으로 강제한 이진(통계 비교용)
    m["Accuracy(중립→부정 강제)"] = round(sum((1 if g else -1) == p for g, p in zip(golds, forced)) / len(golds), 4)
    return m, preds


def eval_nsmc_sentiment():
    test = nsmc_test_sample()
    train = XD.load_nsmc(XD.fetch("nsmc_train"))
    dev = random.Random(DEV_SEED).sample(train, NSMC_TEST_N)
    variants = lexicon_variants()
    res = {"출처": "NSMC (e9t/nsmc@cc0670e, CC0). KNU 감성사전(park1200656/KnuSentiLex@c95a8a9)",
           "test_표본": len(test), "dev_표본": len(dev), "seed": {"test": SEED, "dev(train)": DEV_SEED},
           "test_긍정비율": round(sum(g for _, _, g in test) / len(test), 4),
           "절차": "dev(train 표본)로 영화 도메인 단어와 결합 방식을 정한 뒤 고정 → test 표본은 마지막에 1회 평가",
           "dev": {}, "test": {}}
    test_preds = {}
    for name, lex in variants.items():
        res["dev"][name], _ = _eval_rows(dev, lex)
        res["test"][name], test_preds[name] = _eval_rows(test, lex)
    best = "자체+영화도메인66+KNU"
    wrong = [(i, t, g, p) for (i, t, g), p in zip(test, test_preds[best]) if (1 if g else -1) != p]
    lab = {1: "긍정", -1: "부정", 0: "중립"}
    res["오분류_예시(최종 변형)"] = [{"id": i, "text": t[:80], "gold": "긍정" if g else "부정", "pred": lab[p]}
                               for i, t, g, p in wrong[:15]]
    res["오분류_유형수(최종 변형)"] = {"중립(사전 무매칭·상쇄)": sum(p == 0 for *_, p in wrong),
                                "극성 반대": sum(p != 0 for *_, p in wrong)}
    return res, test


# ── 3. 보너스 2: 규칙 vs TF-IDF (학습 데이터 크기) ──────────────────────
def eval_rule_vs_tfidf(test_rows, sizes=(10, 30, 100, 300, 1000, 3000, 10000), repeats=5):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score

    train = XD.load_nsmc(XD.fetch("nsmc_train"))
    test_ids = {i for i, _, _ in test_rows}
    train = [r for r in train if r[0] not in test_ids]
    X_test = [t for _, t, _ in test_rows]
    y_test = [g for _, _, g in test_rows]
    out = {"테스트": f"NSMC test 표본 {len(X_test)}개(감성 외부 평가와 동일)",
           "학습풀": f"NSMC train {len(train)}개(test 표본과 id 중복 제거)",
           "규칙(학습 0개, 중립→부정 강제 이진)": {}, "TF-IDF+LR": []}
    for name, lex in lexicon_variants().items():
        rule = [ST.score(t, lexicon=lex)["label"] for t in X_test]
        rule_bin = [1 if p == 1 else 0 for p in rule]
        out["규칙(학습 0개, 중립→부정 강제 이진)"][name] = {
            "Accuracy": round(accuracy_score(y_test, rule_bin), 4),
            "macro_F1": round(f1_score(y_test, rule_bin, average="macro"), 4)}
    for n in sizes:
        accs, f1s = [], []
        for rep in range(repeats):
            rng = random.Random(SEED + n * 31 + rep)
            sub = rng.sample(train, n)
            if len({g for _, _, g in sub}) < 2:    # 한 클래스만 뽑히면 다시 뽑는다(기록)
                sub = rng.sample(train, n)
            X = [t for _, t, _ in sub]
            y = [g for _, _, g in sub]
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=1, sublinear_tf=True)
            clf = LogisticRegression(max_iter=2000, C=1.0)
            clf.fit(vec.fit_transform(X), y)
            pred = clf.predict(vec.transform(X_test))
            accs.append(accuracy_score(y_test, pred))
            f1s.append(f1_score(y_test, pred, average="macro"))
        m = lambda v: round(sum(v) / len(v), 4)
        sd = lambda v: round((sum((x - sum(v) / len(v)) ** 2 for x in v) / (len(v) - 1)) ** 0.5, 4)
        out["TF-IDF+LR"].append({"학습데이터": n, "반복": repeats, "Accuracy_평균": m(accs), "Accuracy_SD": sd(accs),
                                 "macro_F1_평균": m(f1s), "macro_F1_SD": sd(f1s)})
    return out


# ── 4. 보너스 1: 실제 청원 문장에서 마스킹 누출 검사 ─────────────────────
def eval_external_masking():
    """dev+holdout 250문장: (1) 마스킹 후에도 gold 연락처(해시)가 다시 추출되는가(누출),
    (2) 사람이 센 상세 주소를 몇 개 가렸는가, (3) 주소·주민번호·카드가 없는 문장에서 잘못 가린 것."""
    from sample_external_extraction import load_sample
    from masking import mask_pii
    addr = json.loads((ROOT / "annotations" / "external_masking_address.json").read_text(encoding="utf-8"))["주소수"]
    leaks, contacts, addr_hit, addr_gold, false_masks, misses = 0, 0, 0, 0, [], []
    for name in ("dev", "holdout"):
        gold = json.loads(GOLD[name].read_text(encoding="utf-8"))
        sample = load_sample(name)
        for item in gold["items"]:
            text = sample[item["id"]]["text"]
            masked, hits = mask_pii(text)
            g = Counter(item["gold"].get("email", []) + item["gold"].get("phone", []))
            contacts += sum(g.values())
            again = EX.extract_by_type(masked)
            leaked = Counter(XD.value_hash(v) for v in again["email"] + again["phone"]) & g
            leaks += sum(leaked.values())
            n_addr = sum(h["type"] == "address" for h in hits)
            want = addr.get(item["id"], 0)
            addr_gold += want
            addr_hit += min(n_addr, want)
            if n_addr < want:
                misses.append({"id": item["id"], "놓친 주소": want - n_addr})
            extra = [h["type"] for h in hits if h["type"] in ("rrn", "card")] + ["address"] * max(0, n_addr - want)
            if extra:
                false_masks.append({"id": item["id"], "잘못 가린 유형": extra})
    return {"문장수": 250, "gold_연락처(이메일+전화)": contacts, "마스킹_후_다시_추출된_연락처(누출)": leaks,
            "주소": {"gold": addr_gold, "가림": addr_hit, "재현율": round(addr_hit / addr_gold, 4) if addr_gold else None,
                   "놓침": misses},
            "PII_아닌데_가린_것": false_masks}


# ── 5. 보너스 3: Aspect — 영화 도메인/KNU 결합 변형 ────────────────────
def eval_external_aspect():
    from aspect import evaluate as aspect_eval
    gold = json.loads((ROOT / "annotations" / "aspect_gold.json").read_text(encoding="utf-8"))
    out = {}
    for name, lex in lexicon_variants().items():
        out[name] = {}
        for key in ("customer", "movie", "movie_holdout"):
            r = aspect_eval(gold[key]["items"], lex)
            out[name][key] = {k: r[k] for k in ("gold_속성수", "속성탐지", "탐지된_속성의_극성정확도", "속성+극성_쌍")}
    return out


def run_all_external():
    nsmc, test_rows = eval_nsmc_sentiment()
    return {
        "추출_holdout": eval_external_extraction("holdout"),
        "추출_dev(개선 후, 독립 아님)": eval_external_extraction("dev"),
        "감성_NSMC": nsmc,
        "보너스2_규칙vsTFIDF": eval_rule_vs_tfidf(test_rows),
        "보너스1_마스킹_실데이터": eval_external_masking(),
        "보너스3_Aspect_사전변형": eval_external_aspect(),
    }
