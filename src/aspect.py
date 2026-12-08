"""보너스 3 — Aspect(속성) 기반 감성 분석.

예) "음식은 맛있는데 가격이 비싸요" → 음식(+), 가격(−)

방법(규칙)
1. sentiment.split_clauses 로 절을 나눈 뒤, 한 절 안에 속성 키워드가 2개 이상이면 **키워드 위치에서 한 번 더** 자른다
   ("배송은 빠른데 상품이 파손되어" 는 '빠른데'가 연결어미 목록(는데/은데)에 없어 한 절로 남았다 → 1차 평가에서 관측 후 추가).
2. 절마다 속성 키워드(토큰 접두 일치)를 찾고, 같은 절의 감성 점수(부정·강조 규칙 포함)를 그 속성에 붙인다.
3. 속성은 있는데 감성어가 없는 절은 **다음 절**의 감성을, 감성어는 있는데 속성이 없는 절은 **직전 미해결 속성**에 준다
   ("배터리가 / 하루도 못 가요" 같은 분리 대비).
4. 같은 속성이 여러 번 나오면 점수를 합산해 극성을 정한다.

평가는 reports/aspect.json(정답 80문장: 직접 작성 40 + 실제 NSMC 리뷰 40, 시스템 실행 전 작성).
한계: 대명사·생략 속성("양도 많아요"→음식), 비교("늑대소년이 훨씬 났다"), 반어, 속성 사전에 없는 표현.
"""
from __future__ import annotations

import sentiment as ST

ASPECTS = {
    # 고객 리뷰 도메인
    "음식": ["음식", "맛", "메뉴", "요리"],
    "가격": ["가격", "가성비", "비용", "금액", "값"],
    "배송": ["배송", "택배", "발송", "기사님"],
    "서비스": ["서비스", "직원", "응대", "상담", "사장님"],
    "품질": ["품질", "제품", "상품", "재질", "마감", "내구"],
    "포장": ["포장"],
    "앱": ["앱", "어플", "결제"],
    "청결": ["청결", "청소", "위생", "매장"],
    "위치": ["위치", "교통"],
    "주차": ["주차"],
    "분위기": ["분위기", "인테리어"],
    "배터리": ["배터리", "충전"],
    "화면": ["화면", "디스플레이"],
    "소리": ["소리", "음질", "스피커"],
    "디자인": ["디자인", "색상"],
    "사이즈": ["사이즈", "크기", "치수"],
    # 영화 리뷰 도메인
    "연기": ["연기", "배우", "여배우", "남배우", "캐스팅", "연기자"],
    "스토리": ["스토리", "내용", "줄거리", "각본", "극본", "대사", "결말", "소재", "작가", "시나리오"],
    "연출": ["연출", "영상", "cg", "CG", "편집", "감독", "영상미"],
    "음악": ["음악", "OST", "ost", "연주", "노래"],
}
_KW = sorted(((k, a) for a, ks in ASPECTS.items() for k in ks), key=lambda x: -len(x[0]))


def aspects_in(tokens):
    found = []
    for tok in tokens:
        for kw, asp in _KW:
            if tok.startswith(kw) and asp not in found:
                found.append(asp)
                break
    return found


def aspect_sentiment(text, cfg=None, lexicon=None):
    """[{aspect, 점수, 라벨, 절들}] — 라벨 0 인 속성(극성 없음)도 반환하되 평가에서는 '감성 없음'으로 본다."""
    cfg = cfg or ST.Cfg()
    clauses = []
    for toks in ST.split_clauses(text, True):
        cuts = [i for i, t in enumerate(toks) if aspects_in([t])]
        if len(cuts) < 2:
            clauses.append(toks)
            continue
        bounds = [0] + cuts[1:] + [len(toks)]
        clauses.extend(toks[a:b] for a, b in zip(bounds, bounds[1:]))
    scores, where, pending = {}, {}, []
    for toks in clauses:
        joined = " ".join(toks)
        asp = aspects_in(toks)
        r = ST.score(joined, cfg, lexicon=lexicon)
        has_sent = bool(r["evidence"])
        targets = asp if asp else (pending if has_sent else [])
        if asp and not has_sent:
            pending = asp            # 다음 절의 감성을 기다린다
            for a in asp:
                where.setdefault(a, []).append(joined)
            continue
        for a in targets:
            scores[a] = scores.get(a, 0.0) + r["score"]
            where.setdefault(a, []).append(joined)
        pending = [] if has_sent else pending
    for a in pending:
        scores.setdefault(a, 0.0)
    out = []
    for a, s in scores.items():
        label = 1 if s > cfg.neutral else (-1 if s < -cfg.neutral else 0)
        out.append({"aspect": a, "점수": round(s, 3), "라벨": label, "절": where.get(a, [])})
    return out


def evaluate(items, lexicon=None):
    """속성 탐지(극성 있는 속성 기준) P/R/F1 + 탐지된 gold 속성의 극성 정확도 + (속성,극성) 쌍 F1."""
    tp = fp = fn = 0
    pair_tp = 0
    rows = []
    for it in items:
        pred = {r["aspect"]: r["라벨"] for r in aspect_sentiment(it["text"], lexicon=lexicon) if r["라벨"] != 0}
        gold = it["gold"]
        both = set(pred) & set(gold)
        tp += len(both)
        fp += len(set(pred) - set(gold))
        fn += len(set(gold) - set(pred))
        ok = sum(pred[a] == gold[a] for a in both)
        pair_tp += ok
        if pred != gold:
            rows.append({"id": it["id"], "text": it["text"][:80], "gold": gold, "pred": pred})
    f = lambda a, b: round(a / b, 4) if b else None
    P, R = f(tp, tp + fp), f(tp, tp + fn)
    pP, pR = f(pair_tp, tp + fp), f(pair_tp, tp + fn)
    return {"문장수": len(items), "gold_속성수": tp + fn,
            "속성탐지": {"P": P, "R": R, "F1": f(2 * P * R, P + R) if P and R else 0.0},
            "탐지된_속성의_극성정확도": f(pair_tp, tp),
            "속성+극성_쌍": {"P": pP, "R": pR, "F1": f(2 * pP * pR, pP + pR) if pP and pR else 0.0},
            "불일치": rows}
