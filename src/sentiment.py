"""감성 사전 기반 점수 계산 — 부정어·강조어·이중부정.

설계(학습기록 docs/03 결정 4·5, docs/05 Day 4·5 재현)
- 점수 = Σ(사전 가중치 × 강조어 배수 × 부정 배수). 문장 길이 정규화는 기본 OFF(Ablation 항목).
- **부정 배수 = (−d)^n** (n = 절 안의 부정 표현 수, d = 감쇠 계수)
  - n=1 → 반전, n=2(이중부정) → 원래 극성으로 돌아오지만 크기가 줄어든 **약한** 값.
  - d=0.85(기본) vs d=0.5(설계값). `-2 × −0.85 = +1.70` 은 '좋다(+2)' 와 맞먹는 강한 긍정이라
    '나쁘지 않다'(약한 긍정)를 설명하지 못한다 → 설계값 0.5 를 기본으로 쓰고 0.85 를 비교군으로 둔다.
- 부정 탐색은 **절(clause) 안**에서만. 절 경계(구두점 + 연결어미 고/지만/는데 …)를 넘는 부정은 세지 않는다.
- 근거(evidence)를 반드시 반환한다 — 규칙 기반의 유일한 강점은 '왜 그 점수인지 말할 수 있는 것'이다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

from lexicon import (CLAUSE_SPLIT, CONN_ENDINGS, CONNECTORS, DIMINISHERS,
                     INTENSIFIERS, NEG_EMPHASIZERS, is_negation, lookup, tokenize)


@dataclass
class Cfg:
    negate: bool = True          # 부정어 처리
    double_neg: bool = True      # 감쇠값 선택: True d=0.5 / False d=0.85. 부정 패리티 ON/OFF가 아님
    intensify: bool = True       # 강조어·완화어
    window: int = 2              # 부정어 탐색 범위(토큰 수) — 스윕 대상
    clause_split: bool = True    # 절/연결어미 경계로 부정 범위 제한
    parity_no_damp: bool = False  # 비교군: 감쇠 없는 홀짝 반전(과대 긍정을 낳는다)
    neutral: float = 0.5         # 중립 임계값 — 스윕 대상
    annoyance_cue: bool = True   # 불만·반어 표지(ㅡㅡ, -_-, ;;, 참나, 어이없, 헐) → 긍정/중립을 부정으로(외부 dev 로 채택)


# 불만·반어 표지(2026-12-08 3차). NSMC dev 2000·쇼핑 dev 2000 에서만 골랐다:
#   'ㅡㅡ'류 정답 +27/+14, '참나/어이없/헐' +2/+6 → 채택. 'ㅋㅋ'는 -21/-15 로 악화 → 불채택.
#   '퍽이나'·'잘도'는 dev 에 0건이라 근거가 없어 넣지 않았다. 사전 단어가 아니라 문장 단위 신호다.
ANNOYANCE = re.compile(r"ㅡ\s*ㅡ|ㅡ\.ㅡ|-_-|-\.-|;;+|참나|어이\s*없|어이가\s*없|헐+")


def split_clauses(text: str, use_conn: bool = True):
    """구두점으로 1차 분리 → 연결어/연결어미로 2차 분리."""
    parts = []
    for chunk in CLAUSE_SPLIT.split(text):
        toks = tokenize(chunk)
        if not toks:
            continue
        if not use_conn:
            parts.append(toks)
            continue
        cur = []
        for t in toks:
            cur.append(t)
            if t in CONNECTORS or (len(t) > 1 and t.endswith(CONN_ENDINGS)):
                parts.append(cur)
                cur = []
        if cur:
            parts.append(cur)
    return parts


def _negation_count(toks, i: int, cfg: Cfg, lookup=lookup):
    n = 0
    if i - 1 >= 0 and is_negation(toks[i - 1]):        # '안 좋아요'
        n += 1
    for t in toks[i + 1:i + 1 + cfg.window]:           # '좋지 않아요'
        # 다음 감성어의 부정을 앞 감성어에 빌려 오지 않는다.
        # 사전 확장으로 새 단어가 매칭될 때 활성화된 S045 회귀를 먼저 관측하고 추가했다.
        if lookup(t) is not None:
            # 단일 공유 부정: '나쁘지도 좋지도 않아요'는 두 '지도'에 부정이 공유된다.
            # 무조건 다음 감성어에서 끊으면 기존 중립 S110이 새로 틀린다(먼저 관측).
            if not (toks[i].endswith("지도") and t.endswith("지도")):
                break
        if is_negation(t):
            n += 1
    return n


def damping(cfg: Cfg) -> float:
    if cfg.parity_no_damp:
        return 1.0
    return 0.5 if cfg.double_neg else 0.85


def score(text: str, cfg: Cfg | None = None, lexicon=None):
    """반환: {score, label, evidence, clauses}. label: 1 / 0(중립) / −1.

    lexicon: lookup(token) 을 가진 대체 사전(기본 None = 자체 사전). 외부 평가의 KNU 결합 변형에서만 쓴다.
    부정·강조·절 규칙은 사전과 무관하게 같은 코드를 탄다.
    """
    cfg = cfg or Cfg()
    _lookup = lexicon.lookup if lexicon is not None else lookup
    clauses = split_clauses(text, cfg.clause_split)
    total, evidence = 0.0, []
    d = damping(cfg)

    for ci, toks in enumerate(clauses):
        for i, tok in enumerate(toks):
            hit = _lookup(tok)
            if hit is None:
                continue
            stem, w, src, how = hit
            mult = 1.0
            emph = None
            if cfg.intensify:
                for j in (i - 1, i - 2):
                    if j >= 0 and toks[j] in INTENSIFIERS:
                        mult *= INTENSIFIERS[toks[j]]
                        emph = (toks[j], INTENSIFIERS[toks[j]])
                        break
                for j in (i - 1, i - 2):
                    if j >= 0 and toks[j] in DIMINISHERS:
                        mult *= DIMINISHERS[toks[j]]
                        emph = (toks[j], DIMINISHERS[toks[j]])
                        break
            neg = _negation_count(toks, i, cfg, _lookup) if cfg.negate else 0
            if cfg.intensify and neg:
                for j in (i - 1, i - 2):
                    if j >= 0 and toks[j] in NEG_EMPHASIZERS:
                        mult *= NEG_EMPHASIZERS[toks[j]]
                        emph = (toks[j], NEG_EMPHASIZERS[toks[j]])
                        break
            neg_mult = (-d) ** neg if neg else 1.0
            contrib = w * mult * neg_mult
            total += contrib
            evidence.append({
                "clause": ci, "token": tok, "stem": stem, "사전가중치": w, "출처": src,
                "매칭": how, "강조어": emph[0] if emph else None,
                "강조배수": round(mult, 3), "부정수": neg,
                "부정배수": round(neg_mult, 4), "기여": round(contrib, 3),
            })

    label = 1 if total > cfg.neutral else (-1 if total < -cfg.neutral else 0)
    cue = ANNOYANCE.search(text) if cfg.annoyance_cue else None
    if cue and label >= 0:
        label = -1
        evidence.append({"clause": None, "token": cue.group(0), "stem": None, "사전가중치": None,
                         "출처": "불만·반어 표지", "매칭": "문장 표지 → 부정", "강조어": None,
                         "강조배수": None, "부정수": 0, "부정배수": None, "기여": 0.0})
    positive = sum(e["기여"] for e in evidence if e["기여"] > 0)
    negative = sum(e["기여"] for e in evidence if e["기여"] < 0)
    mixed = positive > cfg.neutral and negative < -cfg.neutral
    return {"score": round(total, 3), "label": label, "evidence": evidence,
            "mixed": mixed, "sentiment_kind": "mixed" if mixed else
            ("positive" if label == 1 else "negative" if label == -1 else "neutral"),
            "positive_score": round(positive, 3), "negative_score": round(negative, 3),
            "clauses": [" ".join(c) for c in clauses], "cfg": asdict(cfg)}


def explain(text: str, cfg: Cfg | None = None) -> str:
    """사람이 읽는 근거 문자열(오분류 분석·README 표가 그대로 인용)."""
    r = score(text, cfg)
    if not r["evidence"]:
        return f"점수 {r['score']:+.2f} → 라벨 {r['label']} (사전 매칭 0건 — 커버리지 밖)"
    lex = [e for e in r["evidence"] if e["사전가중치"] is not None]
    cue = [e["token"] for e in r["evidence"] if e["사전가중치"] is None]
    ev = " + ".join(f"{e['token']}({e['사전가중치']:+g}×{e['강조배수']}×{e['부정배수']:+g})" for e in lex) or "사전 매칭 0건"
    tail = f" [불만·반어 표지 '{cue[0]}' → 부정]" if cue else ""
    return f"{ev} = {r['score']:+.2f} → 라벨 {r['label']}{tail}"
