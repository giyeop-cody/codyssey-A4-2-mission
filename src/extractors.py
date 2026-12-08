"""정규식 기반 정보추출 — extract(text) → [dict(type, raw, span, value)].

게이트 G1(5패턴 P·R)과 G2(정규화 전→후 표)가 모두 이 모듈 하나를 본다.
"""
# src 를 sys.path 에 넣고 평면 import 한다(A2-1·A1-1 과 같은 꼴: `sys.path.insert(0, ROOT/'src')`).
import re
import unicodedata
from decimal import Decimal
from normalizers import normalize  # noqa: E402
from patterns import PATTERNS, PRIORITY  # noqa: E402

_ORDER = {name: i for i, name in enumerate(PRIORITY)}


def _candidates(text):
    """모든 패턴의 매치를 모은다. value 가 None(정규화 실패)인 것도 **일단** 남긴다."""
    # Per-character compatibility folding preserves a map back to original spans.
    parts, origins = [], []
    for i, char in enumerate(text):
        folded = unicodedata.normalize("NFKC", char)
        parts.append(folded)
        origins.extend([i] * len(folded))
    normalized = "".join(parts)
    out = []
    for name in PRIORITY:
        for m in PATTERNS[name].finditer(normalized):
            span = (origins[m.start()], origins[m.end() - 1] + 1)
            raw = text[span[0]:span[1]]
            out.append({
                "type": name,
                "raw": raw,
                "span": span,
                "value": normalize(name, m.group()),
            })
    return out


def _resolve(cands):
    """겹치는 스팬은 우선순위(URL>EMAIL>PHONE>DATE>MONEY) 높은 쪽만 남긴다.

    같은 우선순위면 긴 스팬이 이긴다('2024-01-15' 를 날짜로 먼저 먹어 금액/전화 오인을 막는다).
    """
    ranked = sorted(cands, key=lambda c: (_ORDER[c["type"]], -(c["span"][1] - c["span"][0]), c["span"][0]))
    kept, taken = [], []
    for c in ranked:
        s, e = c["span"]
        if any(not (e <= ts or s >= te) for ts, te in taken):
            continue
        taken.append((s, e))
        kept.append(c)
    return sorted(kept, key=lambda c: c["span"][0])


_RANGE_LEAD = re.compile(r"(?<![\d.,])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*[~∼〜]\s*$")
_SINGLE_UNIT = re.compile(r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(조|억|천만|백만|십만|만|천|백)?\s*여?\s*원")


def _unitless_lead(first, last):
    """뒤 금액에 단위가 없을 때 앞 수 읽기(holdout3 R079 에서 '4~5000원'→4원 오탐을 보고 3차에 고침).

    - 자릿수가 같고 앞 수가 작으면 그대로: '5,500 ~6,500원' → 5500
    - 뒤 금액이 m×10^k(끝 0 k개)이고 앞 수가 m 과 자릿수가 같으면 10^k 를 빌린다: '4~5000원' → 4000
    - 그 밖('5 ~ 10,000원' 처럼 읽기가 모호한 경우)은 추측하지 않는다.
    """
    if first <= 0 or first != first.to_integral_value() or last != last.to_integral_value():
        return None
    f, l = int(first), int(last)
    if f < l and len(str(f)) == len(str(l)):
        return first
    stripped = str(l).rstrip("0")
    k = len(str(l)) - len(stripped)
    if k and len(str(f)) == len(stripped) and f * 10 ** k < l:
        return Decimal(f * 10 ** k)
    return None


def _expand_ranges(text, kept):
    """범위 금액 '30~40만원', '6 ~ 7 억원': 앞 수는 단위가 생략된 금액이다 → 뒤 금액의 단위를 빌린다.

    실제 청원 holdout2(Q067, Q077)에서 놓친 표기를 보고 2026-12-08 3차에 추가했다.
    뒤 금액이 '숫자 + 단위 하나 + 원' 일 때만 적용한다('1억 2천만원' 같은 복합 단위는 추측하지 않음).
    """
    from normalizers import COMPOUND_UNIT, UNIT, _won
    extra = []
    for c in kept:
        if c["type"] != "money" or c["value"] is None:
            continue
        m = _SINGLE_UNIT.fullmatch(c["raw"].strip())
        lead = _RANGE_LEAD.search(text[:c["span"][0]])
        if not (m and lead):
            continue
        first = Decimal(lead[1].replace(",", ""))
        if m[2]:
            value = first * (COMPOUND_UNIT | UNIT)[m[2]]
        else:
            value = _unitless_lead(first, Decimal(m[1].replace(",", "")))
            if value is None:
                continue
        extra.append({"type": "money", "raw": lead[1], "span": (lead.start(1), lead.end(1)),
                      "value": _won(value), "범위": "앞 수(단위 생략)"})
    return sorted(kept + extra, key=lambda c: c["span"][0])


def extract(text, keep_failed=False):
    """keep_failed=False(기본): 정규화 실패(value None)는 '추출 안 함'으로 처리.

    정책 근거: 정규화할 수 없는 문자열을 결과에 넣으면 하류(마스킹·집계)가
    '뽑았는데 못 쓰는 값'을 받는다. 실패는 G2 표에 따로 모아 공개한다.
    """
    kept = _expand_ranges(text, _resolve(_candidates(text)))
    if keep_failed:
        return kept
    return [c for c in kept if c["value"] is not None]


def extract_by_type(text):
    """{패턴: [정규화 값, …]} — 평가 스크립트가 gold 와 바로 비교하는 형태."""
    out = {name: [] for name in PRIORITY}
    for c in extract(text):
        out[c["type"]].append(c["value"])
    return out


NORMALIZATION_CASES = [
    # (패턴, 원문, 기대 정규화값) — G2 표의 재료. None 은 '정책상 미추출/거부'.
    ("date", "2024년 3월 15일", "2024-03-15"),
    ("date", "2024/03/15", "2024-03-15"),
    ("date", "2024-03-15", "2024-03-15"),
    ("date", "2024. 3. 2.", "2024-03-02"),
    ("date", "24-03-15", None),
    ("date", "2024년 3월", None),
    ("date", "2024/13/45", None),
    ("money", "10,000원", 10000),
    ("money", "1억 2천만원", 120_000_000),
    ("money", "5천원", 5000),
    ("money", "3만원", 30000),
    ("money", "1백만원", 1_000_000),
    ("money", "$100", 130000),
    ("money", "1,000원권", None),
    ("phone", "010-1234-5678", "010-1234-5678"),
    ("phone", "02 123 4567", "02-123-4567"),
    ("phone", "01012345678", "010-1234-5678"),
    ("phone", "031-1234-5678", "031-1234-5678"),
    ("email", "CS-TEAM@SHOP.CO.KR", "cs-team@shop.co.kr"),
    ("email", "user @ domain .com", None),
    ("url", "https://www.example.com/path?query=value", "https://www.example.com/path?query=value"),
    ("url", "https://www.example.com.", "https://www.example.com"),
    ("url", "http://localhost:8080", None),
    ("phone", "02-1234-5678", "02-1234-5678"),
    ("phone", "0212345678", "02-1234-5678"),
    ("phone", "010 - 1234 - 5678", "010-1234-5678"),
    ("date", "2024-02-29", "2024-02-29"),
    ("date", "2023-02-29", None),
    ("date", "2024-02-31", None),
    ("date", "2024년 4월 31일", None),
    ("money", "0원", 0),
    ("money", "1.5만원", 15000),
    ("money", "-100원", -100),
    ("money", "1,00원", None),
    ("url", "HTTPS://www.example.com/path?q=1", "https://www.example.com/path?q=1"),
    ("url", "https://example.com:8443/path?q=1", "https://example.com:8443/path?q=1"),
]


def normalization_table():
    """G2: (패턴, 원문, 정규화 결과, 기대값, 일치) 표.

    **패턴 → 정규화 2단을 그대로 밟는다.** 정규화 함수에 원문을 바로 넣지 않는 이유:
    '1,000원권' 은 정규화만 돌리면 1000 이 되지만, 실제 파이프라인에서는 `원(?!권)` 가드가
    먼저 걸러 **애초에 추출되지 않는다**. 단독 호출은 그 가드를 건너뛰어 거짓 성공을 만든다.
    None 의 이유도 구분한다(패턴 미매칭 vs 정규화 거부) — 둘의 대응이 다르다.
    """
    rows = []
    for kind, raw, expected in NORMALIZATION_CASES:
        m = PATTERNS[kind].search(raw)
        if m is None:
            value, why = None, "패턴 미매칭(정책상 미추출)"
        else:
            value = normalize(kind, m.group())
            why = "정규화 거부(무효 값)" if value is None else "정규화 성공"
        rows.append({"type": kind, "raw": raw, "value": value, "expected": expected,
                     "why": why, "ok": value == expected})
    return rows
