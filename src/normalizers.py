"""추출값 정규화 — '추출'과 '정규화'는 다른 문제다(학습기록 Day 3).

정책 상수는 전부 이 파일에 모아 둔다. 코드 곳곳에 매직넘버가 흩어지면
'임의 조작'과 '설계 결정'을 구분할 수 없다(README 정책 표가 이 값을 그대로 인용한다).
"""
import re

# ── 정책 상수 ───────────────────────────────────────────────────────────
FX = {"USD": 1300, "EUR": 1400, "JPY": 9}      # 원화 환산. 고정 상수임을 선언한다(실시간 환율 아님)
SYMBOL = {"$": "USD", "€": "EUR", "¥": "JPY"}
UNIT = {"억": 100_000_000, "만": 10_000, "천": 1_000, "백": 100, "십": 10, "원": 1}
# 복합 단위: '천만'은 1e7 이지만 '천'은 1e3 이다 → 순서를 먼저 본다(사전 실험 오답 '5천원'=5e7 교정)
COMPOUND_UNIT = {"천만": 10_000_000, "백만": 1_000_000, "십만": 100_000}
URL_TRAILING = ".,;:!?)]}'\""

_DIGITS = re.compile(r"\D")


# ── 날짜 → ISO 8601 ─────────────────────────────────────────────────────
def norm_date(raw: str):
    """'2024년 3월 15일' / '2024/03/15' / '2024. 3. 2' → '2024-03-15'.

    실패(무효 날짜·일 누락)는 None. **None 은 '추출 안 함'과 같은 취급**이며
    그 사실을 reports/02_normalization.md 정책 표에 남긴다.
    """
    nums = re.findall(r"\d+", raw)
    if len(nums) < 3:
        return None
    y, m, d = int(nums[0]), int(nums[1]), int(nums[2])
    if not (1900 <= y <= 2100 and 1 <= m <= 12 and 1 <= d <= 31):
        return None                      # '2024/13/45' → 무효 날짜는 정규화 거부
    return f"{y:04d}-{m:02d}-{d:02d}"


# ── 금액 → 정수(원) ─────────────────────────────────────────────────────
def norm_money(raw: str):
    """'$100'→130000, '1억 2천만원'→120000000, '5천원'→5000, '10,000원'→10000."""
    raw = raw.strip()
    for sym, cur in SYMBOL.items():
        m = re.match(rf"\{sym}\s*([\d,]+(?:\.\d+)?)", raw) if sym in ("$", "€") else \
            re.match(rf"{sym}\s*([\d,]+(?:\.\d+)?)", raw)
        if m:
            return int(round(float(m.group(1).replace(",", "")) * FX[cur]))

    total = 0
    for num, unit_run in re.findall(r"(\d[\d,]*)\s*([억천백십만원]*)", raw):
        unit_run = unit_run.replace("원", "")
        if unit_run in COMPOUND_UNIT:               # '2천만원' → 2 × 1e7
            mult = COMPOUND_UNIT[unit_run]
        else:
            mult = 1
            for ch in unit_run:                     # '억', '만', '천' …
                mult *= UNIT[ch]
        total += int(num.replace(",", "")) * mult
    return total if total else None


# ── 전화번호 → 하이픈 통일 ──────────────────────────────────────────────
def norm_phone(raw: str):
    """'02 123 4567'→'02-123-4567', '01012345678'→'010-1234-5678'."""
    d = _DIGITS.sub("", raw)
    if len(d) == 11:
        return f"{d[:3]}-{d[3:7]}-{d[7:]}"
    if len(d) == 10:
        return f"{d[:3]}-{d[3:6]}-{d[6:]}"
    if len(d) == 9 and d.startswith("02"):
        return f"{d[:2]}-{d[2:5]}-{d[5:]}"
    return None


# ── 이메일 / URL ────────────────────────────────────────────────────────
def norm_email(raw: str):
    raw = raw.strip().strip(".,;")
    return raw.lower() if "@" in raw else None


def norm_url(raw: str):
    """후행 문장부호 제거 + TLD 없는 호스트는 None(정책)."""
    raw = raw.strip().rstrip(URL_TRAILING)
    host = re.sub(r"^[a-zA-Z]+://", "", raw).split("/")[0].split("?")[0]
    if not re.search(r"\.[A-Za-z]{2,}$", host):
        return None                                  # http://localhost:8080
    return raw


NORMALIZERS = {
    "date": norm_date, "money": norm_money, "phone": norm_phone,
    "email": norm_email, "url": norm_url,
}


def normalize(kind: str, raw: str):
    """패턴별 정규화 진입점. 실패는 None(예외를 삼키지 않는다 — 실패 자체가 데이터)."""
    return NORMALIZERS[kind](raw)
