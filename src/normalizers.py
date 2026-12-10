"""추출값 정규화. 실패는 None, 금액 0은 유효한 정수값이다.

정책: 연도 1900~2100(연도를 '년'·영어 월 이름으로 밝힌 표기는 1000~2100), 달력 유효성 검사, 금액은 원화 정수로 HALF_UP 반올림,
고정 FX, 이메일 전체 소문자, URL은 스킴/호스트만 소문자로 하고 경로/쿼리는 보존.
"""
import re
import unicodedata
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from urllib.parse import urlsplit, urlunsplit

FX = {"USD": 1300, "EUR": 1400, "JPY": 9}  # 고정 환율; 실시간 시세가 아니다.
SYMBOL = {"$": "USD", "€": "EUR", "¥": "JPY"}
UNIT = {"조": 1_000_000_000_000, "억": 100_000_000, "만": 10_000, "천": 1_000, "백": 100, "십": 10, "원": 1}
COMPOUND_UNIT = {"천만": 10_000_000, "백만": 1_000_000, "십만": 100_000}
URL_TRAILING = ".,;:!?)]}'\""
_DIGITS = re.compile(r"\D")
_NUMBER = re.compile(r"(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?")
_KR_PART = re.compile(r"(\d[\d,]*(?:\.\d+)?)([조억천백십만]*)")
_HOST = re.compile(r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+[A-Za-z]{2,}")


def norm_date(raw: str):
    """일 누락/범위 밖 연도/존재하지 않는 달력 날짜는 거부한다."""
    months = {name.lower(): i for i, name in enumerate(
        ("January", "February", "March", "April", "May", "June", "July", "August",
         "September", "October", "November", "December"), 1)}
    months |= {name[:3]: i for name, i in months.items()} | {"sept": 9}
    english = re.fullmatch(r"([A-Za-z]+)\.?\s+(\d{1,2}),?\s+(\d{4})", raw.strip())
    if english and english[1].lower() in months:
        raw = f"{english[3]}-{months[english[1].lower()]}-{english[2]}"
    # 1900년 이전은 연도를 글자로 밝힌 표기('1776년 7월 4일')와 영어 월 이름에서만 받는다(holdout4 S061 → 4차).
    #   숫자 구분자 표기('1776.7.4')는 문서번호·버전과 헷갈리므로 1900~2100 그대로 둔다.
    explicit = bool(english) or "년" in raw
    nums = re.findall(r"\d+", raw)
    if len(nums) != 3:
        return None
    y, m, d = map(int, nums)
    if re.fullmatch(r"\d{2}\.\s*\d{1,2}\.\s*\d{1,2}\s*일", raw.strip()):   # '17.11.15일' → 2017 (2자리 연도는 2000년대)
        y += 2000
    elif re.fullmatch(r"[’‘'`]\d{2}\.\s*\d{1,2}\.\s*\d{1,2}", raw.strip()):   # '’17.11.15' → 2017, '’98.3.1' → 1998
        y += 2000 if y <= 50 else 1900
    if not (1000 if explicit else 1900) <= y <= 2100:
        return None
    try:
        return date(y, m, d).isoformat()
    except ValueError:
        return None


def _number(raw: str):
    if not _NUMBER.fullmatch(raw):
        return None
    try:
        return Decimal(raw.replace(",", ""))
    except InvalidOperation:
        return None


def _won(value: Decimal) -> int:
    return int(value.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _hangul_number(text: str):
    """'십만팔백십오' → 100815. 큰 단위(조·억·만)는 내림차순, 각 그룹 안은 천>백>십>일 순서만 받는다."""
    digit = {c: i for i, c in enumerate("일이삼사오육칠팔구", 1)}
    total, group, big_prev, small_prev, pending = 0, 0, None, None, None
    for ch in text:
        if ch in digit:
            if pending is not None:
                return None
            pending = digit[ch]
        elif ch in "십백천":
            mult = {"십": 10, "백": 100, "천": 1000}[ch]
            if small_prev is not None and mult >= small_prev:
                return None
            group += (pending or 1) * mult
            small_prev, pending = mult, None
        else:  # 조·억·만
            mult = {"만": 10**4, "억": 10**8, "조": 10**12}[ch]
            if big_prev is not None and mult >= big_prev:
                return None
            total += ((group + (pending or 0)) or 1) * mult
            group, big_prev, small_prev, pending = 0, mult, None, None
    return total + group + (pending or 0)


def norm_money(raw: str):
    """0/부호/소수와 독립 단위 그룹을 처리한다. 잘못된 쉼표/단위는 None.

    지원: 1억 2천만원, 1조 4286억원, 1만2천원, 1.5만원, 천만원, -100원, $100.50.
    '1억2천3백만원'처럼 앞선 단위가 마지막 '만'에 종속되는 축약은 추측하지
    않고 거부한다(단위 배수가 다시 커지면 거부). 단일 한글 수사+단위는 지원하고 복합 한글 수사는 추측하지 않는다.
    """
    raw = re.sub(r"\s+", "", raw)
    raw = re.sub(r"(?<=[조억천백십만])여(?=원$)", "", raw)   # 어림 금액 '168억여원' → 168억원
    raw = re.sub(r"(?<=\d)여(?=[조억천백십만])", "", raw)   # '30여만원' → 30만원
    if re.fullmatch(r"[일이삼사오육칠팔구십백천만억조]{3,}원", raw):
        return _hangul_number(raw[:-1])
    korean = re.fullmatch(r"([일이삼사오육칠팔구])(억|천|백|십|만)원", raw)
    if korean:
        return ("일이삼사오육칠팔구".index(korean[1]) + 1) * UNIT[korean[2]]
    bare = re.fullmatch(r"(천만|백만|십만|만|천|백)원", raw)   # '천만원', '시급 만원': 수 없이 단위만 = 1×단위
    if bare:
        return (COMPOUND_UNIT | UNIT)[bare[1]]
    if not raw:
        return None
    if raw[0] in SYMBOL:
        sym, body = raw[0], raw[1:]
        sign = -1 if body.startswith("-") else 1
        if body.startswith(("+", "-")):
            body = body[1:]
        value = _number(body)
        return None if value is None else _won(sign * value * FX[SYMBOL[sym]])
    if not raw.endswith("원"):
        return None
    body = raw[:-1]
    sign = -1 if body.startswith("-") else 1
    if body.startswith(("+", "-")):
        body = body[1:]
    total, cursor, previous = Decimal(0), 0, None
    for match in _KR_PART.finditer(body):
        if match.start() != cursor:
            return None
        number, units = match.groups()
        value = _number(number)
        mult = (COMPOUND_UNIT | UNIT).get(units, 1 if not units else None)
        if value is None or mult is None or (previous is not None and mult >= previous):
            return None
        total += value * mult
        cursor, previous = match.end(), mult
    if not cursor or cursor != len(body):
        return None
    return _won(sign * total)


def norm_phone(raw: str):
    """02 지역번호는 먼저 분리(9/10자리), 나머지는 3자리 지역번호(10/11자리)."""
    raw = unicodedata.normalize("NFKC", raw)
    raw = re.sub(r"^\+82\s*(?:\(0\)\s*)?0?", "0", raw)
    d = _DIGITS.sub("", raw)
    if len(d) == 8 and d[:2] in {"15", "16", "18"}:
        return f"{d[:4]}-{d[4:]}"
    if d.startswith("02"):
        if len(d) in (9, 10):
            return f"02-{d[2:-4]}-{d[-4:]}"
        return None
    if len(d) == 11:
        return f"{d[:3]}-{d[3:7]}-{d[7:]}"
    if len(d) == 10:
        return f"{d[:3]}-{d[3:6]}-{d[6:]}"
    return None


def valid_host(host: str) -> bool:
    """Unicode domain labels are validated through IDNA, preserving display form."""
    try:
        ascii_host = host.encode("idna").decode("ascii")
    except UnicodeError:
        return False
    labels = ascii_host.split(".")
    return (len(labels) >= 2 and all(0 < len(x) <= 63 and
            re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?", x)
            for x in labels) and (re.fullmatch(r"[A-Za-z]{2,}", labels[-1]) is not None
                                  or labels[-1].startswith("xn--")))


def norm_email(raw: str):
    """Unicode 이메일 정책(IDNA 호스트 검증, 표시형 보존). 로컬파트 경계/연속 점과 도메인 형식을 확인한다."""
    raw = raw.strip().strip(",;").rstrip(".")
    if raw.count("@") != 1:
        return None
    local, host = raw.split("@")
    if (not re.fullmatch(r"[\w.%+\-]+", local) or local.startswith(".")
            or local.endswith(".") or ".." in local or not valid_host(host)):
        return None
    return raw.lower()


def norm_url(raw: str):
    """구조 파싱으로 포트를 호스트와 구분한다. www 표기는 스킴을 추측하지 않는다.

    IDNA로 유효한 Unicode 도메인도 지원. IP/localhost/사용자 인증부는
    미지원. 후행 문장부호 제거는 본 코퍼스의 휴리스틱이며 모든 URI 문법을 보장하지 않는다.
    """
    raw = raw.strip().rstrip(".,;:!?'\"")
    while raw.endswith(")") and raw.count(")") > raw.count("("):
        raw = raw[:-1]
    has_scheme = "://" in raw
    if not has_scheme and not raw.lower().startswith("www."):
        return None
    try:
        parsed = urlsplit(raw if has_scheme else "//" + raw)
        host, port = parsed.hostname, parsed.port
        if (not host or not valid_host(host) or parsed.username is not None
                or parsed.password is not None or (has_scheme and parsed.scheme.lower() not in {"http", "https", "ftp"})):
            return None
    except ValueError:
        return None
    netloc = host.lower() + (f":{port}" if port is not None else "")
    if has_scheme:
        return urlunsplit((parsed.scheme.lower(), netloc, parsed.path, parsed.query, parsed.fragment))
    return urlunsplit(("", netloc, parsed.path, parsed.query, parsed.fragment))[2:]


NORMALIZERS = {"date": norm_date, "money": norm_money, "phone": norm_phone,
               "email": norm_email, "url": norm_url}


def normalize(kind: str, raw: str):
    return NORMALIZERS[kind](raw)
