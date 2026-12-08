"""보너스 1 — 개인정보 탐지·마스킹 (주민등록번호, 카드번호, 전화, 이메일, 주소).

추출한 뒤 **가린다**. 실무에서는 '뽑는 것'보다 '안 보이게 하는 것'이 요구되는 경우가 많다(상담 로그).

유효성 검증(형식만 보던 1차 구현을 보완)
- 주민등록번호: 앞 6자리가 실제 날짜(성별 자리 1~8로 세기 결정, 윤년 포함)여야 마스킹한다.
  체크섬(가중치 2,3,4,5,6,7,8,9,2,3,4,5, mod 11)은 **보고만** 한다. 2020-10 이후 발급 번호는
  지역번호·체크섬 체계가 바뀌어 체크섬이 맞지 않아도 진짜일 수 있기 때문이다(과소 마스킹 방지).
- 카드번호: 13~19자리 + Luhn 체크섬이 맞을 때만 마스킹(전화·계좌번호 오탐 방지). 앞 4·뒤 4 자리만 남긴다.
- 주소: 시/군/구 + 도로명(…로/길 + 건물번호) 또는 지번(…동/리/가 + 번지) 구조일 때만.
  행정구역(시도·시군구·읍면)은 남기고 도로명·번지·동호수를 가린다.
- 전화/이메일: 정보추출 모듈(extractors)의 결과를 그대로 쓴다(같은 정규식·정규화 = 한 곳만 고치면 됨).

- 시군구 없이 쓴 주소는 'N동 N호'가 있을 때만 가린다(ADDRESS_UNIT).
한계: 시군구도 동·호도 없이 도로명만 쓴 경우('연남로 3길 41'), 영문 주소, 건물명만 쓴 경우를 놓친다.
마스킹은 되돌릴 수 없다. 원본이 필요하면 (원문, 마스킹본)을 함께 저장해야 한다.
"""
from __future__ import annotations

import re
from datetime import date

import extractors as EX

# ── 주민등록번호 ─────────────────────────────────────────────────────
# (\d{2})(\d{2})(\d{2}) = 생년월일, [-\s]? = 선택 구분자, ([1-8]) = 성별·세기, \d{6} = 나머지.
RRN = re.compile(r"(?<!\d)(\d{2})(\d{2})(\d{2})\s?[-–]?\s?([1-8])(\d{6})(?!\d)")
_CENTURY = {"1": 1900, "2": 1900, "5": 1900, "6": 1900, "3": 2000, "4": 2000, "7": 2000, "8": 2000}


def rrn_checksum_ok(digits: str) -> bool:
    w = [2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5]
    s = sum(int(d) * k for d, k in zip(digits[:12], w))
    return (11 - s % 11) % 10 == int(digits[12])


def rrn_valid_date(m) -> bool:
    yy, mm, dd, g = m.group(1), m.group(2), m.group(3), m.group(4)
    try:
        date(_CENTURY[g] + int(yy), int(mm), int(dd))
        return True
    except ValueError:
        return False


# ── 카드번호 ─────────────────────────────────────────────────────────
# 4자리 묶음 4개(구분자 '-'/공백 선택) 또는 15자리 아멕스 4-6-5. Luhn 으로 최종 확인.
# 앞뒤에 영숫자가 붙으면 거부: 실제 청원 URL 'AKR2017091114810000…' 의 16자리가 우연히 Luhn 을 통과해
# 카드로 가려진 오탐(외부 마스킹 검사 P050)을 관측하고 \d → \w 로 넓혔다.
CARD = re.compile(r"(?<![\w-])(?:\d{4}([- ]?)\d{4}\1\d{4}\1\d{4}(?:\1\d{1,3})?|\d{4}([- ]?)\d{6}\2\d{5})(?![\w-])")


def luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


# ── 주소 ─────────────────────────────────────────────────────────────
_SIDO = (r"(?:서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주|"
         r"충청북|충청남|전라북|전라남|경상북|경상남)(?:특별시|광역시|특별자치시|특별자치도|도|시)?")
# 행정구역 접두: (시도) + 시/군/구 1~2개 + (읍/면) — 이 부분은 남긴다.
_REGION = rf"(?:{_SIDO}\s*)?(?:[가-힣]{{1,6}}(?:시|군|구)\s*){{1,2}}(?:[가-힣]{{1,5}}(?:읍|면)\s+)?"
# 도로명: …로/길 (+ '3길' 같은 번길) + 건물번호(-부번). 지번: …동/리/가 + 번지(-부번).
_ROAD = r"[가-힣\d]{1,12}(?:로|길)(?:\s*\d{1,4}(?:번)?(?:길|로))?\s*\d{1,5}(?:-\d{1,4})?(?![\d가])"  # '을지로3가'는 지번
# '가'는 '종로1가'처럼 숫자 뒤에서만 지번 단위로 본다: 실제 청원 holdout2(Q064) '공군본부가 1989년'을
# '공군(군) + 본부가 1989(지번)'로 읽은 오탐을 관측하고 2026-12-08 수정(조사 '가'와 구별).
_JIBUN = r"(?:[가-힣\d]{1,10}(?:동|리)|[가-힣]{1,8}\d{1,2}가)\s*\d{1,5}(?:-\d{1,4})?(?:\s*번지)?"
# 상세: 동/호/층, 괄호 참고항목.
_DETAIL = r"(?:\s*,?\s*\d{1,4}\s*(?:동|호|층))*(?:\s*\([^)]{1,30}\))?"
ADDRESS = re.compile(rf"(?P<region>{_REGION})(?P<detail>(?:{_ROAD}|{_JIBUN}){_DETAIL})")


# 시군구 없이 쓴 상세 주소: (지번 'X1동 119-247') + (건물명 0~2어절) + 'N동 N호'.
# '동+호'가 함께 있으면 세대를 특정하는 강한 신호다. 실제 청원 H015 에서 놓친 표기를 보고 2026-12-08 추가.
# '2호선'·'3호기'·'5호차' 는 거부한다.
ADDRESS_UNIT = re.compile(
    r"(?:[가-힣]{1,6}\d?동\s*\d{1,5}(?:-\d{1,4})?\s*)?(?:[가-힣A-Za-z]{1,10}\s+){0,2}"
    r"\d{1,4}\s*동\s*\d{1,4}\s*호(?!선|기|차|실|봉)")


def _mask_address(m):
    return m.group("region") + "***"


# ── 통합 ─────────────────────────────────────────────────────────────
def _mask_phone(raw: str, value: str) -> str:
    parts = value.split("-")
    if len(parts) == 2:   # 8자리 전국대표번호 '1588-2588'(holdout3 R062 에서 예외로 중단되던 것을 3차에 수정)
        return f"{parts[0]}-****"
    head, mid, tail = parts
    return f"{head}-{'*' * len(mid)}-{tail}"


def _mask_email(raw: str, value: str) -> str:
    local, domain = value.split("@", 1)
    return local[0] + "***@" + domain


def detect(text: str):
    """[(start, end, type, masked, 메모)] — 겹치면 먼저 탐지된 것(주민번호>카드>주소>전화>이메일) 우선."""
    found = []

    def add(s, e, kind, masked, note=None):
        if any(not (e <= fs or s >= fe) for fs, fe, *_ in found):
            return
        found.append((s, e, kind, masked, note))

    for m in RRN.finditer(text):
        if rrn_valid_date(m):
            digits = "".join(m.groups())
            add(m.start(), m.end(), "rrn", m.group(1) + m.group(2) + m.group(3) + "-" + m.group(4) + "******",
                {"체크섬": "일치" if rrn_checksum_ok(digits) else "불일치(2020-10 이후 번호일 수 있음)"})
    for m in CARD.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and luhn_ok(digits):
            add(m.start(), m.end(), "card", digits[:4] + "-****-****-" + digits[-4:], {"Luhn": "일치"})
    for m in ADDRESS.finditer(text):
        add(m.start("detail"), m.end(), "address", "***", {"남긴 행정구역": m.group("region").strip()})
    for m in ADDRESS_UNIT.finditer(text):
        add(m.start(), m.end(), "address", "***", {"구조": "동·호(시군구 없음)"})
    for c in EX.extract(text):
        if c["type"] == "phone":
            add(*c["span"], "phone", _mask_phone(c["raw"], c["value"]))
        elif c["type"] == "email":
            add(*c["span"], "email", _mask_email(c["raw"], c["value"]))
    return sorted(found)


def mask_pii(text: str):
    """(마스킹된 문장, 탐지 목록)."""
    hits, out, cursor = [], [], 0
    for s, e, kind, masked, note in detect(text):
        out.append(text[cursor:s])
        out.append(masked)
        cursor = e
        hit = {"type": kind, "raw": text[s:e], "masked": masked}
        if note:
            hit["검증"] = note
        hits.append(hit)
    out.append(text[cursor:])
    return "".join(out), hits
