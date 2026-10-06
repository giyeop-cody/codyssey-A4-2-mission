"""보너스 1 — 개인정보 마스킹.

추출한 뒤 **가린다**. 정보추출 미션에서 마스킹이 붙는 이유는 실무에서 '뽑는 것'보다
'안 보이게 하는 것'이 요구되는 경우가 많기 때문이다(고객 문의 로그·상담 기록).

주의(과장 금지)
- 여기 있는 패턴은 **형식**만 본다. 실제 주민번호의 유효성(생년월일·체크섬)이나
  카드번호의 Luhn 검증은 하지 않는다 → '형식이 비슷한 숫자'도 마스킹될 수 있다.
- 마스킹은 되돌릴 수 없다. 원본 보존이 필요하면 (원문, 마스킹본) 을 함께 저장해야 한다.
"""
from __future__ import annotations

import re

from normalizers import _DIGITS as _digits_re

MASK_PATTERNS = {
    "rrn": (re.compile(r"\d{6}-?[1-8]\d{6}"), lambda s: s[:6] + "-" + "*" * 7),
    "card": (re.compile(r"(?:\d{4}[- ]?){3}\d{4}"), lambda s: s[:4] + "-****-****-" + s[-4:]),
    "phone": (re.compile(r"0(?:1[016789]|2|3[1-3]|4[1-9]|5[1-5]|6[1-4]|70)[-.\s]?\d{3,4}[-.\s]?\d{4}"),
              lambda s: s[:3] + "-****-" + s[-4:] if len(_digits_re.sub("", s)) == 11
              else s[:2] + "-***-" + s[-4:]),
    "email": (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"),
              lambda s: s[0] + "***@" + s.split("@")[1]),
}

ORDER = ("rrn", "card", "phone", "email")      # 긴 것·엄격한 것부터


def mask_pii(text: str):
    """(마스킹된 문장, 탐지 목록)."""
    out, hits = text, []
    for name in ORDER:
        rx, fn = MASK_PATTERNS[name]

        def _sub(m, _n=name, _f=fn):
            masked = _f(m.group())
            hits.append({"type": _n, "raw": m.group(), "masked": masked})
            return masked

        out = rx.sub(_sub, out)
    return out, hits
