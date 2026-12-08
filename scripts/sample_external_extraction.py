"""실제 청원 원문에서 정보추출 외부 평가 문장을 결정론적으로 뽑는다.

표본 선택은 **시스템 정규식을 쓰지 않는 느슨한 트리거**로 한다(시스템이 잡는 것만 뽑는 편향 방지).
SETS:
- dev  (2017-09, P001~P150): 트리거별 25 + 음성 후보 25. 첫 외부 평가 후 금액 규칙 개선에 사용 → 더 이상 독립 아님.
- holdout (2017-11, H001~H100): 트리거별 16 + 음성 후보 20. 규칙 개선 **후** 새로 뽑아 주석, 이후 규칙 수정 금지.
- holdout2 (2017-12, Q001~Q100): holdout 실패 2건(괄호 지역번호, '17.11.15일')과 '만원 버스'를 고친 **후** 새로 뽑아
  주석. holdout 은 이 수정으로 독립성을 잃었다.
- holdout3 (2018-01, R001~R100): holdout2 실패 4건(범위·어림 금액)을 고친 **후** 새로 뽑아 주석. 1회 평가(F1 0.919) 뒤 실패를 고쳐 독립 아님.
- holdout4 (2018-02, S001~S100): holdout3 실패(한글 수사·아포스트로피 연도·범위 등)를 고친 **후** 새로 뽑아 주석. 1회 평가(F1 0.974).
  마지막 세트로 정했으나, 사용자 요청으로 실패 3건(혼합 로컬파트 이메일·약어 월·1900년 이전)을 고쳐 독립 아님.
- holdout5 (2018-03, T001~T100): holdout4 실패를 고친 **후** 새로 뽑아 주석. 최종 독립 평가.
gold 는 이 스크립트 출력만 보고(추출기 실행 전) annotations/ 에 사람이 작성했다.

    python scripts/sample_external_extraction.py [dev|holdout]   # 표본 목록 출력(JSON)
"""
from __future__ import annotations

import json
import random
import re
import sys
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import external_data as XD  # noqa: E402

SEED = 20261208
SETS = {
    "dev": dict(source="petitions_2017-09", per_trigger=25, negatives=25, prefix="P"),
    "holdout": dict(source="petitions_2017-11", per_trigger=16, negatives=20, prefix="H"),
    "holdout2": dict(source="petitions_2017-12", per_trigger=16, negatives=20, prefix="Q"),
    "holdout3": dict(source="petitions_2018-01", per_trigger=16, negatives=20, prefix="R"),
    "holdout4": dict(source="petitions_2018-02", per_trigger=16, negatives=20, prefix="S"),
    "holdout5": dict(source="petitions_2018-03", per_trigger=16, negatives=20, prefix="T"),
}
MAX_LEN = 300
TRIGGERS = {
    "email": re.compile(r"@"),
    "url": re.compile(r"https?:|www\.", re.I),
    "phone": re.compile(r"\d{2,4}\D{0,3}\d{3,4}\D{0,3}\d{4}"),
    "date": re.compile(r"\d{2,4}\s*(?:년|[./-])\s*\d{1,2}"),
    "money": re.compile(r"\d\s*(?:원|만|억|천|달러)|[$₩]\s*\d|[일이삼사오육칠팔구십백천만억]+\s*원"),
}
SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def sentences(source):
    """(petition_index, sentence_index, text). 청원 = 제목 + 본문."""
    rows = XD.load_petitions(XD.fetch(source))
    for pi, row in enumerate(rows):
        text = (row.get("title") or "") + "\n" + (row.get("content") or "")
        for si, s in enumerate(t.strip() for t in SPLIT.split(text)):
            if 5 <= len(s) <= MAX_LEN:
                yield pi, si, s


def sample(name="dev"):
    cfg = SETS[name]
    pools = {k: [] for k in TRIGGERS}
    negatives = []
    seen = set()
    for pi, si, s in sentences(cfg["source"]):
        if s in seen:
            continue
        seen.add(s)
        hit = [k for k, rx in TRIGGERS.items() if rx.search(s)]
        for k in hit:
            pools[k].append((pi, si, s))
        if not hit and re.search(r"\d", s):
            negatives.append((pi, si, s))
    rng = random.Random(SEED)
    chosen, used = [], set()
    for k in TRIGGERS:
        cands = [c for c in pools[k] if (c[0], c[1]) not in used]
        for c in rng.sample(cands, min(cfg["per_trigger"], len(cands))):
            used.add((c[0], c[1]))
            chosen.append({"id": f"{cfg['prefix']}{len(chosen) + 1:03d}", "trigger": k, "petition": c[0], "sentence": c[1], "text": c[2]})
    for c in rng.sample(negatives, cfg["negatives"]):
        chosen.append({"id": f"{cfg['prefix']}{len(chosen) + 1:03d}", "trigger": "digits_only", "petition": c[0], "sentence": c[1], "text": c[2]})
    return chosen, {k: len(v) for k, v in pools.items()} | {"digits_only": len(negatives)}


def load_sample(name="dev"):
    """id → text. 평가 시 gold 의 text_sha256 으로 같은 문장인지 확인한다."""
    chosen, _ = sample(name)
    return {c["id"]: c for c in chosen}


if __name__ == "__main__":
    chosen, pool_sizes = sample(sys.argv[1] if len(sys.argv) > 1 else "dev")
    print(json.dumps({"pool_sizes": pool_sizes, "sample": chosen}, ensure_ascii=False, indent=1))
