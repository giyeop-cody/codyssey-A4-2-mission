"""reports/*.json → reports/gates.json. 게이트 '통과'를 사람이 선언하지 않고 여기서 계산한다.

게이트 정의는 스캐폴드의 tests/test_gates.py 가 이미 정한 4개(G1~G4)를 따른다.
판정은 전부 **이 레포가 실행해서 만든 reports/*.json 의 값**으로만 내린다.
"""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
REP = ROOT / "reports"


def j(name):
    p = REP / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> None:
    ex = j("extraction.json")
    norm = j("normalization.json")
    lex = j("lexicon.json")
    sen = j("sentiment.json")
    gates: dict[str, dict] = {}

    # ── G1: 5패턴 P·R 표 + FP/FN 목록 ──────────────────────────────────
    if ex is None:
        gates["G1"] = {"value": "reports/extraction.json 없음 → 미실행", "pass": False,
                       "how": "python scripts/run_all.py"}
    else:
        per, missing = ex["패턴별"], [n for n in ex["코퍼스"]["패턴별_정답문장수"] if n not in ex["패턴별"]]
        ok_patterns = all(set(("P", "R", "F1", "TP", "FP", "FN")) <= set(v) for v in per.values())
        min_sent = min(ex["코퍼스"]["패턴별_정답문장수"].values())
        ok_min = min_sent >= 10
        # FP/FN '목록' 이 실제로 비어 있지 않은가 — 사례가 0건이면 목록도 0건일 수 있다(현재 FP=FN=0)
        lists_exist = isinstance(ex.get("FP"), list) and isinstance(ex.get("FN"), list)
        gates["G1"] = {
            "value": (" · ".join(f"{n} P={v['P']} R={v['R']} (TP {v['TP']}/FP {v['FP']}/FN {v['FN']})"
                                 for n, v in per.items())
                      + f" · 문장 {ex['코퍼스']['문장수']} · 패턴별 최소 정답문장 {min_sent} · "
                        f"FP목록 {len(ex['FP'])}건 FN목록 {len(ex['FN'])}건"),
            "pass": bool(ok_patterns and not missing and ok_min and lists_exist),
            "how": "src/evaluate.py::eval_extraction — 74문장 gold 와 정규화 값 1:1 비교, FP/FN 은 원문까지 저장",
        }

    # ── G2: 정규화 케이스 표(전→후, 실패는 None) ───────────────────────
    if norm is None:
        gates["G2"] = {"value": "reports/normalization.json 없음 → 미실행", "pass": False,
                       "how": "python scripts/run_all.py"}
    else:
        rows = norm["표"]
        none_rows = [r for r in rows if r["value"] is None]
        why = {r["why"] for r in none_rows}
        gates["G2"] = {
            "value": f"{len(rows)}케이스 중 {norm['일치']} 일치 · None {len(none_rows)}건("
                     f"{', '.join(sorted(why)) if why else '없음'}) · "
                     f"예: " + ", ".join(f"{r['raw']}→{r['value']}" for r in rows[:3]) + " / "
                     + ", ".join(f"{r['raw']}→None" for r in none_rows[:3]),
            "pass": bool(norm["일치"] == len(rows) and len(none_rows) >= 3),
            "how": "src/extractors.py::normalization_table — 패턴→정규화 2단을 그대로 밟아 None 의 이유도 구분",
        }

    # ── G3: 사전 어간+활용형 크기·커버리지 명시 ────────────────────────
    if lex is None:
        gates["G3"] = {"value": "reports/lexicon.json 없음 → 미실행", "pass": False,
                       "how": "python scripts/run_all.py"}
    else:
        st = lex["사전통계"]
        gates["G3"] = {
            "value": (f"표면형 {st['표면형_수']}개(명세 ≥200) · 어간 {st['어간_수']}개 "
                      f"(core {st['출처별']['core']['stems']}/domain {st['출처별']['domain']['stems']}) · "
                      f"허용꼬리 {st['허용꼬리_수']}개 · 코퍼스 무매칭 문장 {lex['무매칭문장']}/{lex['전체문장']}"
                      f"({lex['무매칭비율']})"),
            "pass": bool(st["표면형_수"] >= 200 and st["어간_수"] > 0
                         and st["출처별"].get("domain", {}).get("stems", 0) >= 30
                         and "무매칭비율" in lex),
            "how": "src/lexicon.py::stats + src/evaluate.py::lexicon_coverage — 크기와 커버리지를 같이 적는다"
                   "(크기만 적는 것은 '많으면 좋다'는 착시를 만든다)",
        }

    # ── G4: 명세 최소치 — 문장 ≥50, 라벨 ≥100 ─────────────────────────
    if ex is None or sen is None:
        gates["G4"] = {"value": "reports/extraction.json · sentiment.json 필요", "pass": False,
                       "how": "python scripts/run_all.py"}
    else:
        n_sent = ex["코퍼스"]["문장수"]
        n_lab = sen["전체_n"]
        n_bin = sen["이진_n"]
        gates["G4"] = {
            "value": f"추출 테스트 문장 {n_sent}(≥50) · 감성 레이블 {n_lab}(≥100, 이진 {n_bin}+중립 {n_lab - n_bin}) "
                     f"· 정확도 {sen['이진_정확도']} · macro-F1 {sen['macro_F1']} · 오분류 {sen['오답수']}건(≥10 수집)",
            "pass": bool(n_sent >= 50 and n_lab >= 100 and sen["오답수"] >= 10),
            "how": "src/corpus_extract.py(74문장) · src/corpus_sentiment.py(120건) — "
                   "오분류 10건 이상 수집까지 포함(명세 3-5)",
        }

    (REP / "gates.json").write_text(json.dumps(gates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for k, v in gates.items():
        print(f"{k}: {'PASS' if v['pass'] else 'FAIL'} — {v['value'][:150]}")


if __name__ == "__main__":
    main()
