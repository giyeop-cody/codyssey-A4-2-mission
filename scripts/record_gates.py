"""실측 reports에서 G1~G4를 계산한다. build_gates는 쓰기 없이 계산하고 실패 시 exit 1.

PASS 플래그만 믿지 않는다. test_report_integrity가 live 재계산과 저장 JSON을
별도로 대조한다. gate는 원문 전체 이해/공식 평가를 대신하지 않는다.
"""
from __future__ import annotations
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
PATTERNS = {"email", "phone", "date", "money", "url"}


def j(name):
    p=REP/name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def build_gates():
    ex,norm,lex,sen = (j(n) for n in ("extraction.json","normalization.json","lexicon.json","sentiment.json"))
    variants,failures,mis=(j(n) for n in ("variants.json","extraction_failures.json","misclassification.json"))
    gates={}
    if ex and variants and failures:
        per=ex["패턴별"]
        minimum=min(ex["코퍼스"]["패턴별_정답문장수"].values())
        variants_ok=all(len({r["변형"] for r in variants if r["pattern"]==p and r["pass"]
                            and r["got"]==r["gold"]})>=3 for p in PATTERNS)
        failures_ok=len(failures)>=5 and all(r["got"]!=r["gold"] and r["text"] and r["설명"] for r in failures)
        gates["G1"]={
            "value": " · ".join(f"{p} P={v['P']} R={v['R']} TP{v['TP']}/FP{v['FP']}/FN{v['FN']}" for p,v in per.items())
                     +f" · 문장 {ex['문장수']} · 패턴별 최소 {minimum} · 실제 변형 {sum(r['pass'] for r in variants)}/{len(variants)} · 한계 실패 {len(failures)}건",
            "pass": set(per)==PATTERNS and minimum>=10 and ex["문장수"]>=50
                    and isinstance(ex.get("FP"),list) and isinstance(ex.get("FN"),list)
                    and variants_ok and failures_ok,
            "how": "eval_extraction의 출현별 multiset + variant_report 실제 15입력 + failure_report 원문/gold/실측. 기본 코퍼스와 확장 한계는 분리."}
    else:
        gates["G1"]={"value":"추출/변형/실패 관측 보고서 누락","pass":False,"how":"python scripts/run_all.py"}
    if norm:
        rows=norm["표"]
        gates["G2"]={"value":f"정규화 {norm['일치']}/{len(rows)} 일치 · None {sum(r['value'] is None for r in rows)}건 · 0원/02/달력/URL 포트 회귀 포함",
                     "pass": bool(rows) and norm["일치"]==len(rows) and all(r["ok"] and r["value"]==r["expected"] for r in rows),
                     "how":"normalization_table: 패턴→정규화 실제 경로. 값 0을 None으로 세지 않음."}
    else:
        gates["G2"]={"value":"정규화 보고서 누락","pass":False,"how":"python scripts/run_all.py"}
    if lex:
        st=lex["사전통계"]
        gates["G3"]={"value":f"어휘 {st['어휘항목_수']} · 고유 표면형 {st['표면형_고유수']} · core {st['출처별']['core']['stems']}/domain {st['출처별']['domain']['stems']} · 무매칭 {lex['무매칭문장']}/{lex['전체문장']}",
                     "pass": st["표면형_고유수"]>=200 and st["어휘항목_수"]>=200
                             and st["출처별"].get("domain",{}).get("stems",0)>=30 and "무매칭비율" in lex,
                     "how":"stats는 중복 제외. 200단어 해석 위험을 보수적으로 제거하기 위해 서로 다른 어휘도 200개 이상 확보."}
    else:
        gates["G3"]={"value":"사전 보고서 누락","pass":False,"how":"python scripts/run_all.py"}
    if ex and sen and mis:
        rows=mis["표"]
        gates["G4"]={"value":f"추출 {ex['문장수']}문장 · 감성 {sen['전체_n']}건(이진 {sen['이진_n']}) · Accuracy {sen['이진_정확도']} · macro-F1 {sen['macro_F1']} · 실제 오분류 {len(rows)}건",
                     "pass": ex["문장수"]>=50 and sen["전체_n"]>=100 and len(rows)>=10
                             and len(rows)==sen["오답수"] and all(r["정답"]!=r["예측"] and r["원인"]!="미분류" for r in rows),
                     "how":"corpus 최소치 + misclassification의 원문/정답/예측/원인 관측. F1 평균 범위는 sentiment.json에서 명시."}
    else:
        gates["G4"]={"value":"추출/감성/오분류 보고서 누락","pass":False,"how":"python scripts/run_all.py"}
    return gates


def main():
    gates=build_gates()
    (REP/"gates.json").write_text(json.dumps(gates,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for name,g in gates.items():
        print(f"{name}: {'PASS' if g['pass'] else 'FAIL'} — {g['value']}")
    return 0 if all(g["pass"] for g in gates.values()) else 1


if __name__=="__main__":
    raise SystemExit(main())
