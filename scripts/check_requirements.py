"""A4-2 요구 조항 자가채점 — 통과 못 하면 exit 1 (푸시·제출 전 게이트).

A2-1 의 교훈을 그대로 따른다:
- **[원문] 태그**: 미션 원문 조항을 **값으로** 판정한다(파일 존재·키워드 presence 로 대체하지 않는다).
- **[자체] 태그**: 이 레포가 세운 재현·문서 규칙.
- 리포트 JSON 이 없으면 조용히 건너뛰지 않고 **FAIL** 로 센다(누락이 통과로 흡수되는 경로 차단).
- 형태 검사(키워드 presence)의 강도 한계를 마지막 줄에 적는다.
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
REP, FIG = ROOT / "reports", ROOT / "figures"
sys.path.insert(0, str(ROOT / "src"))

results: list[tuple[str, str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "", spec: bool = False) -> None:
    results.append(("[원문]" if spec else "[자체]", name, bool(ok), detail))


def jload(name: str):
    p = REP / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> int:
    results.clear()
    import evaluate as EV
    import run_all as RA
    ex, norm, lex = jload("extraction.json"), jload("normalization.json"), jload("lexicon.json")
    sen, mis, abl = jload("sentiment.json"), jload("misclassification.json"), jload("ablation.json")
    rvs, rob = jload("rule_vs_stat.json"), jload("robustness.json")
    sw, gates = jload("sweeps.json"), jload("gates.json")
    variants, failures = jload("variants.json"), jload("extraction_failures.json")

    for n, o in [("extraction.json", ex), ("normalization.json", norm), ("lexicon.json", lex),
                 ("sentiment.json", sen), ("misclassification.json", mis), ("ablation.json", abl),
                 ("rule_vs_stat.json", rvs), ("robustness.json", rob), ("sweeps.json", sw)]:
        if o is None:
            check(f"reports/{n} 존재", False, "없음 → python scripts/run_all.py", spec=True)

    # ══ [원문] 미션 원문 조항 ════════════════════════════════════════════
    if ex:
        pats = ["email", "phone", "date", "money", "url"]
        check("요구1-1 5개 패턴 추출(email/phone/date/money/url)",
              set(pats) <= set(ex["패턴별"]), f"{sorted(ex['패턴별'])}", spec=True)
        actual_variants = EV.variant_report()
        check("요구1-2 패턴별 3가지 이상 변형",
              all(len({r["변형"] for r in actual_variants if r["pattern"] == p and r["pass"]}) >= 3 for p in pats),
              f"실제 변형 입력 {sum(r['pass'] for r in actual_variants)}/{len(actual_variants)} 통과; TP 개수로 대신하지 않음", spec=True)
        check("요구3-1 테스트 문장 50개 이상",
              ex["코퍼스"]["문장수"] >= 50, f"{ex['코퍼스']['문장수']}문장", spec=True)
        check("요구3-1 패턴별 10문장 이상",
              min(ex["코퍼스"]["패턴별_정답문장수"].values()) >= 10,
              str(ex["코퍼스"]["패턴별_정답문장수"]), spec=True)
        check("요구3-1 패턴별 정밀도·재현율 계산",
              all({"P", "R"} <= set(ex["패턴별"][p]) for p in pats), "P·R 전 패턴 존재", spec=True)
        import evaluate as EV  # noqa: PLC0415
        types = EV.failure_report()
        md01 = (REP / "01_extraction.md").read_text(encoding="utf-8") if (REP / "01_extraction.md").exists() else ""
        check("요구3-2 실패 사례 5건 이상 유형 분류",
              len(types) >= 5 and all(t["got"] != t["gold"] and t["text"] and t["설명"] and t["유형"] in md01 for t in types),
              f"실제 실패 {len(types)}건(원문/gold/실측/원인): " + ", ".join(sorted({t["유형"] for t in types})), spec=True)

    if norm:
        rows = {r["raw"]: r for r in norm["표"]}
        check("요구1-3 날짜 ISO 8601 정규화",
              rows.get("2024년 3월 15일", {}).get("value") == "2024-03-15"
              and rows.get("2024/03/15", {}).get("value") == "2024-03-15",
              f"2024년 3월 15일 → {rows.get('2024년 3월 15일', {}).get('value')}", spec=True)
        check("요구1-3 금액 정수 정규화",
              rows.get("1억 2천만원", {}).get("value") == 120_000_000
              and isinstance(rows.get("10,000원", {}).get("value"), int),
              f"1억 2천만원 → {rows.get('1억 2천만원', {}).get('value')}", spec=True)
        check("요구1-3 전화번호 하이픈 통일",
              rows.get("01012345678", {}).get("value") == "010-1234-5678",
              f"01012345678 → {rows.get('01012345678', {}).get('value')}", spec=True)
        check("정규화 실패는 None 으로 드러낸다",
              any(r["value"] is None for r in norm["표"]),
              f"None {sum(1 for r in norm['표'] if r['value'] is None)}건", spec=True)

    if lex:
        st = lex["사전통계"]
        check("요구2-1 감성 사전 200단어 이상",
              st["표면형_고유수"] >= 200, f"고유 표면형 {st['표면형_고유수']}개 / 어휘 {st['어휘항목_수']}개", spec=True)
        check("요구2-1 도메인 특화 단어 30개 이상(데이터 준비 체크리스트)",
              st["출처별"].get("domain", {}).get("stems", 0) >= 30,
              f"domain 어간 {st['출처별'].get('domain', {}).get('stems', 0)}개", spec=True)

    # 감성 함수 동작 검사(값으로 판정)
    try:
        import sentiment as ST
        cfg = ST.Cfg()
        s_neg = ST.score("좋지 않다", cfg)
        s_emph = ST.score("매우 좋다", cfg)
        s_plain = ST.score("좋다", cfg)
        s_dbl = ST.score("나쁘지 않다", cfg)
        check("요구2-2 감성 점수 계산 함수", isinstance(s_neg["score"], float),
              f"'좋지 않다' → {s_neg['score']}", spec=True)
        check("요구2-3 부정어 처리('좋지 않다'→부정)",
              s_neg["label"] == -1 and s_neg["score"] < 0,
              f"'좋지 않다' 점수 {s_neg['score']} → 라벨 {s_neg['label']}", spec=True)
        check("요구2-4 강조어 처리('매우 좋다' > '좋다')",
              s_emph["score"] > s_plain["score"],
              f"'매우 좋다' {s_emph['score']} > '좋다' {s_plain['score']}", spec=True)
        check("요구2-5 이중부정 단일 패턴('나쁘지 않다'→긍정)",
              s_dbl["label"] > 0, f"'나쁘지 않다' 점수 {s_dbl['score']} → 라벨 {s_dbl['label']}", spec=True)
    except Exception as exc:  # pragma: no cover
        check("감성 함수 동작 검사", False, f"import/실행 실패: {exc}", spec=True)

    if sen:
        check("요구3-3 레이블 데이터 100개 이상", sen["전체_n"] >= 100,
              f"{sen['전체_n']}건(이진 {sen['이진_n']})", spec=True)
        check("요구3-3 정확도·F1 산출",
              isinstance(sen["이진_정확도"], float) and isinstance(sen["macro_F1"], float),
              f"정확도 {sen['이진_정확도']} · macro-F1 {sen['macro_F1']}", spec=True)
        check("요구3-5 오분류 사례 10건 이상 + 원인 분석",
              sen["오답수"] >= 10 and bool(mis and mis["원인별"]),
              f"오분류 {sen['오답수']}건 · 원인 {mis['원인별'] if mis else '없음'}", spec=True)
    if abl:
        check("요구3-4 부정어/강조어 규칙 적용 전후 비교",
              any(r["설정"].startswith("A0") for r in abl["표"]) and len(abl["표"]) >= 4,
              f"{len(abl['표'])}개 설정 비교 · 오답 교체 기록 = {abl['오답_교체_있음']}", spec=True)

    # ══ [자체] 재현·문서 규칙 ═══════════════════════════════════════════
    readme = (ROOT / "README.md").read_text(encoding="utf-8") if (ROOT / "README.md").exists() else ""
    check("run_all 단일 커맨드", (ROOT / "scripts" / "run_all.py").exists(), "scripts/run_all.py")
    check("gates.json 4개 게이트", bool(gates) and set(gates) == {"G1", "G2", "G3", "G4"},
          str(sorted(gates)) if gates else "없음")
    check("게이트 전부 PASS", bool(gates) and all(v["pass"] for v in gates.values()),
          ", ".join(f"{k}={'PASS' if v['pass'] else 'FAIL'}" for k, v in (gates or {}).items()))
    check("그림 4장 존재", len(sorted(FIG.glob("*.png"))) >= 4, str(sorted(p.name for p in FIG.glob("*.png"))))
    check("데이터(csv) 미커밋 규칙",
          "*.csv" in (ROOT / ".gitignore").read_text(encoding="utf-8"), ".gitignore")
    check("README 에 실행 방법", "실행" in readme, "")
    check("README 에 갭 표(명세 미달 공개)", "갭 표" in readme, "")
    check("README 에 정책 상수(FX) 명시", "1300" in readme, "환율 상수를 숨기면 임의 조작이 된다")
    check("README 에 1.000 수치의 한계 서술", "함께 만들" in readme or "같은 사람" in readme,
          "코퍼스와 규칙을 함께 만든 사실을 적는다")
    check("강건성(섭동) 실험 포함", bool(rob) and len(rob["표"]) >= 5,
          f"{len(rob['표']) if rob else 0}개 섭동")
    check("부정 창·임계값 스윕 포함", bool(sw) and "부정창" in sw and "중립임계값" in sw, "")
    mk, asp, ext = jload("masking.json"), jload("aspect.json"), jload("external.json")
    kinds = {h["type"] for r in (mk or {}).get("표", []) for h in r["탐지"]}
    check("보너스 1 마스킹: 주민번호·카드·주소 + 실데이터 누출 0",
          {"rrn", "card", "address"} <= kinds and bool(ext)
          and ext["보너스1_마스킹_실데이터"]["마스킹_후_다시_추출된_연락처(누출)"] == 0, f"유형 {sorted(kinds)}")
    sizes = {r["학습데이터"] for r in ext["보너스2_규칙vsTFIDF"]["TF-IDF+LR"]} if ext else set()
    check("보너스 2 규칙 vs TF-IDF 동일 데이터 10/100/1000", bool(rvs) and {10, 100, 1000} <= sizes,
          f"학습 크기 {sorted(sizes)}")
    check("보너스 3 Aspect 정량 평가(정답 세트)", bool(asp) and len(asp.get("평가(자체 사전)", {})) == 3, "")
    check("외부 실제 데이터 평가(청원 holdout4·NSMC·쇼핑 리뷰) 포함", bool(ext) and ext["추출_holdout4(최종 독립)"]["문장수"] >= 100
          and ext["감성_NSMC"]["test_표본"] >= 1000 and ext["감성_쇼핑리뷰(고객 도메인)"]["test_표본"] >= 1000, "")

    # 저장된 PASS/숫자와 현재 구현을 동시에 의심한다.
    check("추출 보고서 live 일치", bool(ex) and ex == RA.extraction_record())
    check("정규화 보고서 live 일치", bool(norm) and norm["표"] == EX_TABLE())
    check("실제 변형/실패 보고서 live 일치", variants == EV.variant_report() and failures == EV.failure_report())
    fresh = EV.eval_sentiment()
    check("감성/오분류/Ablation live 일치", bool(sen) and all(sen.get(k) == v for k,v in fresh.items())
          and mis == EV.misclassification_report(fresh) and abl == EV.eval_ablation())
    import lexicon as LX
    check("사전 보고서 live 일치", bool(lex) and lex["사전통계"] == LX.stats())
    check("활용형 이외 어휘도 200 이상(보수적 자체 기준)", LX.stats()["어휘항목_수"] >= 200,
          "원문이 어간 200을 명시했다는 뜻은 아님. 해석 위험을 제거하기 위한 보완")
    import record_gates as RG
    check("저장 게이트와 재계산 일치", gates == RG.build_gates())

    spec_res = [r for r in results if r[0] == "[원문]"]
    self_res = [r for r in results if r[0] == "[자체]"]
    for tag, name, ok, detail in results:
        print(f"{'OK ' if ok else 'FAIL'} {tag} {name}" + (f" — {detail}" if detail else ""))
    ns, ys = sum(1 for r in spec_res if r[2]), sum(1 for r in self_res if r[2])
    print(f"\n원문 {ns}/{len(spec_res)} · 자체 {ys}/{len(self_res)}")
    print("※ [자체] 중 'README 에 …' 류는 문서 형태 검사다. 값 검사가 아니므로 강도는 약하다 — "
          "같은 항목의 값 판정은 [원문] 태그에서 한다.")
    return 0 if (ns == len(spec_res) and ys == len(self_res)) else 1


def EX_TABLE():
    import extractors
    return extractors.normalization_table()


if __name__ == "__main__":
    raise SystemExit(main())
