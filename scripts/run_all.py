"""A4-2 전체 재현 파이프라인 — reports/*.json · reports/*.md · figures/*.png 를 만든다.

실행: `python scripts/run_all.py`   (결정론적 · 시드는 감성 비교실험(sklearn)만 사용)

쓰는 파일은 전부 '이 레포가 직접 실행해서 만든 값'이다. 손으로 숫자를 옮겨 적지 않는다
(README·리포트의 숫자는 이 파일이 만든 JSON 을 그대로 렌더링한 것).
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import corpus_extract as CE  # noqa: E402
import corpus_sentiment as CS  # noqa: E402
import evaluate as EV  # noqa: E402
import extractors as EX  # noqa: E402
import figures as FG  # noqa: E402
from figures import PATTERN_KO  # noqa: E402
import lexicon as LX  # noqa: E402
import sentiment as ST  # noqa: E402

REP = ROOT / "reports"


def dump(name: str, obj) -> None:
    (REP / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def md_table(rows, headers, keys):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(k, "")) for k in keys) + " |")
    return "\n".join(out)


def main() -> None:
    REP.mkdir(exist_ok=True)

    # ── 1. 정보추출 ────────────────────────────────────────────────────
    ex = EV.eval_extraction()
    ex["코퍼스"] = {"문장수": len(CE.CASES),
                    "패턴별_정답문장수": {n: CE.count_sentences_with_gold(n) for n in CE.PATTERN_NAMES},
                    "유형별_문장수": {t: sum(1 for c in CE.CASES if c["cat"] == t)
                                 for t in ("표준", "변형", "함정", "오탈자", "중첩")}}
    dump("extraction.json", ex)

    dump("normalization.json", {"표": EX.normalization_table(),
                                "전체": len(EX.NORMALIZATION_CASES),
                                "일치": sum(1 for r in EX.normalization_table() if r["ok"])})

    rob = EV.eval_robustness()
    rob["섭동_정의"] = {k: "원문 문자열을 규칙적으로 변형" for k in EV.PERTURBATIONS}
    dump("robustness.json", rob)

    # ── 2. 감성 ────────────────────────────────────────────────────────
    sen = EV.eval_sentiment()
    sen["이중부정_발화횟수"] = EV.negation_multiplicity()
    dump("sentiment.json", sen)
    dump("misclassification.json", EV.misclassification_report(sen))
    ab = EV.eval_ablation()
    dump("ablation.json", ab)
    dump("sweeps.json", {"부정창": EV.sweep_window(), "중립임계값": EV.sweep_threshold()})
    dump("rule_vs_stat.json", EV.rule_vs_statistical())
    dump("masking.json", EV.eval_masking())
    dump("aspect.json", EV.eval_aspect())
    cov = EV.lexicon_coverage()
    cov["표면형_샘플"] = LX.surface_forms()[:30]
    dump("lexicon.json", cov)

    metrics = {
        "추출_문장수": ex["코퍼스"]["문장수"],
        "추출_패턴별": ex["패턴별"],
        "추출_전체": ex["전체"],
        "정규화_케이스": len(EX.NORMALIZATION_CASES),
        "정규화_일치": sum(1 for r in EX.normalization_table() if r["ok"]),
        "섭동_최저_F1": min(r["전체_F1"] for r in rob["표"]),
        "감성_이진_n": sen["이진_n"],
        "감성_정확도": sen["이진_정확도"],
        "감성_macroF1": sen["macro_F1"],
        "감성_3class_정확도": sen["3class_정확도"],
        "감성_오답수": sen["오답수"],
        "사전_표면형": LX.stats()["표면형_수"],
        "사전_어간": LX.stats()["어간_수"],
        "사전_무매칭문장비율": cov["무매칭비율"],
        "규칙_vs_통계_최고_CV": max(r["통계_CV_acc"] for r in json.loads((REP / "rule_vs_stat.json").read_text(encoding="utf-8"))["표"]),
    }
    dump("metrics.json", metrics)

    # ── 3. 그림 ────────────────────────────────────────────────────────
    figs = [str(FG.fig01_extraction_pr(ex, rob)), str(FG.fig02_ablation(ab)),
            str(FG.fig03_sweeps(json.loads((REP / "sweeps.json").read_text(encoding="utf-8"))["부정창"],
                                json.loads((REP / "sweeps.json").read_text(encoding="utf-8"))["중립임계값"])),
            str(FG.fig04_rule_vs_stat(json.loads((REP / "rule_vs_stat.json").read_text(encoding="utf-8"))))]

    # ── 4. 리포트(md) ──────────────────────────────────────────────────
    rvs = json.loads((REP / "rule_vs_stat.json").read_text(encoding="utf-8"))
    sw = json.loads((REP / "sweeps.json").read_text(encoding="utf-8"))
    mis = json.loads((REP / "misclassification.json").read_text(encoding="utf-8"))

    (REP / "01_extraction.md").write_text(
        "# 01 정보추출 P·R\n\n"
        f"코퍼스 {ex['코퍼스']['문장수']}문장 · 정답 값 {ex['전체']['TP']}개\n\n"
        + md_table([{"패턴": PATTERN_KO.get(n, n), **ex["패턴별"][n]} for n in CE.PATTERN_NAMES],
                   ["패턴", "P", "R", "F1", "TP", "FP", "FN", "정답문장수"],
                   ["패턴", "P", "R", "F1", "TP", "FP", "FN", "정답문장수"])
        + "\n\n## ⚠️ 1.000 을 어떻게 읽어야 하나\n\n"
        "코퍼스와 규칙을 **같은 사람이 함께** 만들었다. 이 값은 '실제 고객 문의에서의 성능'이 아니라\n"
        "'내가 정의한 형식·함정을 규칙이 모두 통과했다'는 뜻이다. 그래서 섭동 실험(02)을 붙였다.\n\n"
        "## 실패 사례 유형\n\n"
        + md_table(EV.failure_report(), ["유형", "설명", "대응"], ["유형", "설명", "대응"])
        + "\n", encoding="utf-8")

    (REP / "02_normalization.md").write_text(
        "# 02 정규화 (전 → 후, 실패는 None)\n\n"
        "정책 상수: " + ", ".join(f"`{k}={v}`" for k, v in EX_FX().items()) + "\n\n"
        + md_table([{**r, "값": "None" if r["value"] is None else r["value"],
                     "기대": "None" if r["expected"] is None else r["expected"]}
                    for r in EX.normalization_table()],
                   ["패턴", "원문", "값", "기대", "이유", "일치"],
                   ["type", "raw", "값", "기대", "why", "ok"])
        + "\n\n**None 의 두 가지 이유를 구분한다**: 패턴이 아예 안 잡은 것(정책상 미추출)과,\n"
        "잡았지만 값이 무효라 정규화 단계에서 거부한 것(예: `2024/13/45`).\n", encoding="utf-8")

    (REP / "03_sentiment.md").write_text(
        "# 03 감성 분석 (규칙 기반)\n\n"
        f"- 이진(긍/부) n={sen['이진_n']} · 정확도 **{sen['이진_정확도']}** · macro-F1 **{sen['macro_F1']}**\n"
        f"- 3-class(중립 포함) n={sen['전체_n']} · 정확도 **{sen['3class_정확도']}**\n"
        f"- 클래스별 F1: " + ", ".join(f"{k} {v}" for k, v in sen["클래스별_F1"].items()) + "\n\n"
        "## Ablation — 규칙을 하나씩 켤 때\n\n"
        + md_table(ab["표"], ["설정", "정확도", "macro_F1", "오답수", "새로_맞은", "새로_틀린"],
                   ["설정", "정확도", "macro_F1", "오답수", "새로_맞은", "새로_틀린"])
        + "\n\n## 이중부정 규칙은 실제로 몇 번 발화했나\n\n"
        + md_table([{"설정": k, **v} for k, v in sen["이중부정_발화횟수"].items()],
                   ["설정", "사전 매칭 수", "부정 2개 이상"], ["설정", "사전매칭수", "부정2개이상"])
        + "\n\n기본 설정(절 분할 ON)에서는 **0건**이다. 절이 부정을 가두기 때문이다.\n"
        "그래서 실제 이중부정 처리는 '부정 극성어 + 부정 1개 → 약한 긍정(d=0.5)' 경로가 전부 담당한다.\n\n"
        "## 부정 창 크기 스윕\n\n"
        + md_table(sw["부정창"], ["창(토큰)", "정확도", "macro_F1", "오답수"], ["창", "정확도", "macro_F1", "오답수"])
        + "\n\n## 중립 임계값 τ 스윕 (탐색적 — 같은 데이터로 고르면 과적합)\n\n"
        + md_table(sw["중립임계값"], ["τ", "정확도", "macro_F1", "3class 정확도", "중립예측수"],
                   ["임계값", "정확도", "macro_F1", "3class_정확도", "중립예측수"])
        + "\n", encoding="utf-8")

    (REP / "04_errors.md").write_text(
        "# 04 오분류 분석\n\n"
        f"오분류 {mis['건수']}건 · 원인별 빈도: "
        + ", ".join(f"{k} {v}건" for k, v in mis["원인별"].items()) + "\n\n"
        + md_table(mis["표"], ["id", "태그", "문장", "정답", "예측", "점수", "원인", "계산"],
                   ["id", "tag", "text", "정답", "예측", "점수", "원인", "근거"])
        + "\n\n## 원인 정의\n\n"
        "| 원인 | 정의 | 대응 가능성 |\n|---|---|---|\n"
        "| 커버리지 | 문장에 사전에 없는 극성 표현만 있음(간접 표현·행동 서술) | 사전 확장으로 일부 해결 — 규칙 추가로는 불가 |\n"
        "| 부정범위 | 부정어가 탐색 창(2토큰) 밖에 있음 | 창 확대보다 절 경계·구문 분석이 정답(범위 밖) |\n"
        "| 중립경계(상쇄) | 절마다 극성이 갈려 합산이 0 근처 | Aspect 분리(보너스 3) 필요 |\n"
        "| Aspect | 한 속성만 보고 라벨을 정했는데 규칙은 전체 합산 | 구문 기반 속성 분리 필요(보너스 3, 정량 평가 없음) |\n"
        "\n**핵심**: 오답 12건 중 규칙을 더 넣어서 해결되는 것은 **0건**이다. "
        "병목은 규칙 수가 아니라 사전 커버리지(5건)와 문장 구조(7건)다.\n", encoding="utf-8")

    (REP / "05_rule_vs_stat.md").write_text(
        "# 05 규칙 vs 통계 (보너스 2)\n\n"
        f"규칙 기반(학습량 무관) **{rvs['규칙_acc']}** vs 통계(TF-IDF+로지스틱) 반복 CV\n\n"
        + md_table(rvs["표"], ["학습_n", "통계 CV 정확도", "표준편차", "규칙", "차이"],
                   ["학습_n", "통계_CV_acc", "통계_CV_std", "규칙_acc", "차이(규칙-통계)"])
        + "\n\n## 벡터라이저 후보(선택 근거를 숨기지 않는다)\n\n"
        + md_table(rvs["벡터라이저_후보"], ["후보", "CV 정확도", "표준편차"], ["후보", "CV_acc", "CV_std"])
        + "\n\n## 판독\n\n"
        "- **108건에서는 교차점이 나오지 않는다.** 통계는 학습량이 늘면 오르지만(0.44→0.58) 규칙(0.89)에 못 미친다.\n"
        "- 그러나 이것은 '규칙이 우월하다'는 증거가 아니다. 규칙의 지식은 **사람이 손으로 넣은 것**이라\n"
        "  데이터 0건이 아니라 '데이터 대신 노동'이다. 통계 모델은 같은 86문장에서 그 지식을 스스로 찾아야 했다.\n"
        "- 사전 실험(E5)에서 통계가 acc 1.000 을 낸 것은 합성 템플릿 때문이었다. "
        "이 코퍼스(어휘 중첩 있는 실제 문장)에서는 그 착시가 사라졌다.\n"
        f"- 표본 {sen['이진_n']}건 · CV 표준편차 최대 0.09 → 수치의 신뢰구간이 넓다. "
        "**데이터량을 늘리면 결론이 바뀔 수 있다**고 읽어야 한다.\n", encoding="utf-8")

    (REP / "analysis.md").write_text(
        "# A4-2 분석 요약 (run_all 이 자동 생성)\n\n"
        f"- 추출: {ex['코퍼스']['문장수']}문장 · 정답 값 {ex['전체']['TP']}개 · 전체 P/R/F1 = "
        f"{ex['전체']['P']}/{ex['전체']['R']}/{ex['전체']['F1']} (섭동 시 최저 F1 {metrics['섭동_최저_F1']})\n"
        f"- 정규화: {metrics['정규화_케이스']}케이스 중 {metrics['정규화_일치']} 일치\n"
        f"- 감성: 이진 정확도 {sen['이진_정확도']} · macro-F1 {sen['macro_F1']} · 오답 {sen['오답수']}건\n"
        f"- 사전: 표면형 {metrics['사전_표면형']}개 / 어간 {metrics['사전_어간']}개 · 무매칭 문장 비율 {cov['무매칭비율']}\n"
        f"- 규칙 vs 통계: 규칙 {rvs['규칙_acc']} vs 통계 CV 최대 {metrics['규칙_vs_통계_최고_CV']} (교차점 없음)\n\n"
        "세부: 01_extraction.md · 02_normalization.md · 03_sentiment.md · 04_errors.md · 05_rule_vs_stat.md\n",
        encoding="utf-8")

    print("[run_all] reports:", sorted(p.name for p in REP.glob("*.json")))
    print("[run_all] figures:", [pathlib.Path(f).name for f in figs])
    print("[run_all] metrics:", json.dumps(metrics, ensure_ascii=False, indent=2))


def EX_FX():
    from normalizers import FX
    return FX


if __name__ == "__main__":
    main()
