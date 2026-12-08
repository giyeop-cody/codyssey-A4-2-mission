"""A4-2 재현: 데이터 → 평가 JSON → 분석 Markdown/그림 → README 수치 → 게이트.

README의 audit-results 블록만 자동 갱신한다. 다른 문서는 역사 기록으로 보존한다.
고정 코퍼스/시드에서 값은 결정론적이며 과거의 수치·분석 결론을 문자열로 박지 않는다.
"""
from __future__ import annotations
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import corpus_extract as CE
import corpus_sentiment as CS
import evaluate as EV
import extractors as EX
import figures as FG
import lexicon as LX
from normalizers import FX

REP = ROOT / "reports"


def dump(name, obj):
    (REP / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def md_table(rows, headers, keys):
    def cell(v):
        return str(v).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(headers) + " |",
                       "|" + "|".join(["---"] * len(headers)) + "|"]
                      + ["| " + " | ".join(cell(r.get(k, "")) for k in keys) + " |" for r in rows])


def extraction_record():
    ex = EV.eval_extraction()
    ex["코퍼스"] = {"문장수": len(CE.CASES),
                    "패턴별_정답문장수": {n: CE.count_sentences_with_gold(n) for n in CE.PATTERN_NAMES},
                    "유형별_문장수": {t: sum(c["cat"] == t for c in CE.CASES)
                                    for t in ("표준", "변형", "함정", "오탈자", "중첩")}}
    return ex


def results_block(ex, norm, sen, cov, variants, failures, rv):
    st = cov["사전통계"]
    return ("| 항목 | 현재 산출물의 실측값 |\n|---|---|\n"
            f"| 추출 자체 코퍼스 | {ex['문장수']}문장 · TP {ex['전체']['TP']} / FP {ex['전체']['FP']} / FN {ex['전체']['FN']} · P/R/F1 {ex['전체']['P']}/{ex['전체']['R']}/{ex['전체']['F1']} |\n"
            f"| 표기 변형 | {sum(r['pass'] for r in variants)}/{len(variants)}개 실제 입력 통과(패턴별 3종) |\n"
            f"| 확장 한계 진단 | 실제 실패 {len(failures)}건 — 필수 표기와 분리하여 원문/gold/예측/원인 공개 |\n"
            f"| 정규화 | {norm['일치']}/{norm['전체']} 일치; 날짜 달력/윤년·서울 02·0원·URL 포트 포함 |\n"
            f"| 감성 이진 gold | {sen['이진_n']}건 · Accuracy {sen['이진_정확도']} · macro-F1(labels=−1,+1) {sen['macro_F1']} · 오분류 {sen['오답수']}건 |\n"
            f"| 중립 출력 정책 | 이진 gold에서 중립 예측 {sen['이진_중립예측수']}건(Accuracy에서는 오답) · 예측 커버리지 {sen['이진_예측커버리지']} |\n"
            f"| 감성 3-class | {sen['전체_n']}건 · Accuracy {sen['3class_정확도']} · macro-F1 {sen['macro_F1_3class']} |\n"
            f"| 사전 | 서로 다른 어휘 항목 {st['어휘항목_수']}개(core {st['출처별']['core']['stems']} / domain {st['출처별']['domain']['stems']}) · 고유 표면형 {st['표면형_고유수']}개 |\n"
            f"| 커버리지 | 무매칭 {cov['무매칭문장']}/{cov['전체문장']}문장({cov['무매칭비율']}) — 크기만으로 성능을 보증하지 않음 |\n"
            f"| 통계 비교(자체 데이터·탐색적) | TF-IDF+LR 최고 CV Accuracy {max(r['통계_CV_acc'] for r in rv['표'])}; 규칙의 자체 코퍼스 Accuracy와 일반화 우열 비교 금지 |"
            + external_rows())


def external_rows():
    """scripts/evaluate_external.py 가 만든 reports/external.json(네트워크 필요) 요약. 없으면 행을 만들지 않는다."""
    path = REP / "external.json"
    if not path.exists():
        return ""
    x = json.loads(path.read_text(encoding="utf-8"))
    h, n = x["추출_holdout5(최종 독립)"], x["감성_NSMC"]["test"]
    hy = {k: x[f"혼합_규칙+TFIDF_{k}"]["학습크기별"][0] for k in ("NSMC", "쇼핑")}
    sh = x["감성_쇼핑리뷰(고객 도메인)"]["test"]
    b2, m = x["보너스2_규칙vsTFIDF"], x["보너스1_마스킹_실데이터"]
    own, best = n["자체(205어휘)"], n["자체+영화도메인65+KNU"]
    sown, sbest = sh["자체(205어휘)"], sh["자체+고객리뷰확장69+KNU"]
    tf = {r["학습데이터"]: r["Accuracy_평균"] for r in b2["TF-IDF+LR"]}
    asp = x["보너스3_Aspect_사전변형"]["자체+영화도메인65+KNU"]["movie_holdout"]
    return ("\n"
            f"| **외부** 추출(청원 holdout5 {h['문장수']}문장, 최종 독립) | P/R/F1 {h['전체']['P']}/{h['전체']['R']}/{h['전체']['F1']} · FP {h['전체']['FP']}·FN {h['전체']['FN']}건(실패로 공개) |\n"
            f"| **외부** 감성(쇼핑 리뷰 2000, 고객 도메인) | 자체 사전 Accuracy {sown['Accuracy']}(커버리지 {sown['커버리지(비중립 예측)']}, 판단한 것 {sown['결정한_것의_Accuracy']}) → +고객리뷰확장69+KNU {sbest['Accuracy']}(커버리지 {sbest['커버리지(비중립 예측)']}) |\n"
            f"| **외부** 감성(NSMC 영화 리뷰 2000) | 자체 사전 Accuracy {own['Accuracy']}(커버리지 {own['커버리지(비중립 예측)']}, 판단한 것 {own['결정한_것의_Accuracy']}) → +영화도메인65+KNU {best['Accuracy']}(커버리지 {best['커버리지(비중립 예측)']}) |\n"
            f"| **외부** 규칙 vs TF-IDF(보너스 2, NSMC) | 규칙(학습 0) {b2['규칙(학습 0개, 중립→부정 강제 이진)']['자체+영화도메인65+KNU']['Accuracy']} vs TF-IDF 10/100/1000/10000개 {tf[10]}/{tf[100]}/{tf[1000]}/{tf[10000]} |\n"
            f"| **외부** 혼합 규칙→TF-IDF(학습 100) | NSMC {hy['NSMC']['혼합(규칙→TF-IDF)']['Accuracy_평균']}(TF-IDF 단독 {hy['NSMC']['TF-IDF 단독']['Accuracy_평균']}) · 쇼핑 {hy['쇼핑']['혼합(규칙→TF-IDF)']['Accuracy_평균']}(단독 {hy['쇼핑']['TF-IDF 단독']['Accuracy_평균']}) |\n"
            f"| **외부** 마스킹(보너스 1, 청원 {m['문장수']}문장) | 연락처 누출 {m['마스킹_후_다시_추출된_연락처(누출)']}/{m['gold_연락처(이메일+전화)']} · 주소 재현율 {m['주소']['재현율']} |\n"
            f"| **외부** Aspect(보너스 3, NSMC holdout 40) | 속성 F1 {asp['속성탐지']['F1']} · 속성+극성 쌍 F1 {asp['속성+극성_쌍']['F1']} |")


def main():
    REP.mkdir(exist_ok=True)
    ex = extraction_record()
    norm_rows = EX.normalization_table()
    norm = {"표": norm_rows, "전체": len(norm_rows), "일치": sum(r["ok"] for r in norm_rows)}
    rob = EV.eval_robustness()
    rob["섭동_정의"] = {k: "원문 문자열의 형식 변형; 정규화된 gold의 의미를 유지" for k in EV.PERTURBATIONS}
    variants, failures = EV.variant_report(), EV.failure_report()
    from validation_cases import LIMITATION_CASES
    dump("extension-challenges.json", [dict(id=i,pattern=p,text=t,gold=g,
         got=EX.extract_by_type(t)[p],passed=EX.extract_by_type(t)[p]==g)
         for i,p,c,t,g,why in LIMITATION_CASES])
    sen = EV.eval_sentiment()
    sen["이중부정_발화횟수"] = EV.negation_multiplicity()
    mis, ab = EV.misclassification_report(sen), EV.eval_ablation()
    sw = {"부정창": EV.sweep_window(), "중립임계값": EV.sweep_threshold()}
    rv, cov = EV.rule_vs_statistical(), EV.lexicon_coverage()
    cov["표면형_샘플"] = LX.surface_forms()[:30]
    reports = {"extraction.json": ex, "normalization.json": norm, "robustness.json": rob,
               "variants.json": variants, "extraction_failures.json": failures,
               "sentiment.json": sen, "misclassification.json": mis, "ablation.json": ab,
               "sweeps.json": sw, "rule_vs_stat.json": rv, "lexicon.json": cov,
               "masking.json": EV.eval_masking(), "aspect.json": EV.eval_aspect()}
    for name, obj in reports.items():
        dump(name, obj)
    metrics = {
        "추출_문장수": ex["문장수"], "추출_패턴별": ex["패턴별"], "추출_전체": ex["전체"],
        "추출_실제변형_통과": sum(r["pass"] for r in variants), "추출_실패진단_건수": len(failures),
        "정규화_케이스": norm["전체"], "정규화_일치": norm["일치"],
        "섭동_최저_F1": min(r["전체_F1"] for r in rob["표"]),
        "감성_이진_n": sen["이진_n"], "감성_정확도": sen["이진_정확도"],
        "감성_macroF1": sen["macro_F1"], "감성_3class_정확도": sen["3class_정확도"],
        "감성_3class_macroF1": sen["macro_F1_3class"], "감성_오답수": sen["오답수"],
        "사전_표면형": LX.stats()["표면형_고유수"], "사전_어간": LX.stats()["어간_수"],
        "사전_어휘항목": LX.stats()["어휘항목_수"], "사전_무매칭문장비율": cov["무매칭비율"],
        "규칙_vs_통계_최고_CV": max(r["통계_CV_acc"] for r in rv["표"]),
    }
    dump("metrics.json", metrics)

    extraction_md = ("# 01 정보추출 평가\n\n"
        f"직접 작성 코퍼스 {ex['문장수']}문장 · 정답 출현 {sum(len(v) for c in CE.CASES for v in c['gold'].values())}개.\n\n"
        + md_table([{"패턴": n, **ex["패턴별"][n]} for n in CE.PATTERN_NAMES],
                   ["패턴", "P", "R", "F1", "TP", "FP", "FN", "정답문장수"],
                   ["패턴", "P", "R", "F1", "TP", "FP", "FN", "정답문장수"])
        + "\n\n## 평가 방법과 한계\n\n"
        "정규화된 값의 **출현별 multiset**로 TP/FP/FN을 계산한다. 같은 예측을 gold 한 번에 두 번 맞출 수 없다. "
        "P=TP/(TP+FP), R=TP/(TP+FN), F1=2PR/(P+R). FP/FN 원문은 extraction.json에 저장한다.\n\n"
        "코퍼스와 규칙을 **같은 사람이 함께** 만들었다. 자체 코퍼스 1.000을 외부 고객 문의의 완벽한 성능으로 해석하지 않는다. "
        "0건짜리 FP/FN 목록도 실제 결과이며, 별도 한계 진단의 gold를 비워 성공으로 만들지 않는다.\n\n"
        "## 패턴별 실제 표기 변형(각 3종)\n\n"
        + md_table(variants, ["패턴", "변형", "입력", "gold", "실측", "일치"],
                   ["pattern", "변형", "text", "gold", "got", "pass"])
        + f"\n\n## 실제 실패 {len(failures)}건과 원인\n\n"
        "다음은 필수 예시 외의 형식/범위를 겨냥한 **진단용 challenge**다. 전부를 일반화 성능 표본으로 쓰지 않는다. "
        "정책상 미지원과 값 일부 소실을 구분하고 원문·gold·실측을 공개한다.\n\n"
        + md_table(failures, ["id", "패턴", "유형", "입력", "gold", "실측", "FP", "FN", "원인"],
                   ["id", "pattern", "유형", "text", "gold", "got", "FP", "FN", "설명"])
        + "\n\n## 기존 형식 섭동(수정 후)\n\n"
        + md_table(rob["표"], ["섭동", "P", "R", "F1", "변화"],
                   ["섭동", "전체_P", "전체_R", "전체_F1", "F1_변화"])
        + "\n\n모든 기존 섭동을 통과해도 보편적 강건성이 입증되는 것은 아니다. 별도 challenge에서는 미지원이 남는다.\n")
    (REP / "01_extraction.md").write_text(extraction_md, encoding="utf-8")
    (REP / "02_normalization.md").write_text(
        "# 02 정규화 정책·전후 비교\n\n"
        f"고정 FX={FX}. 금액은 Decimal/HALF_UP으로 원화 정수에 반올림한다. 0과 None은 구분한다. "
        "연도 1900~2100과 실제 달력/윤년을 검사한다. 서울 02는 2자리 지역번호다. "
        "URL의 scheme/host만 소문자, path/query/fragment 대소문자는 유지한다.\n\n"
        + md_table(norm_rows, ["패턴", "원문", "값", "기대", "이유", "일치"],
                   ["type", "raw", "value", "expected", "why", "ok"])
        + "\n\nNone은 미매칭과 유효성 거부로 나누어 기록한다. 원권은 금액에서 제외하는 이 레포의 **문맥 정책**이지 화폐가 아니라는 주장이 아니다.\n", encoding="utf-8")
    multiplicity = [{"설정": k, **v} for k,v in sen["이중부정_발화횟수"].items()]
    (REP / "03_sentiment.md").write_text(
        "# 03 감성 분석·규칙 전후 비교\n\n"
        f"이진 gold {sen['이진_n']}건: Accuracy **{sen['이진_정확도']}**, macro-F1 **{sen['macro_F1']}**. "
        f"중립 예측 {sen['이진_중립예측수']}건은 Accuracy에서 오답이고 해당 gold 클래스의 FN이다.\n\n"
        f"F1 정책: {sen['F1_정책']}\n\n"
        f"3-class {sen['전체_n']}건: Accuracy {sen['3class_정확도']}, macro-F1 {sen['macro_F1_3class']}. "
        "혼동행렬은 sentiment.json에 별도 저장한다. 긍/부 F1 평균과 3-class F1을 혼용하지 않는다.\n\n"
        "점수=Σ(사전 극성×강조/완화 배수×(−d)^n). d=0.5가 기본이며 d=0.85와 1.0은 대조군이다. "
        "double_neg 플래그는 감쇠값 설정이지 이중부정 알고리즘 전체를 껐다 켜는 스위치가 아니다.\n\n"
        "## Ablation (실제 오답 교체 포함)\n\n"
        + md_table(ab["표"], ["설정", "Accuracy", "macro-F1", "오답", "새로 맞음", "새로 틀림"],
                   ["설정", "정확도", "macro_F1", "오답수", "새로_맞은", "새로_틀린"])
        + "\n\n## 부정 연산 발화 횟수\n\n"
        + md_table(multiplicity, ["설정", "매칭", "부정 ≥2"], ["설정", "사전매칭수", "부정2개이상"])
        + "\n\n단일 패턴 '나쁘지 않다'와 '재미없는 건 아니야'는 부정 극성어+부정 1회의 약한 긍정 경로로 처리한다. "
        "모든 복합/장거리 이중부정을 처리했다는 주장은 하지 않는다.\n\n"
        "## 부정 창 스윕\n\n"
        + md_table(sw["부정창"], ["창", "Accuracy", "macro-F1", "오답"], ["창", "정확도", "macro_F1", "오답수"])
        + "\n\n## 중립 임계값 스윕(탐색적)\n\n"
        + md_table(sw["중립임계값"], ["τ", "이진 Accuracy", "F1", "3class Accuracy", "중립 예측", "전체 n"],
                   ["임계값", "정확도", "macro_F1", "3class_정확도", "중립예측수", "전체_n"])
        + "\n\n같은 평가 데이터로 최적 파라미터를 선택했다고 주장하지 않는다. τ=0.5는 선언된 정책값이다.\n", encoding="utf-8")
    (REP / "04_errors.md").write_text(
        "# 04 감성 오분류 분석\n\n"
        f"현재 오분류 **{mis['건수']}건**. 원인별: {mis['원인별']}.\n\n"
        + md_table(mis["표"], ["id", "태그", "원문", "gold", "예측", "점수", "원인", "계산 근거"],
                   ["id", "tag", "text", "정답", "예측", "점수", "원인", "근거"])
        + "\n\n## 유형과 주장의 범위\n\n"
        "- 커버리지: 사전에 없는 간접 표현/행동 서술. 사전·패턴 확장으로 일부 개선할 여지가 있다.\n"
        "- 부정범위: 탐색 창/허용 꼬리/구조가 해당 표현을 놓친다. 규칙 또는 구문 분석 개선을 실험할 수 있다.\n"
        "- 중립경계/Aspect: 합산과 주석자의 지배적 극성 판단이 달라진다. 속성별 출력과 명시적 gold 정책이 필요하다.\n\n"
        "'앞으로 규칙을 추가해도 해결되는 오답은 0건'이라는 과거 단정은 철회한다. "
        "관측한 것은 현재 설정의 실패 원인이지 가능한 모든 규칙의 불가능성 증명이 아니다.\n", encoding="utf-8")
    (REP / "05_rule_vs_stat.md").write_text(
        "# 05 규칙 vs 통계 — 선택 과제의 부분 구현\n\n"
        + md_table(rv["표"], ["학습 n", "통계 CV Accuracy", "표준편차", "규칙 자체 Accuracy", "차이"],
                   ["학습_n", "통계_CV_acc", "통계_CV_std", "규칙_acc", "차이(규칙-통계)"])
        + "\n\n## 후보(CV 탐색만; 최종 기본 모델은 char_wb(1,3)로 고정)\n\n"
        + md_table(rv["벡터라이저_후보"], ["후보", "CV Accuracy", "표준편차"], ["후보", "CV_acc", "CV_std"])
        + "\n\n## 비교의 제한\n\n"
        "- 통계는 repeated stratified CV, 규칙은 규칙/사전과 함께 설계한 자체 데이터 전체 평가다. "
        "두 수치는 **독립적인 일반화 성능의 공정한 우열 비교가 아니다**. 규칙에도 사람의 데이터 지식/노동이 들어갔다.\n"
        "- learning_curve의 학습 부분집합은 shuffle=True/고정 시드로 섞어, 클래스 순서의 접두부 편향을 피한다.\n"
        "- 코퍼스는 직접 작성한 문장이지 수집한 실제 고객 문의/리뷰가 아니다. 독립 holdout/2인 주석을 확보하지 않았다.\n"
        "- 표준편차는 fold별 변동이지 95% 신뢰구간이 아니다. 동일 CV에서 후보를 탐색하면 선택 편향도 생긴다.\n"
        "- 원문의 보너스 10/100/1000개 실험은 실제 NSMC 데이터로 06_external.md 에서 수행했다(이 표는 자체 데이터의 탐색적 비교로 남긴다).\n",
        encoding="utf-8")
    (REP / "analysis.md").write_text(
        "# A4-2 분석 요약(자동 생성)\n\n" + results_block(ex,norm,sen,cov,variants,failures,rv)
        + "\n\n세부 근거: 01_extraction.md · 02_normalization.md · 03_sentiment.md · 04_errors.md · 05_rule_vs_stat.md.\n",
        encoding="utf-8")
    readme=ROOT/"README.md"
    if readme.exists():
        text=readme.read_text(encoding="utf-8")
        begin,end="<!-- audit-results:start -->","<!-- audit-results:end -->"
        if begin in text and end in text:
            a,b=text.index(begin)+len(begin),text.index(end)
            readme.write_text(text[:a]+"\n"+results_block(ex,norm,sen,cov,variants,failures,rv)+"\n"+text[b:],encoding="utf-8")
    figs=[FG.fig01_extraction_pr(ex,rob),FG.fig02_ablation(ab),
          FG.fig03_sweeps(sw["부정창"],sw["중립임계값"]),FG.fig04_rule_vs_stat(rv)]
    from record_gates import main as record_gates
    if record_gates():
        raise SystemExit("gate failure")
    print("[run_all] reports:",sorted(p.name for p in REP.glob("*.json")))
    print("[run_all] figures:",[p.name for p in figs])
    print("[run_all] metrics:",json.dumps(metrics,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
