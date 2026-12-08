"""외부 실제 데이터 평가(네트워크 필요: raw.githubusercontent.com 고정 커밋, SHA256 확인 후 data/external/ 캐시).

    python scripts/evaluate_external.py      # reports/external.json, reports/06_external.md, figures/05_external.png

run_all.py(오프라인)와 분리했다. 원본 텍스트는 커밋하지 않고 결과 JSON 만 커밋한다.
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import external_eval as XE  # noqa: E402
from run_all import md_table  # noqa: E402

REP = ROOT / "reports"


def figure(res):
    import matplotlib.pyplot as plt
    from _common import save
    b2 = res["보너스2_규칙vsTFIDF"]
    xs = [r["학습데이터"] for r in b2["TF-IDF+LR"]]
    ys = [r["Accuracy_평균"] for r in b2["TF-IDF+LR"]]
    sd = [r["Accuracy_SD"] for r in b2["TF-IDF+LR"]]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].errorbar(xs, ys, yerr=sd, marker="o", capsize=3, label="TF-IDF(char 1-3)+LR, 5회 평균±SD")
    styles = {"자체(205어휘)": ":", "자체+영화도메인66+KNU": "--"}
    for name, st in styles.items():
        ax[0].axhline(b2["규칙(학습 0개, 중립→부정 강제 이진)"][name]["Accuracy"], ls=st, color="C3" if "KNU" in name else "C7",
                      label=f"규칙: {name}")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("학습 데이터 수 (NSMC train)")
    ax[0].set_ylabel("Accuracy (NSMC test 표본 2000)")
    ax[0].set_title("규칙 vs 통계: 데이터 양에 따른 변화")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=.3)
    t = res["감성_NSMC"]["test"]
    names = list(t)
    cov = [t[n]["커버리지(비중립 예측)"] for n in names]
    dacc = [t[n]["결정한_것의_Accuracy"] for n in names]
    acc = [t[n]["Accuracy"] for n in names]
    x = range(len(names))
    ax[1].bar([i - .27 for i in x], cov, .27, label="커버리지(중립 아닌 예측 비율)")
    ax[1].bar(list(x), dacc, .27, label="판단한 것의 Accuracy")
    ax[1].bar([i + .27 for i in x], acc, .27, label="전체 Accuracy(중립=오답)")
    ax[1].set_xticks(list(x))
    ax[1].set_xticklabels([n.replace("+", "+\n") for n in names], fontsize=8)
    ax[1].set_ylim(0, 1)
    ax[1].set_title("실제 영화 리뷰(NSMC): 사전 확장별")
    ax[1].set_xlabel("사전 구성")
    ax[1].set_ylabel("비율")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=.3, axis="y")
    fig.tight_layout()
    return save(fig, "05_external.png")


def markdown(res):
    h, d = res["추출_holdout"], res["추출_dev(개선 후, 독립 아님)"]
    before = json.loads((REP / "external_extraction_dev_before_fix.json").read_text(encoding="utf-8"))
    rows = []
    for k in h["패턴별"]:
        rows.append({"패턴": k, "holdout P/R/F1": f"{h['패턴별'][k]['P']}/{h['패턴별'][k]['R']}/{h['패턴별'][k]['F1']}",
                     "holdout TP/FP/FN": f"{h['패턴별'][k]['TP']}/{h['패턴별'][k]['FP']}/{h['패턴별'][k]['FN']}",
                     "dev 개선 전 F1": before["패턴별"][k]["F1"], "dev 개선 후 F1": d["패턴별"][k]["F1"]})
    n = res["감성_NSMC"]
    sent_rows = [{"사전": k, **v} for k, v in n["test"].items()]
    b2 = res["보너스2_규칙vsTFIDF"]
    rule_rows = [{"방법": f"규칙 {k}", "학습": 0, "Accuracy": v["Accuracy"], "F1": v["macro_F1"]}
                 for k, v in b2["규칙(학습 0개, 중립→부정 강제 이진)"].items()]
    stat_rows = [{"방법": "TF-IDF+LR", "학습": r["학습데이터"], "Accuracy": f"{r['Accuracy_평균']} ± {r['Accuracy_SD']}",
                  "F1": f"{r['macro_F1_평균']} ± {r['macro_F1_SD']}"} for r in b2["TF-IDF+LR"]]
    m = res["보너스1_마스킹_실데이터"]
    asp = res["보너스3_Aspect_사전변형"]
    asp_rows = [{"사전": name, "세트": key, "속성 P/R/F1": f"{v['속성탐지']['P']}/{v['속성탐지']['R']}/{v['속성탐지']['F1']}",
                 "극성 정확도": v["탐지된_속성의_극성정확도"], "쌍 F1": v["속성+극성_쌍"]["F1"]}
                for name, sets in asp.items() for key, v in sets.items()]
    err = [{"id": e["id"], "패턴": e["type"], "FP": e["FP"], "FN": e["FN"], "gold": e["gold"], "예측": e["pred"]}
           for e in h["오류"]]
    err_md = ("holdout 오류(결과를 본 뒤 규칙을 고치지 않음, 실패로 공개):\n\n"
              + md_table(err, list(err[0]), list(err[0]))) if err else "holdout 오류 없음."
    return ("# 06 외부 실제 데이터 평가 (자동 생성: scripts/evaluate_external.py)\n\n"
            "원본은 고정 커밋 URL 에서 받아 SHA256 으로 확인하고 커밋하지 않는다(`src/external_data.py`). "
            "이메일·전화 gold 는 해시로만 저장·비교한다.\n\n"
            "## 1. 정보추출 — 청와대 국민청원 원문\n\n"
            f"- holdout: {h['출처']} {h['문장수']}문장, gold 출현 {h['gold_출현수']}. {h['상태']}\n"
            f"- dev: {d['출처']} {d['문장수']}문장. {d['상태']}\n\n"
            + md_table(rows, list(rows[0]), list(rows[0]))
            + f"\n\nholdout 전체 P/R/F1 = **{h['전체']['P']}/{h['전체']['R']}/{h['전체']['F1']}** "
            f"(dev 개선 전 {before['전체']['F1']} → 개선 후 {d['전체']['F1']}).\n\n"
            + err_md
            + "\n\n## 2. 감성 — NSMC 실제 영화 리뷰\n\n"
            f"{n['절차']}. test 표본 {n['test_표본']}개(긍정 비율 {n['test_긍정비율']}).\n\n"
            + md_table(sent_rows, ["사전", "Accuracy", "macro-F1", "커버리지", "판단한 것의 Acc", "중립 예측", "중립→부정 강제 Acc"],
                       ["사전", "Accuracy", "macro_F1", "커버리지(비중립 예측)", "결정한_것의_Accuracy", "중립예측",
                        "Accuracy(중립→부정 강제)"])
            + f"\n\n최종 변형 오분류 유형: {n['오분류_유형수(최종 변형)']}\n\n"
            "## 3. 보너스 2 — 규칙 vs TF-IDF, 학습 데이터 10/30/100/300/1000/3000/10000\n\n"
            + md_table(rule_rows + stat_rows, ["방법", "학습", "Accuracy", "F1"], ["방법", "학습", "Accuracy", "F1"])
            + "\n\n규칙은 이진 비교를 위해 중립을 부정으로 강제했다. 통계는 test 표본과 id 가 겹치지 않는 train 에서 5회 무작위 추출.\n\n"
            "## 4. 보너스 1 — 실제 청원 250문장 마스킹\n\n"
            f"- 연락처 gold {m['gold_연락처(이메일+전화)']}개 → 마스킹 후 다시 추출된 것(누출) **{m['마스킹_후_다시_추출된_연락처(누출)']}개**\n"
            f"- 상세 주소 gold {m['주소']['gold']}개 중 {m['주소']['가림']}개 가림(재현율 {m['주소']['재현율']}), 놓침 {m['주소']['놓침']}\n"
            f"- PII 가 아닌데 가린 것: {m['PII_아닌데_가린_것'] or '없음'} (카드번호 경계 수정 전 P050 URL 1건 오탐 → 수정)\n\n"
            "## 5. 보너스 3 — Aspect 정량 평가\n\n"
            + md_table(asp_rows, list(asp_rows[0]), list(asp_rows[0]))
            + "\n\ncustomer·movie 는 키워드 위치 분할 규칙을 만들 때 본 세트, movie_holdout 은 설계 고정 후 새로 주석한 세트다.\n")


def main():
    res = XE.run_all_external()
    (REP / "external.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (REP / "06_external.md").write_text(markdown(res), encoding="utf-8")
    print("[external]", figure(res))
    print(json.dumps({"추출_holdout": res["추출_holdout"]["전체"],
                      "감성_test": res["감성_NSMC"]["test"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
