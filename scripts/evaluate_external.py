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
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    for key, lexname, color, label in (("보너스2_규칙vsTFIDF", "자체+영화도메인65+KNU", "C0", "NSMC 영화"),
                                       ("보너스2_규칙vsTFIDF_쇼핑", "자체+고객리뷰확장69+KNU", "C2", "쇼핑 리뷰")):
        b2 = res[key]
        xs = [r["학습데이터"] for r in b2["TF-IDF+LR"]]
        ys = [r["Accuracy_평균"] for r in b2["TF-IDF+LR"]]
        sd = [r["Accuracy_SD"] for r in b2["TF-IDF+LR"]]
        ax[0].errorbar(xs, ys, yerr=sd, marker="o", capsize=3, color=color, label=f"TF-IDF+LR ({label}), 5회 평균±SD")
        ax[0].axhline(b2["규칙(학습 0개, 중립→부정 강제 이진)"][lexname]["Accuracy"], ls="--", color=color,
                      label=f"규칙 학습0 ({label})")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("학습 데이터 수")
    ax[0].set_ylabel("Accuracy (test 표본 2000)")
    ax[0].set_title("규칙 vs 통계: 데이터 양에 따른 변화")
    ax[0].legend(fontsize=7)
    ax[0].grid(alpha=.3)
    bars = []
    for dom, key in (("영화", "감성_NSMC"), ("쇼핑", "감성_쇼핑리뷰(고객 도메인)")):
        for name, v in res[key]["test"].items():
            bars.append((f"{dom}\n{name.replace('자체+', '+').replace('(205어휘)', '')}", v))
    x = range(len(bars))
    ax[1].bar([i - .27 for i in x], [v["커버리지(비중립 예측)"] for _, v in bars], .27, label="커버리지")
    ax[1].bar(list(x), [v["결정한_것의_Accuracy"] for _, v in bars], .27, label="판단한 것의 Accuracy")
    ax[1].bar([i + .27 for i in x], [v["Accuracy"] for _, v in bars], .27, label="전체 Accuracy(중립=오답)")
    ax[1].set_xticks(list(x))
    ax[1].set_xticklabels([n.replace("+", "+\n") for n, _ in bars], fontsize=6)
    ax[1].set_ylim(0, 1)
    ax[1].set_title("실제 리뷰: 사전 구성별 (영화 NSMC / 쇼핑 리뷰)")
    ax[1].set_xlabel("도메인 · 사전 구성")
    ax[1].set_ylabel("비율")
    ax[1].legend(fontsize=7)
    ax[1].grid(alpha=.3, axis="y")
    fig.tight_layout()
    return save(fig, "05_external.png")


def _ext_rows(h):
    return [{"패턴": k, "P/R/F1": f"{v['P']}/{v['R']}/{v['F1']}", "TP/FP/FN": f"{v['TP']}/{v['FP']}/{v['FN']}"}
            for k, v in h["패턴별"].items()]


def _sent_table(d):
    rows = [{"사전": k, **v} for k, v in d["test"].items()]
    return md_table(rows, ["사전", "Accuracy", "macro-F1", "커버리지", "판단한 것의 Acc", "중립 예측", "중립→부정 강제 Acc"],
                    ["사전", "Accuracy", "macro_F1", "커버리지(비중립 예측)", "결정한_것의_Accuracy", "중립예측",
                     "Accuracy(중립→부정 강제)"])


def _b2_table(b2):
    rule_rows = [{"방법": f"규칙 {k}", "학습": 0, "Accuracy": v["Accuracy"], "F1": v["macro_F1"]}
                 for k, v in b2["규칙(학습 0개, 중립→부정 강제 이진)"].items()]
    stat_rows = [{"방법": "TF-IDF+LR", "학습": r["학습데이터"], "Accuracy": f"{r['Accuracy_평균']} ± {r['Accuracy_SD']}",
                  "F1": f"{r['macro_F1_평균']} ± {r['macro_F1_SD']}"} for r in b2["TF-IDF+LR"]]
    return md_table(rule_rows + stat_rows, ["방법", "학습", "Accuracy", "F1"], ["방법", "학습", "Accuracy", "F1"])


def markdown(res):
    h2 = res["추출_holdout2(최종 독립)"]
    h1 = res["추출_holdout(1차, 수정에 사용 → 독립 아님)"]
    d = res["추출_dev(개선 후, 독립 아님)"]
    before = json.loads((REP / "external_extraction_dev_before_fix.json").read_text(encoding="utf-8"))
    err = [{"id": e["id"], "패턴": e["type"], "FP": e["FP"], "FN": e["FN"], "gold": e["gold"], "예측": e["pred"]}
           for e in h2["오류"]]
    err_md = ("holdout2 오류(결과를 본 뒤 규칙을 고치지 않음, 실패로 공개):\n\n"
              + md_table(err, list(err[0]), list(err[0]))) if err else "holdout2 오류 없음."
    hist = [{"세트": "dev 2017-09 150문장, 개선 전", "P/R/F1": "/".join(str(before["전체"][k]) for k in "PR") + f"/{before['전체']['F1']}",
             "상태": "첫 외부 평가 → 금액 규칙 개선에 사용"},
            {"세트": "dev, 개선 후", "P/R/F1": f"{d['전체']['P']}/{d['전체']['R']}/{d['전체']['F1']}", "상태": "독립 아님"},
            {"세트": f"holdout 2017-11 {h1['문장수']}문장", "P/R/F1": f"{h1['전체']['P']}/{h1['전체']['R']}/{h1['전체']['F1']}",
             "상태": "1차 평가 F1 0.9878(FN 2) → FN 2건을 고쳐 독립 아님"},
            {"세트": f"**holdout2 2017-12 {h2['문장수']}문장**", "P/R/F1": f"**{h2['전체']['P']}/{h2['전체']['R']}/{h2['전체']['F1']}**",
             "상태": "수정 후 새로 표본·주석, 1회 평가(최종 독립)"}]
    n, sh = res["감성_NSMC"], res["감성_쇼핑리뷰(고객 도메인)"]
    m = res["보너스1_마스킹_실데이터"]
    asp = res["보너스3_Aspect_사전변형"]
    asp_rows = [{"사전": name, "세트": key, "속성 P/R/F1": f"{v['속성탐지']['P']}/{v['속성탐지']['R']}/{v['속성탐지']['F1']}",
                 "극성 정확도": v["탐지된_속성의_극성정확도"], "쌍 F1": v["속성+극성_쌍"]["F1"]}
                for name, sets in asp.items() for key, v in sets.items()]
    dmp = res["감쇠d_실데이터_dev"]
    dmp_rows = [{"dev": lab, "설정": c, **v[c]} for lab, v in dmp.items() for c in ("d=0.5(기본)", "d=0.85", "감쇠 없음(홀짝 반전)")]
    return ("# 06 외부 실제 데이터 평가 (자동 생성: scripts/evaluate_external.py)\n\n"
            "원본은 고정 커밋 URL 에서 받아 SHA256 으로 확인하고 커밋하지 않는다(`src/external_data.py`). "
            "이메일·전화 gold 는 해시로만 저장·비교한다.\n\n"
            "## 1. 정보추출 — 청와대 국민청원 원문\n\n"
            + md_table(hist, ["세트", "P/R/F1", "상태"], ["세트", "P/R/F1", "상태"])
            + f"\n\n### holdout2 (최종 독립, {h2['출처']})\n\ngold 출현 {h2['gold_출현수']}\n\n"
            + md_table(_ext_rows(h2), ["패턴", "P/R/F1", "TP/FP/FN"], ["패턴", "P/R/F1", "TP/FP/FN"])
            + "\n\n" + err_md
            + "\n\n## 2. 감성 — NSMC 실제 영화 리뷰\n\n"
            f"{n['절차']}. test 표본 {n['test_표본']}개(긍정 비율 {n['test_긍정비율']}).\n\n" + _sent_table(n)
            + f"\n\n최종 변형 오분류 유형: {n['오분류_유형수(최종 변형)']}\n\n"
            "## 3. 감성 — 네이버 쇼핑 리뷰(고객 도메인)\n\n"
            f"{sh['출처']}. {sh['절차']}. test 표본 {sh['test_표본']}개(긍정 비율 {sh['test_긍정비율']}).\n\n" + _sent_table(sh)
            + f"\n\n최종 변형 오분류 유형: {sh['오분류_유형수(최종 변형)']}\n\n"
            "## 4. 보너스 2 — 규칙 vs TF-IDF, 학습 데이터 10/30/100/300/1000/3000/10000\n\n"
            "### NSMC 영화 리뷰\n\n" + _b2_table(res["보너스2_규칙vsTFIDF"])
            + "\n\n### 네이버 쇼핑 리뷰\n\n" + _b2_table(res["보너스2_규칙vsTFIDF_쇼핑"])
            + "\n\n규칙은 이진 비교를 위해 중립을 부정으로 강제했다. 통계는 test 표본과 겹치지 않는 학습 풀에서 5회 무작위 추출.\n\n"
            "## 5. 이중부정·부정 감쇠 d — 실데이터 dev\n\n"
            "자체 데이터에서는 d=0.5 와 감쇠 없는 홀짝 반전의 차이가 0 이었다. test 를 보지 않고 dev 로만 비교한다.\n\n"
            + md_table(dmp_rows, ["dev", "설정", "Accuracy", "macro-F1", "커버리지"],
                       ["dev", "설정", "Accuracy", "macro_F1", "커버리지(비중립 예측)"])
            + "\n\n부정이 걸린 리뷰 수: " + ", ".join(f"{k} 1회 {v['부정 1회 걸린 리뷰']} / 2회 이상 {v['부정 2회 이상 걸린 리뷰']}"
                                                  for k, v in dmp.items()) + "\n\n"
            f"## 6. 보너스 1 — 실제 청원 {m['문장수']}문장 마스킹\n\n"
            f"- 연락처 gold {m['gold_연락처(이메일+전화)']}개 → 마스킹 후 다시 추출된 것(누출) **{m['마스킹_후_다시_추출된_연락처(누출)']}개**\n"
            f"- 상세 주소 gold {m['주소']['gold']}개 중 {m['주소']['가림']}개 가림(재현율 {m['주소']['재현율']}), 놓침 {m['주소']['놓침'] or '없음'}\n"
            f"- PII 가 아닌데 가린 것: {m['PII_아닌데_가린_것'] or '없음'} (카드번호 경계 수정 전 P050 URL 1건, 지번 '가' 규칙 수정 전 holdout2 Q064 '공군본부가 1989년' 1건 오탐 → 각각 수정. Q064 수정은 holdout2 를 본 뒤라 마스킹의 holdout2 부분은 블라인드가 아니다)\n"
            "- 주소 규칙(동·호)은 H015 를 보고 추가했다. holdout2 의 주소 1건(Q061)도 추출 정답 작성 때 이미 본 문장이라 블라인드가 아니다.\n\n"
            f"## 7. 자체 감성 gold 의 2차 주석 일치도\n\n{res['감성_주석자_일치도']['설명']}\n\n"
            f"- {res['감성_주석자_일치도']['문장수']}문장 중 일치 {res['감성_주석자_일치도']['일치']}, "
            f"Cohen κ = **{res['감성_주석자_일치도']['Cohen_kappa']}**\n"
            f"- 불일치: {res['감성_주석자_일치도']['불일치']}\n\n"
            "## 8. 보너스 3 — Aspect 정량 평가\n\n"
            + md_table(asp_rows, list(asp_rows[0]), list(asp_rows[0]))
            + "\n\ncustomer·movie 는 키워드 위치 분할 규칙을 만들 때 본 세트, movie_holdout 은 설계 고정 후 새로 주석한 세트다.\n")


def main():
    res = XE.run_all_external()
    (REP / "external.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (REP / "06_external.md").write_text(markdown(res), encoding="utf-8")
    print("[external]", figure(res))
    print(json.dumps({"추출_holdout2": res["추출_holdout2(최종 독립)"]["전체"],
                      "감성_test": res["감성_NSMC"]["test"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
