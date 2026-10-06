"""그림 4장 — 숫자를 표로만 두지 않고 '어디서 무너지는지' 를 눈으로 보게 한다."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from _common import save

PATTERN_KO = {"email": "이메일", "phone": "전화번호", "date": "날짜", "money": "금액", "url": "URL"}


def fig01_extraction_pr(ex_result: dict, rob: dict):
    names = list(PATTERN_KO)
    labels = [PATTERN_KO[n] for n in names]
    p = [ex_result["패턴별"][n]["P"] for n in names]
    r = [ex_result["패턴별"][n]["R"] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(labels))
    ax = axes[0]
    ax.bar(x - 0.2, p, 0.4, label="정밀도(P)")
    ax.bar(x + 0.2, r, 0.4, label="재현율(R)")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("패턴"); ax.set_ylabel("P · R")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    ax.set_title("원본 코퍼스(74문장) — 규칙과 코퍼스를 함께 만들었으므로 1.000 은 '당연한 값'")

    ax = axes[1]
    rows = rob["표"]
    lab = [x["섭동"] for x in rows]
    delta = [x["F1_변화"] for x in rows]
    colors = ["#c0392b" if d < 0 else "#7f8c8d" for d in delta]
    ax.barh(np.arange(len(lab)), delta, color=colors)
    ax.set_yticks(np.arange(len(lab))); ax.set_yticklabels(lab, fontsize=9)
    ax.set_xlabel("F1 변화 (원본 대비)"); ax.set_ylabel("섭동")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title("형식을 살짝 비틀면 바로 무너진다(강건성)")
    fig.tight_layout()
    return save(fig, "01_extraction_pr.png", "정보추출 P·R 과 섭동 강건성")


def fig02_ablation(ab: dict):
    rows = ab["표"]
    names = [r["설정"] for r in rows]
    acc = [r["정확도"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    y = np.arange(len(names))
    ax.barh(y, acc, color="#2980b9")
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9)
    ax.set_xlim(0, 1.0); ax.set_xlabel("이진 정확도(108건)"); ax.set_ylabel("설정")
    ax.axvline(0.5, ls="--", c="gray", lw=0.8)
    ax.set_title("규칙을 하나씩 켤 때 — 부정어가 전부를 만들고, 나머지는 0")

    ax = axes[1]
    fix = [len(r["새로_맞은"]) for r in rows]
    brk = [len(r["새로_틀린"]) for r in rows]
    ax.bar(y - 0.2, fix, 0.4, label="이전 설정이 틀렸는데 맞은 것")
    ax.bar(y + 0.2, brk, 0.4, label="이번 설정에서 새로 틀린 것")
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("문장 수"); ax.set_ylabel("설정")
    ax.legend(fontsize=8); ax.set_title("정확도가 같아도 오답은 교체된다(정확도 단일 지표의 함정)")
    fig.tight_layout()
    return save(fig, "02_ablation.png", "감성 규칙 Ablation")


def fig03_sweeps(win: list, thr: list):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.plot([r["창"] for r in win], [r["정확도"] for r in win], "o-", label="정확도")
    ax.plot([r["창"] for r in win], [r["macro_F1"] for r in win], "s--", label="macro-F1")
    ax.set_xlabel("부정어 탐색 창(토큰 수)"); ax.set_ylabel("점수")
    ax.set_ylim(0.6, 1.0); ax.legend(); ax.grid(alpha=0.3)
    ax.set_title("'뒤 3토큰' 의 근거 — 2토큰이면 충분하고 3 이상은 차이가 없다")

    ax = axes[1]
    ax.plot([r["임계값"] for r in thr], [r["정확도"] for r in thr], "o-", label="이진 정확도")
    ax.plot([r["임계값"] for r in thr], [r["3class_정확도"] for r in thr], "s--", label="3-class 정확도")
    ax.plot([r["임계값"] for r in thr], [r["중립예측수"] / 108 for r in thr], "^:", label="중립 예측 비율")
    ax.set_xlabel("중립 임계값 τ"); ax.set_ylabel("점수 / 비율")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax.set_title("τ ≤ 0.5 는 평탄, 1.0 이상에서 붕괴 — '0.5' 는 데이터가 정한 값이 아니다")
    fig.tight_layout()
    return save(fig, "03_sweeps.png", "부정 창·중립 임계값 스윕")


def fig04_rule_vs_stat(rv: dict):
    rows = rv["표"]
    n = [r["학습_n"] for r in rows]
    acc = [r["통계_CV_acc"] for r in rows]
    std = [r["통계_CV_std"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.errorbar(n, acc, yerr=std, marker="o", capsize=4, label="규칙 vs 통계: TF-IDF+LR (5-fold×4 반복 CV)")
    ax.axhline(rv["규칙_acc"], color="#c0392b", ls="--", label=f"규칙 기반(학습량 무관, {rv['규칙_acc']:.3f})")
    ax.set_xlabel("학습 문장 수"); ax.set_ylabel("CV 정확도")
    ax.set_ylim(0, 1.0); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax.set_title("108건에서는 교차점이 나오지 않는다 — 규칙의 지식은 '데이터 0' 이 아니라 '노동' 이다")
    fig.tight_layout()
    return save(fig, "04_rule_vs_stat.png", "규칙 vs 통계 학습곡선")
