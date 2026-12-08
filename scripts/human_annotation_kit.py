"""사람 2인 감성 주석 키트(2026-12-08 3차).

Claude 는 사람 주석자를 대신할 수 없다. 현재 κ 0.9713 은 1차(작성자)와 2차(별도 모델 에이전트)의 일치도다.
이 스크립트는 사람이 바로 라벨을 붙일 수 있는 빈 시트를 만들고, 채운 시트로 κ 를 계산한다.

  python scripts/human_annotation_kit.py make                  # annotations/human_kit/sentiment_120_blank.csv 생성
  python scripts/human_annotation_kit.py kappa A.csv B.csv     # 두 사람의 Cohen κ + 1차 라벨과의 κ + 불일치 목록

시트는 시드 고정으로 섞는다. 1차 라벨·시스템 출력·카테고리는 넣지 않는다(맹검).
"""
import csv
import json
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
KIT = ROOT / "annotations" / "human_kit"
BLANK = KIT / "sentiment_120_blank.csv"
SEED = 20261208
LABELS = {"1": 1, "0": 0, "-1": -1, "긍정": 1, "중립": 0, "부정": -1}


def make(path=BLANK):
    import corpus_sentiment as CS
    rows = [(c["id"], c["text"]) for c in CS.CASES]
    random.Random(SEED).shuffle(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:   # BOM: 엑셀에서 한글이 깨지지 않게
        w = csv.writer(f)
        w.writerow(["id", "text", "label(1/0/-1)", "메모"])
        for i, t in rows:
            w.writerow([i, t, "", ""])
    return path


def read(path):
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            raw = (row.get("label(1/0/-1)") or "").strip()
            if raw not in LABELS:
                raise ValueError(f"{path}: {row['id']} 라벨 '{raw}' — 1/0/-1(또는 긍정/중립/부정)만 허용")
            out[row["id"]] = LABELS[raw]
    return out


def kappa(path_a, path_b):
    from sklearn.metrics import cohen_kappa_score
    import corpus_sentiment as CS
    a, b = read(path_a), read(path_b)
    first = {c["id"]: c["label"] for c in CS.CASES}
    if set(a) != set(first) or set(b) != set(first):
        raise ValueError("두 시트 모두 120개 id 를 빠짐없이 채워야 한다")
    ids = sorted(first)
    k = lambda x, y: round(cohen_kappa_score([x[i] for i in ids], [y[i] for i in ids]), 4)
    texts = {c["id"]: c["text"] for c in CS.CASES}
    return {"문장수": len(ids),
            "사람A_vs_사람B": {"일치": sum(a[i] == b[i] for i in ids), "Cohen_kappa": k(a, b)},
            "사람A_vs_1차라벨": k(a, first), "사람B_vs_1차라벨": k(b, first),
            "불일치(A≠B)": [{"id": i, "text": texts[i], "A": a[i], "B": b[i], "1차": first[i]}
                          for i in ids if a[i] != b[i]]}


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "make":
        print(make())
    elif len(sys.argv) == 4 and sys.argv[1] == "kappa":
        print(json.dumps(kappa(sys.argv[2], sys.argv[3]), ensure_ascii=False, indent=1))
    else:
        print(__doc__)
        sys.exit(2)
