"""규칙 + TF-IDF 혼합 감성 분류(2026-12-08 3차: 규칙의 커버리지 한계 대응).

규칙이 판단한 리뷰(라벨 ±1)는 규칙 결과와 근거를 그대로 쓴다. 규칙이 중립(사전 무매칭·상쇄)일 때만
TF-IDF(char_wb 1-3) + 로지스틱 회귀가 판단한다. 각 예측에 '규칙'/'통계' 출처를 남겨
설명 가능한 부분과 그렇지 않은 부분을 구분한다.

왜 이 순서인가: 외부 평가에서 규칙은 판단한 것의 정확도가 높다(쇼핑 0.88). 하지만 커버리지가 낮다(0.47~0.76).
반대로 TF-IDF 는 항상 답하지만 근거를 설명할 수 없고 학습 데이터가 필요하다.
"""
from __future__ import annotations

import sentiment as ST


class HybridSentiment:
    def __init__(self, lexicon=None, cfg: ST.Cfg | None = None, C: float = 1.0):
        self.lexicon, self.cfg, self.C = lexicon, cfg or ST.Cfg(), C
        self.vec = self.clf = None

    def fit(self, texts, labels):
        """labels ∈ {0(부정), 1(긍정)}."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=1, sublinear_tf=True)
        self.clf = LogisticRegression(max_iter=2000, C=self.C)
        self.clf.fit(self.vec.fit_transform(texts), labels)
        return self

    def predict_one(self, text):
        """반환: {label ∈ {1, -1}, source ∈ {'규칙', '통계'}, rule_score, proba(통계일 때)}."""
        r = ST.score(text, self.cfg, lexicon=self.lexicon)
        if r["label"] != 0:
            return {"label": r["label"], "source": "규칙", "rule_score": r["score"], "proba": None}
        if self.clf is None:
            raise RuntimeError("fit() 먼저: 규칙이 중립인 리뷰는 통계 모델이 판단한다")
        p = float(self.clf.predict_proba(self.vec.transform([text]))[0][1])
        return {"label": 1 if p >= 0.5 else -1, "source": "통계", "rule_score": r["score"], "proba": round(p, 4)}

    def predict(self, texts):
        """규칙 판단을 먼저 모두 하고, 중립인 것만 한 번에 벡터화한다(속도)."""
        rules = [ST.score(t, self.cfg, lexicon=self.lexicon) for t in texts]
        rest = [i for i, r in enumerate(rules) if r["label"] == 0]
        probs = self.clf.predict_proba(self.vec.transform([texts[i] for i in rest]))[:, 1] if rest else []
        out = [{"label": r["label"], "source": "규칙", "rule_score": r["score"], "proba": None} for r in rules]
        for i, p in zip(rest, probs):
            out[i] = {"label": 1 if p >= 0.5 else -1, "source": "통계", "rule_score": rules[i]["score"],
                      "proba": round(float(p), 4)}
        return out
