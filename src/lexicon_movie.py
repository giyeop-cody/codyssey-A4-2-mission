"""외부 평가(NSMC 영화 리뷰)용 사전 확장 — 기본 시스템(고객 문의 도메인)은 바꾸지 않는다.

1) 영화 리뷰 도메인 어간 66개(직접 작성, 2026-12-08)
   - 후보 선정: NSMC **train** 의 dev 표본(2000개, seed 7)에서 자체+KNU 사전으로도 중립이 된 리뷰의
     **빈도 상위 토큰**만 보고 골랐다. 극성·강도는 레이블을 보지 않고 사람이 판단했다.
   - NSMC test 표본은 이 목록과 설정을 고정한 뒤 한 번만 평가했다.
2) KNU 한국어 감성사전(군산대 Data Intelligence Lab, 2018; park1200656/KnuSentiLex@c95a8a9)
   - 재배포하지 않고 런타임에 내려받는다(external_data.fetch). 1어절 표면형 정확 일치 + 2자 이상 어근 접두 일치.

조회 순서: 자체 사전(core/domain) → 영화 도메인 어간 → KNU 표면형 → KNU 어근.
부정어·강조어·절 규칙은 sentiment.score 의 같은 코드를 그대로 쓴다.
"""
from __future__ import annotations

import json

import lexicon as LX

MOVIE_DOMAIN = {
    # 긍정
    "명작": 3, "걸작": 3, "수작": 2, "띵작": 3, "인생영화": 3, "꿀잼": 3, "존잼": 3, "개꿀잼": 3,
    "굿": 2, "good": 2, "짱": 2, "대박": 2, "강추": 3, "추천": 2, "재밌": 2, "재미있": 2,
    "감동": 2, "여운": 2, "몰입": 2, "킬링타임": 1, "웰메이드": 2, "최고": 3, "감동적": 2,
    "소름": 1, "울컥": 1, "뭉클": 2, "best": 3, "볼만": 2, "멋지": 2, "멋있": 2, "아름답": 2,
    # 부정
    "쓰레기": -3, "졸작": -3, "망작": -3, "노잼": -3, "재미없": -3, "재미가없": -3, "지루": -2,
    "뻔한": -2, "뻔하": -2, "진부": -2, "유치": -2, "아깝": -2, "아까운": -2, "아까움": -2,
    "구려": -2, "구리": -2, "똥": -2, "최악": -3, "별로": -2, "어색": -1, "실망": -2, "억지": -2,
    "엉망": -2, "발연기": -3, "막장": -2, "후회": -2, "짜증": -2, "허접": -2, "worst": -3,
    "돈아깝": -3, "시간아깝": -3, "젠장": -1, "개연성": -1, "오글": -2,
}


def load_knu(path):
    """(표면형 dict, 어근 dict). 어근은 2자 이상, 여러 항목 평균 극성 |p|≥1 만 사용."""
    data = json.loads(open(path, encoding="utf-8").read())
    exact, roots = {}, {}
    for row in data:
        try:
            pol = int(row["polarity"])
        except ValueError:
            continue
        if not pol:
            continue
        word, root = row["word"].strip(), row["word_root"].strip()
        if word and " " not in word:
            exact[word] = pol
        if " " not in root and len(root) >= 2:
            roots.setdefault(root, []).append(pol)
    roots = {k: sum(v) / len(v) for k, v in roots.items() if abs(sum(v) / len(v)) >= 1}
    return exact, roots


class CombinedLexicon:
    """sentiment.score(text, lexicon=CombinedLexicon(...)) 로 쓴다."""

    def __init__(self, movie: bool = True, knu=None):
        self.movie = movie
        self.exact, self.roots = knu if knu else ({}, {})
        self.name = "+".join(["자체"] + (["영화도메인66"] if movie else []) + (["KNU"] if knu else []))

    def lookup(self, tok: str):
        hit = LX.lookup(tok)
        if hit:
            return hit
        if self.movie:
            for n in range(min(len(tok), 6), 0, -1):
                stem = tok[:n]
                if stem in MOVIE_DOMAIN and (n >= 2 or tok == stem):
                    return (stem, float(MOVIE_DOMAIN[stem]), "movie", "어간접두")
        if tok in self.exact:
            return (tok, float(self.exact[tok]), "knu", "표면형")
        for n in range(min(len(tok), 6), 1, -1):
            if tok[:n] in self.roots:
                return (tok[:n], float(self.roots[tok[:n]]), "knu", "어근접두")
        return None
