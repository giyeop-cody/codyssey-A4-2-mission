"""외부 실제 데이터: 고정 커밋 URL에서 받아 SHA256으로 확인하고 data/external/ 에 캐시한다.

원본 텍스트는 레포에 넣지 않는다(재배포·개인정보 문제). 평가용 gold 만 커밋한다.

| 이름 | 출처 | 라이선스/비고 |
|---|---|---|
| petitions_2017-09 / -11 | lovit/petitions_archive @03dc3f3 — 청와대 국민청원(2017-09·2017-11 수집분) 원문 | 공개 게시글 아카이브. 재배포하지 않고 런타임에 내려받음 |
| nsmc_train / nsmc_test | e9t/nsmc @cc0670e — 네이버 영화 리뷰 감성 | CC0 1.0 |
| knu_lexicon | park1200656/KnuSentiLex @c95a8a9 — KNU 한국어 감성사전(군산대 Data Intelligence Lab, 2018) | 라이선스 파일 없음 → 재배포하지 않고 출처만 표기, 외부 평가의 비교 변형에만 사용 |
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "external"

SOURCES = {
    "petitions_2017-09": dict(
        url="https://raw.githubusercontent.com/lovit/petitions_archive/"
            "03dc3f3d69e03a0a4885350c6991e328fc0a6b81/petitions_2017-09",
        sha256="7efd889a289a1667a60edfe6eb5800904885552cbeb094d6098207c102a0f28c"),
    "petitions_2017-11": dict(
        url="https://raw.githubusercontent.com/lovit/petitions_archive/"
            "03dc3f3d69e03a0a4885350c6991e328fc0a6b81/petitions_2017-11",
        sha256="368f9135ac713d319c49c8b87ee7a8d76294de87dd7b48a96b8abbe259cf0b7b"),
    "petitions_2017-12": dict(
        url="https://raw.githubusercontent.com/lovit/petitions_archive/"
            "03dc3f3d69e03a0a4885350c6991e328fc0a6b81/petitions_2017-12",
        sha256="a7b855226f06b0d43e499a19b85f3327519489e4e049b0e3f78a0e975b4ffbde"),
    "petitions_2018-01": dict(
        url="https://raw.githubusercontent.com/lovit/petitions_archive/"
            "03dc3f3d69e03a0a4885350c6991e328fc0a6b81/petitions_2018-01",
        sha256="ccf564cd45276e34b07c9192d6e92943eab554a762e405e636e9438ef850e9ac"),
    "petitions_2018-02": dict(
        url="https://raw.githubusercontent.com/lovit/petitions_archive/"
            "03dc3f3d69e03a0a4885350c6991e328fc0a6b81/petitions_2018-02",
        sha256="75ac961e765beff3ecd8247946dc1cbd361de58fff95e8eb6f79742f577f9994"),
    "petitions_2018-03": dict(
        url="https://raw.githubusercontent.com/lovit/petitions_archive/"
            "03dc3f3d69e03a0a4885350c6991e328fc0a6b81/petitions_2018-03",
        sha256="ac7383c93dfdb8727b9a3c82b5cc5b977d7165b8d52b80561478edb5cd854568"),
    # 네이버 쇼핑 구매 리뷰 20만(별점 1,2,4,5). bab2min/corpus, README 'Public Domain'. 고객 리뷰 도메인 검증용.
    "naver_shopping": dict(
        url="https://raw.githubusercontent.com/bab2min/corpus/"
            "62f3097b6c6974cecda5571f2cd2b64aa3b7f01e/sentiment/naver_shopping.txt",
        sha256="dc4d1aca0a148671cbe80bcb81962eee297370acab42be93c1617ce9336479c0"),
    "nsmc_train": dict(
        url="https://raw.githubusercontent.com/e9t/nsmc/cc0670e872d4ac27bfe36c87456783004b39ef6c/ratings_train.txt",
        sha256="e03b7d14e9e41be8d464a28057cd25d7396c53e67aa7fd5f7e552c59b0ee2940"),
    "nsmc_test": dict(
        url="https://raw.githubusercontent.com/e9t/nsmc/cc0670e872d4ac27bfe36c87456783004b39ef6c/ratings_test.txt",
        sha256="8ac9f64052f11dbf6ae0acb5e038f03d90a76f0eda7820cfb3a92d02edfcebda"),
    "knu_lexicon": dict(
        url="https://raw.githubusercontent.com/park1200656/KnuSentiLex/"
            "c95a8a9bcb78ef92e3f8ddd277abaf31451d9f23/data/SentiWord_info.json",
        sha256="a455872e74a18330ea7c7938402acd236eb1d3efbc6f3ffe3510ba0503feae20"),
}


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str, offline: bool = False) -> pathlib.Path:
    """캐시가 있고 해시가 맞으면 재사용, 아니면 내려받는다. 해시 불일치는 즉시 실패."""
    src = SOURCES[name]
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / name
    if path.exists() and sha256(path) == src["sha256"]:
        return path
    if offline:
        raise FileNotFoundError(f"{name}: 캐시 없음(offline). scripts/evaluate_external.py 를 네트워크에서 실행하라.")
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(src["url"], tmp)
    got = sha256(tmp)
    if got != src["sha256"]:
        tmp.unlink()
        raise ValueError(f"{name}: SHA256 불일치 {got} != {src['sha256']}")
    tmp.replace(path)
    return path


def available(name: str) -> bool:
    path = CACHE / name
    return path.exists() and sha256(path) == SOURCES[name]["sha256"]


def load_petitions(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_nsmc(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            ident, doc, label = line.rstrip("\n").split("\t")
            if doc.strip():
                rows.append((ident, doc, int(label)))
    return rows


def load_shopping(path):
    """(id, 리뷰, label) — 별점 4·5 → 1(긍정), 1·2 → 0(부정). id 는 파일 줄 번호."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            star, doc = line.rstrip("\n").split("\t", 1)
            if doc.strip():
                rows.append((f"shop{i}", doc, 1 if int(star) >= 4 else 0))
    return rows


def value_hash(value) -> str:
    """이메일/전화 gold 는 원문 대신 정규화 값의 해시로 커밋한다(실제 개인 연락처 비공개)."""
    return "sha256:" + hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:16]
