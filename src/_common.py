"""공용: 폰트 · 그림 저장 검사(제목·축 라벨 누락 방지). A2-1 의 _common.py 와 같은 역할."""
from __future__ import annotations

import pathlib

import matplotlib

try:  # pragma: no cover
    _ip = get_ipython()  # type: ignore[name-defined]  # noqa: F821
except NameError:
    _ip = None
if _ip is None:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# 한글 라벨이 깨지면(tofu) 그 자체가 결함이다 → CJK 폰트를 명시하고, 없으면 DejaVu로 떨어져 한글 글리프 경고가 날 수 있다(README 설치 안내).
_KO_FONT = None
for cand in ("Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic", "Malgun Gothic", "AppleGothic"):
    try:
        if matplotlib.font_manager.findfont(matplotlib.font_manager.FontProperties(family=cand),
                                            fallback_to_default=False):
            _KO_FONT = cand
            break
    except Exception:
        continue
if _KO_FONT:
    plt.rcParams["font.family"] = [_KO_FONT, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
else:  # pragma: no cover
    plt.rcParams["font.family"] = ["DejaVu Sans"]

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"


def save(fig, name: str, title: str | None = None) -> pathlib.Path:
    """제목·축 라벨이 없으면 저장하지 않는다(빈 그림이 제출물로 섞이는 것 방지)."""
    ax = fig.axes[0] if fig.axes else None
    if ax is None:
        raise AssertionError(f"{name}: 축이 없다")
    if not ax.get_xlabel() or not ax.get_ylabel():
        raise AssertionError(f"{name}: x/y 축 라벨이 필요하다 — {ax.get_xlabel()!r}/{ax.get_ylabel()!r}")
    if title is not None:
        fig.suptitle(title)
    FIG.mkdir(exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def ko_font():
    return _KO_FONT
