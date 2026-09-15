"""A4-2 통과 게이트 테스트 — 자동 생성(hub/tools/gen_mission_repos.py).

각 함수의 docstring 이 곧 검수표다. 조건에 적힌 숫자는 학습기록 레포의 실측값이며,
판정은 **이 레포의 산출물**(reports/*.json, figures/*, *.md)에 대해 내린다.
"""
import json
import pathlib
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0, str(pathlib.Path(__file__).parent))
from conftest import needs  # noqa: E402

def metric(name):
    f = ROOT / 'reports' / name
    return json.loads(f.read_text(encoding='utf-8')) if f.exists() else None

@needs()
def test_01_G1_5패턴_P_R_표_FP_FN_목록():
    """[G1] 5패턴 P·R 표 + FP/FN 목록 | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G1")

@needs()
def test_02_G2_케이스_표_정규화_전_후_실패는_None():
    """[G2] 케이스 표(정규화 전→후, 실패는 None) | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G2")

@needs()
def test_03_G3_어간_활용형_크기_커버리지_명시():
    """[G3] 어간+활용형 크기·커버리지 명시 | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G3")

@needs()
def test_04_G4_문장_50_라벨_100():
    """[G4] 문장 **≥50**, 라벨 **≥100** | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G4")

