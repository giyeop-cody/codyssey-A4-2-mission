"""기본/STRICT 검증은 산출물을 수정하지 않는다.

재생성은 MISSION_BOOTSTRAP=1일 때만 세션당 한 번 수행한다.
미구현/증거 누락은 기본에서 skip될 수 있으므로 제출 직전에는 STRICT를 사용한다.
STRICT는 needs()의 skip을 비활성화하여 실제 assert가 실패하게 한다.
"""
import os
import pathlib
import subprocess
import sys
import pytest

ROOT=pathlib.Path(__file__).resolve().parents[1]
STRICT=os.environ.get('MISSION_STRICT')=='1'
BOOTSTRAP=os.environ.get('MISSION_BOOTSTRAP')=='1'


def implemented():
    return any((ROOT/d).exists() for d in ('src','figures','notebooks')) or (ROOT/'reports/gates.json').exists()


def ensure_inputs():
    if not BOOTSTRAP:
        return
    if not (ROOT/'scripts/run_all.py').exists():
        return
    subprocess.run([sys.executable,'scripts/run_all.py'],cwd=ROOT,check=True,capture_output=True,text=True)


@pytest.fixture(autouse=True,scope='session')
def _bootstrap():
    ensure_inputs()


def gate_record(gid):
    import json
    path=ROOT/'reports/gates.json'
    assert path.exists(), f'{gid}: gates.json 누락. 기본 테스트는 복구하지 않음; 명시적으로 run_all을 실행하라.'
    gates=json.loads(path.read_text(encoding='utf-8'))
    assert gid in gates, f'{gid}: 게이트 항목 누락'
    rec=gates[gid]
    assert {'value','pass'} <= set(rec), f'{gid}: value/pass 필요'
    assert rec['pass'] is True, f"{gid}: FAIL — {rec['value']}"
    # 이 플래그 검사만으로 끝내지 않는다. test_report_integrity가 live 값을 대조한다.
    return rec


def needs(*rel):
    missing=[r for r in rel if not (ROOT/r).exists()]
    if not implemented():
        return pytest.mark.skipif(not STRICT,reason='미션 미구현 — STRICT에서는 실제 검증 실패')
    if missing:
        return pytest.mark.skipif(not STRICT,reason='산출물 누락: '+', '.join(missing))
    return pytest.mark.skipif(False,reason='')
