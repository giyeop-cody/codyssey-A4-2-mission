import json
import pathlib
import sys
import pytest
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from extractors import extract, extract_by_type, normalization_table
from sentiment import score

from validation_cases import LIMITATION_CASES
CASES = [dict(id=i,pattern=p,text=t,gold=g) for i,p,c,t,g,why in LIMITATION_CASES[:10]]
@pytest.mark.parametrize('case', CASES, ids=lambda c: c['id'])
def test_previous_challenges(case):
    assert extract_by_type(case['text'])[case['pattern']] == case['gold']

def test_fullwidth_original_span():
    text = '전화 ０１０－１２３４－５６７８'
    row = extract(text)[0]
    assert text[slice(*row['span'])] == row['raw']
    assert row['value'] == '010-1234-5678'

def test_mixed_is_distinguished_from_neutral():
    assert score('좋아요. 나빠요.')['mixed']
    assert not score('보통입니다.')['mixed']

def test_existing_normalization_policy():
    assert all(r['ok'] for r in normalization_table())
