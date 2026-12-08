"""2026-10-11 사전 고정 반례. 정상 동작을 기대하지 않고 실제 실패를 먼저 관측했다."""
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import extractors as EX
import evaluate as EV
import sentiment as ST
import lexicon as LX
from normalizers import normalize

@pytest.mark.parametrize('text,kind,gold', [
    ('02-1234-5678','phone',['02-1234-5678']),
    ('0212345678','phone',['02-1234-5678']),
    ('010 - 1234 - 5678','phone',['010-1234-5678']),
    ('9010123456789','phone',[]),
    ('12024-01-151','date',[]),
    ('2024-02-29','date',['2024-02-29']),
    ('2023-02-29','date',[]),
    ('2024-02-31','date',[]),
    ('2024년 4월 31일','date',[]),
    ('배송비 0원','money',[0]),
    ('1.5만원','money',[15000]),
    ('-100원','money',[-100]),
    ('$100.50','money',[130650]),
    ('1,00원','money',[]),
    ('HTTPS://www.example.com/path?q=1','url',['https://www.example.com/path?q=1']),
    ('https://example.com:8443/path?q=1','url',['https://example.com:8443/path?q=1']),
    ('https://EXAMPLE.COM/Path','url',['https://example.com/Path']),
    ('user..name@example.com','email',[]),
])
def test_new_extraction_cases(text,kind,gold):
    assert EX.extract_by_type(text)[kind] == gold

@pytest.mark.parametrize('text', ['전혀 좋지 않다','절대 좋지 않다','결코 좋지 않다'])
def test_negative_adverb_is_not_a_second_negator(text):
    res=ST.score(text)
    assert res['label'] == -1
    assert res['evidence'][0]['부정수'] == 1

def test_eval_example_double_negation():
    res=ST.score('영화가 재미없는 건 아니야')
    assert res['label'] == 1 and 0 < res['score'] < ST.score('재미있다')['score']

@pytest.mark.parametrize('pred,gold,expected', [
    (['a@b.com','a@b.com'],['a@b.com'],(1,1,0)),
    (['a@b.com'],['a@b.com','a@b.com'],(1,0,1)),
])
def test_evaluator_multiset_counts(monkeypatch,pred,gold,expected):
    monkeypatch.setattr(EV.EX,'extract_by_type',lambda t: {p: pred if p=='email' else [] for p in EV.PATTERN_NAMES})
    res=EV.eval_extraction([dict(id='MATH',text='mock',gold={'email':gold})])
    assert tuple(res['패턴별']['email'][k] for k in ('TP','FP','FN')) == expected
    assert res['패턴별']['email']['정답문장수'] == 1

def test_unique_lexicon_count_and_conservative_minimum():
    forms=LX.surface_forms()
    assert len(forms) == len(set(forms)) == LX.stats()['표면형_수']
    assert LX.stats()['어휘항목_수'] >= 200

def test_zero_money_and_calendar_normalization():
    assert normalize('money','0원') == 0
    assert normalize('date','2100-02-29') is None
    assert normalize('date','2000-02-29') == '2000-02-29'

def test_variants_are_observed_values_not_tp_counts():
    rows=EV.variant_report()
    for pattern in EV.PATTERN_NAMES:
        per=[r for r in rows if r['pattern']==pattern]
        assert len({r['변형'] for r in per if r['pass']}) >= 3

def test_failure_cases_are_real_observations_not_type_names():
    rows=EV.failure_report()
    assert len(rows) >= 5
    assert all(r['gold'] != r['got'] and r['id'] and r['text'] and r['설명'] for r in rows)


def test_lexicon_expansion_does_not_borrow_negation_from_next_sentiment_word():
    r=ST.score('설명서가 부실해서 도움이 안 됐어요')
    assert r['label'] == -1
    assert next(e for e in r['evidence'] if e['stem']=='부실')['부정수'] == 0


def test_shared_coordinated_negation_remains_neutral():
    r=ST.score('나쁘지도 좋지도 않아요')
    assert r['label']==0 and r['score']==0
    assert [e['부정수'] for e in r['evidence']]==[1,1]


# 2026-12-08: 과제 원문 예시('…co.kr입니다', '예정, $100, 10,000원')를 그대로 넣어 관측한 실제 오류.
@pytest.mark.parametrize('text,kind,gold', [
    ('이메일은 test.user@sub.domain.co.kr입니다', 'email', ['test.user@sub.domain.co.kr']),
    ('user@domain.co.kr로 보내주세요', 'email', ['user@domain.co.kr']),
    ('a@b.co.kr에서 확인', 'email', ['a@b.co.kr']),
    ('메일 user@도메인.한국', 'email', ['user@도메인.한국']),
    ('문의 홍길동@example.com', 'email', ['홍길동@example.com']),
    ('https://example.com/a입니다', 'url', ['https://example.com/a']),
    ('https://www.example.com입니다.', 'url', ['https://www.example.com']),
    ('www.example.com/path에서 확인', 'url', ['www.example.com/path']),
    ('HTTPS://EXAMPLE.COM:8443/Path?q=A로 접속', 'url', ['https://example.com:8443/Path?q=A']),
    ('https://shop.co.kr/item?price=3만원', 'url', ['https://shop.co.kr/item?price=3만원']),
    ('https://ko.wikipedia.org/wiki/고양이', 'url', ['https://ko.wikipedia.org/wiki/고양이']),
    ('총액 1억 2천만원 예정, $100, 10,000원', 'money', [120000000, 130000, 10000]),
    ('3,000원,5,000원', 'money', [3000, 5000]),
    ('$1,000.50', 'money', [1300650]),
    ('1,0000원', 'money', []),
])
def test_attached_particles_and_sentence_commas(text, kind, gold):
    assert EX.extract_by_type(text)[kind] == gold
