"""커밋된 보고서를 몰래 고치지 않고 현재 구현/독립 지표 계산과 대조한다."""
import sys
import json
from pathlib import Path
import pytest
from sklearn.metrics import accuracy_score, f1_score

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import evaluate as EV
import extractors as EX
import lexicon as LX
import corpus_sentiment as CS
import run_all as RA
import record_gates as RG


def load(name):
    path=ROOT/'reports'/name
    assert path.exists(), f'{name} 누락: 기본 테스트는 재생성하지 않아야 함'
    return json.loads(path.read_text())


def test_extraction_report_matches_live_code():
    assert load('extraction.json')==RA.extraction_record()
    assert load('variants.json')==EV.variant_report()
    assert load('extraction_failures.json')==EV.failure_report()


def test_normalization_and_lexicon_reports_match_live_code():
    assert load('normalization.json')['표']==EX.normalization_table()
    assert load('lexicon.json')['사전통계']==LX.stats()
    cov=EV.lexicon_coverage()
    assert all(load('lexicon.json')[k]==v for k,v in cov.items())


def test_sentiment_report_matches_live_code_and_sklearn():
    actual=load('sentiment.json')
    live=EV.eval_sentiment()
    assert all(actual[k]==v for k,v in live.items())
    y=[c['label'] for c in CS.binary_cases()]
    pred=[actual['예측'][c['id']] for c in CS.binary_cases()]
    assert actual['이진_정확도']==round(accuracy_score(y,pred),4)
    assert actual['macro_F1']==round(f1_score(y,pred,labels=[-1,1],average='macro',zero_division=0),4)
    y3=[c['label'] for c in CS.CASES]
    pred3=[actual['예측'][c['id']] for c in CS.CASES]
    assert actual['macro_F1_3class']==round(f1_score(y3,pred3,labels=[-1,0,1],average='macro',zero_division=0),4)


def test_ablation_errors_and_sweeps_match_live_code():
    assert load('ablation.json')==EV.eval_ablation()
    assert load('misclassification.json')==EV.misclassification_report(EV.eval_sentiment())
    assert load('sweeps.json')=={'부정창':EV.sweep_window(),'중립임계값':EV.sweep_threshold()}


def test_gate_flags_are_recomputed_not_trusted():
    assert load('gates.json')==RG.build_gates()


def test_metrics_and_readme_are_consistent():
    m=load('metrics.json'); ex=load('extraction.json'); sen=load('sentiment.json'); lex=load('lexicon.json')
    assert m['추출_전체']==ex['전체'] and m['추출_패턴별']==ex['패턴별']
    assert m['감성_정확도']==sen['이진_정확도'] and m['감성_macroF1']==sen['macro_F1']
    assert m['감성_오답수']==sen['오답수'] and m['사전_어휘항목']==lex['사전통계']['어휘항목_수']
    block=RA.results_block(ex,load('normalization.json'),sen,lex,load('variants.json'),load('extraction_failures.json'),load('rule_vs_stat.json'))
    text=(ROOT/'README.md').read_text()
    actual=text.split('<!-- audit-results:start -->',1)[1].split('<!-- audit-results:end -->',1)[0].strip()
    assert actual==block


def test_empty_evaluation_division_policy_is_explicit():
    # 기존 정책: 해당 클래스의 gold도 예측도 없으면 P/R=1 (N/A에 해당).
    # 이 값으로 5패턴 구현을 판단하지 않는다. 필수 코퍼스는 패턴별 gold >=10이다.
    assert EV._pr(0,0,0)==(1.0,1.0,1.0)


def test_ablation_figure_error_counts_have_correct_axes(monkeypatch):
    import figures as FG
    import matplotlib.pyplot as plt
    monkeypatch.setattr(FG,'save',lambda fig,*args: fig)
    ab=EV.eval_ablation()
    fig=FG.fig02_ablation(ab)
    try:
        ax=fig.axes[1]
        assert [bar.get_width() for bar in ax.containers[0]]==[len(r['새로_맞은']) for r in ab['표']]
        assert [bar.get_width() for bar in ax.containers[1]]==[len(r['새로_틀린']) for r in ab['표']]
        assert ax.get_xlabel()=='문장 수' and ax.get_ylabel()=='설정'
    finally:
        plt.close(fig)


def test_statistical_learning_curve_shuffles_ordered_training_subsets(monkeypatch):
    import numpy as np
    import sklearn.model_selection as MS
    observed={}
    monkeypatch.setattr(EV,'_vec_grid',lambda *args: [])
    def curve(*args,**kwargs):
        observed.update(kwargs)
        return np.array([10]),np.array([[0.5]]),np.array([[0.5]])
    monkeypatch.setattr(MS,'learning_curve',curve)
    EV.rule_vs_statistical()
    assert observed.get('shuffle') is True
    assert observed['random_state']==EV.SEED
