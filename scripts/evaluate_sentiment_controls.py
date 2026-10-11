"""이중 부정·절 경계·혼합 감성의 실제 출력 비교. 범위를 넘어 문법 이해를 주장하지 않는다."""
import pathlib,sys,json
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from sentiment import score,Cfg
cases=['영화가 재미없는 건 아니야','안 좋지 않아요','안 나쁘지 않아요',
       '좋아요. 나빠요.','보통입니다.','영화가 재미없는 것이라고 생각하는 건 전혀 아니야']
rows=[{'text':t,'default':score(t),'wide_window':score(t,Cfg(window=6))} for t in cases]
assert any(e['부정수']>=2 for r in rows for e in r['default']['evidence'])
assert rows[3]['default']['mixed'] and not rows[4]['default']['mixed']
(ROOT/'reports/sentiment-controls.json').write_text(json.dumps({'rows':rows,'scope':'hand-authored scope probes, not aggregate accuracy; long-range syntax remains limited'},ensure_ascii=False,indent=2))
print([(r['text'],r['default']['score'],r['default']['sentiment_kind']) for r in rows])
