# A4-2 평가 항목에 맞춘 산출물 개선

작성일: 2026-10-11

기존 제출물과 evalmap을 대조한 차이를 코드·산출물·재실행 근거로 보완했다. 성능이 낮은 대조군도 보고하고, 과제 조건의 수학적 충돌이나 실기기 미검증을 성공으로 바꾸지 않는다.

## 검증

`python -m pytest -q` — 109 passed, 24 warnings in 8.54s

실행 수치는 아래 재현 명령과 리포트에서 확인한다.

## Q1-01 — 지원 범위 개선

**문항 Q1-01**: 5가지 정보 추출 패턴(이메일, 전화번호, 날짜, 금액, URL)이 다양한 변형에서 정상 동작하는가?

**수정 후 답변**: 기존 10개 challenge의 gold를 유지하면서 대표번호/+82, Unicode 이메일·도메인, URL 괄호·www 쿼리, 단일 한글 수사 금액, 영문 월/일/연, 전각 전화 정규화를 보완해 10/10 통과했다. 원문 span은 문자 정규화 후에도 원문 위치로 복원한다. quoted email·다른 국가 번호·원화 기호·IP URL 등의 새로운 확장 한계는 그대로 보고한다.

**근거**: [src/patterns.py](../src/patterns.py) · [src/normalizers.py](../src/normalizers.py) · [src/extractors.py](../src/extractors.py) · [reports/extension-challenges.json](../reports/extension-challenges.json) · [tests/test_evaluation_improvements.py](../tests/test_evaluation_improvements.py)

## Q3-03, Q4-05 — 출력 정책·진단 보강

**문항 Q3-03**: "영화가 재미없는 건 아니야"와 같은 이중 부정을 시스템이 어떻게 처리하는지(또는 왜 처리하기 어려운지) 설명할 수 있는가?

**문항 Q4-05**: 복합 감성/중립 감성을 단일 점수로 처리할 때의 정책(레이블/출력)을 어떻게 설계할 것인가?

**수정 후 답변**: 기존 -1/0/+1 label을 유지하며 positive_score/negative_score/mixed/sentiment_kind를 추가해 감성 상쇄와 실제 중립을 구분한다. 안 좋지 않아요/안 나쁘지 않아요의 부정수=2를 새로 실측했고, 영화가 재미없는 건 아니야는 +1.0이다. 장거리 문법의 한계와 window 대조는 별도 프로브로 공개한다.

**근거**: [src/sentiment.py](../src/sentiment.py) · [scripts/evaluate_sentiment_controls.py](../scripts/evaluate_sentiment_controls.py) · [reports/sentiment-controls.json](../reports/sentiment-controls.json)
