# A4-2 — 정규식 정보 추출 + 감성 사전 (미션 제출물)

고객 문의 텍스트에서 **이메일·전화번호·날짜·금액·URL을 정규식으로 추출·정규화**하고,
**직접 구축한 감성 사전 + 토큰화 + 부정어/강조어 규칙**으로 문장 점수·라벨·근거를 반환한다.
원문은 이 규칙 기반 시스템과 평가·분석을 요구한다. 범용 의미 이해 모델이나 웹 서비스는 요구하지 않는다.

<!-- codyssey-links:start -->
## 🔗 Codyssey 연결

| 항목 | 링크 |
|---|---|
| **과제** | **A4-2** — 글 속에 숨은 정보와 기분(좋음/나쁨)을 자동으로 뽑아내기 · 심화(Advanced) 「AI/SW 심화」 · 자연어 처리(NLP) · 70h |
| 미션 원문 (정의서) | [`A4-2/a4-2-description.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A4-2/a4-2-description.md) · [`A4-2-mission.jpg`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A4-2/a4-2-mission.jpg) · [`meta.json`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A4-2/meta.json) |
| 이 과제 연결 카드 | [`A4-2/links.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A4-2/links.md) |
| 전체 연결 대장 | [`LINKS.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/LINKS.md) · 진행 현황 [`PROGRESS.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/PROGRESS.md) · [원문 API URL 41개](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/codyssey-all-urls.md) |
| 과정 허브 | [codyssey-A-studylog-hub](https://github.com/giyeop-cody/codyssey-A-studylog-hub) `missions/A4-2/` · `repos/A4-2/` 서브모듈 |
| 통합 레포 | [codyssey](https://github.com/giyeop-cody/codyssey) → `A4-2/`(제출물) · `A4-2-studylog/`(학습기록) 서브모듈 |
| A→M 연결 | [codyssey-AI-Applied](https://github.com/giyeop-cody/codyssey-AI-Applied) '다음 단계 (M 과정 연결)' |
| 같은 과제의 다른 레포 | <sub>학습기록(스터디)</sub> [giyeop-cody/codyssey-A4-2-studylog](https://github.com/giyeop-cody/codyssey-A4-2-studylog) 🔒 |
| 같은 과목 다른 과제 | [A4-1](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A4-1/links.md) |

> 🔒 = 비공개 레포. 상태·pin 커밋은 연결 카드와 `PROGRESS.md` 에 있다. 이 표는 2026-10-10 기준이며 미션 원문 3종은 원본 데이터라 진행 상태를 쓰지 않는다.
<!-- codyssey-links:end -->

## 검증 상태 (2026-10-11 재검증)

기존 57개 테스트/20·20 자가검사 통과만으로 '완료'라고 판단한 것은 부족했다.
별도 고정 probe 27항목에서 **7 통과/20 실패**를 관측하고 회귀 테스트를 추가했다.
20개에는 같은 원인의 중복·확장 범위·보수적 셈 기준도 포함하므로 20개의 필수 조항 위반으로 해석하지 않는다.

수정 후 **과제 필수 제출물과 기능·평가 항목은 자체 재현 검증 범위에서 충족**한다.
공식 플랫폼 제출/동료·공식 평가 통과, 외부 데이터 일반화, 선택 보너스 전체 완료는 별도이며 미확인이다.
계획·학습·트러블슈팅·원문 평가 **17문항의 실제 답변**은
[스터디 로그 재검증 기록](https://github.com/giyeop-cody/codyssey-A4-2-studylog/blob/main/docs/09-reverification-log-2026-10-11.md)과
[평가 답변](https://github.com/giyeop-cody/codyssey-A4-2-studylog/blob/main/docs/10-evaluation-answers-2026-10-11.md)에 남긴다.

## 설치 및 실행

Python 3.13에서 검증했다. 일반 의존성 범위는 `requirements.txt`, 검증한 정확한 버전은 `requirements-verified.txt`다.
데이터는 `src/corpus_*.py`에 직접 작성되어 있고 외부 데이터 다운로드/API/GPU는 필요하지 않다.
한글 그림에는 Noto Sans CJK/NanumGothic 등 CJK 글꼴이 필요하다. 없는 환경에서는 글리프 경고/깨짐이 날 수 있다.
Ubuntu/Debian의 선택 설치 예: `sudo apt-get install fonts-noto-cjk`. 이번 검증 환경에서는 CJK 글꼴로 그림을 직접 확인했다.

```bash
git clone https://github.com/giyeop-cody/codyssey-A4-2-mission.git
cd codyssey-A4-2-mission
python -m venv .venv
.venv/bin/python -m pip install -r requirements-verified.txt
.venv/bin/python scripts/run_all.py                  # JSON/Markdown/그림/README 수치/게이트 재생성
MISSION_STRICT=1 .venv/bin/python -m pytest -q        # 현재 산출물을 변경하지 않고 검증
.venv/bin/python scripts/check_requirements.py       # 필수 조항 + 더 강한 자체 검증
```

Windows에서는 `.venv/bin/python`을 `.venv\Scripts\python.exe`로 바꾼다.
레포가 private이므로 clone에는 **평가자의 접근 권한**이 필요하다. 인증정보를 원격 URL에 넣지 않는다.

- `python scripts/record_gates.py`: 보고서의 게이트만 다시 계산(실패 시 exit 1).
- `MISSION_BOOTSTRAP=1 python -m pytest -q`: **명시적으로** 보고서 재생성 후 검사(세션당 1회).
- 기본/STRICT 테스트는 증거가 없어도 몰래 재생성하지 않는다. 저장된 PASS 플래그도 live 계산과 비교한다.

## 현재 평가 결과 (run_all이 자동 갱신)

<!-- audit-results:start -->
| 항목 | 현재 산출물의 실측값 |
|---|---|
| 추출 자체 코퍼스 | 78문장 · TP 78 / FP 0 / FN 0 · P/R/F1 1.0/1.0/1.0 |
| 표기 변형 | 15/15개 실제 입력 통과(패턴별 3종) |
| 확장 한계 진단 | 실제 실패 6건 — 필수 표기와 분리하여 원문/gold/예측/원인 공개 |
| 정규화 | 36/36 일치; 날짜 달력/윤년·서울 02·0원·URL 포트 포함 |
| 감성 이진 gold | 108건 · Accuracy 0.8889 · macro-F1(labels=−1,+1) 0.9393 · 오분류 12건 |
| 중립 출력 정책 | 이진 gold에서 중립 예측 11건(Accuracy에서는 오답) · 예측 커버리지 0.8981 |
| 감성 3-class | 120건 · Accuracy 0.9 · macro-F1 0.8548 |
| 사전 | 서로 다른 어휘 항목 205개(core 175 / domain 30) · 고유 표면형 894개 |
| 커버리지 | 무매칭 16/120문장(0.1333) — 크기만으로 성능을 보증하지 않음 |
| 통계 비교(선택·탐색적) | TF-IDF+LR 최고 CV Accuracy 0.5721; 규칙의 자체 코퍼스 Accuracy와 일반화 우열 비교 금지 |
<!-- audit-results:end -->

## 1. 정보 추출과 정규화

`src/patterns.py`에 5패턴의 정규식과 그룹·수량자·lookaround 설명 주석이 있다.
`src/extractors.py`는 후보 스팬 → 충돌 해결 → 정규화를 거쳐 `{type, raw, span, value}`를 반환한다.
패턴별 실제 3종 표기와 결과는 `reports/variants.json` 및 `reports/01_extraction.md`에 있다.

```python
import sys
sys.path.insert(0, 'src')
from extractors import extract_by_type
from sentiment import score
print(extract_by_type('02-1234-5678, 2024년 1월 15일, 1억 2천만원, user@domain.com'))
print(score('전혀 좋지 않다'))                    # 부정 부사와 '않다'를 두 번 반전하지 않음
print(score('영화가 재미없는 건 아니야'))          # 부정 극성어 + 부정 → 약한 긍정
```

### 정규화 정책

| 입력 | 반환/정책 |
|---|---|
| `2024년 1월 15일`, `2024/01/15`, `2024-01-15` | `2024-01-15`; 실제 달력/윤년 확인, 연도 1900~2100 |
| `2024-02-31`, `2023-02-29` | None(존재하지 않는 날짜), 추출 결과에서 제외 |
| `02-1234-5678`, `0212345678` | `02-1234-5678`; 서울 지역번호는 2자리 |
| `10,000원`, `1억 2천만원`, `0원`, `1.5만원`, `-100원` | `10000`, `120000000`, `0`, `15000`, `-100` |
| `예정, $100, 10,000원`, `3,000원,5,000원` | `130000`, `10000` / `3000`, `5000`; 숫자는 3자리 콤마 그룹만 허용해 문장 쉼표를 숫자에 삼키지 않음 (`1,0000원`은 미추출) |
| `$100` | `130000`; FX={USD:1300, EUR:1400, JPY:9} 고정 환산, 실시간 환율 아님 |
| 소수 원화/환산값 | Decimal `ROUND_HALF_UP`으로 원화 정수 반올림 |
| 이메일 | 전체 소문자; local-part의 대소문자 구별을 유지하지 않는 명시적 정책. 한글 로컬파트(`홍길동@example.com`)·IDNA 검증 한글 도메인(`user@도메인.한국`)도 추출 |
| `test.user@sub.domain.co.kr입니다`, `user@domain.co.kr로` | `test.user@sub.domain.co.kr`, `user@domain.co.kr`; ASCII TLD 뒤 붙여쓴 조사는 TLD 경계에서 자름 |
| `https://example.com/a입니다.`, `www.example.com/path에서` | `https://example.com/a`, `www.example.com/path`; ASCII 문자 바로 뒤의 조사/어미 목록만 자르므로 `…?price=3만원`, `…/wiki/고양이` 같은 한글 경로는 보존 |
| `HTTPS://EXAMPLE.COM:8443/Path?q=A` | `https://example.com:8443/Path?q=A`; path/query 대소문자 보존 |
| 2자리 연도/연월만/대표번호/스킴·www 없는 URL | 기본 추출 범위 밖; 실제 누락 사례는 진단에서 따로 공개 |

우선순위는 **URL > EMAIL > PHONE > DATE > MONEY**다. URL 안의 금액은 중첩 추출하지 않는다.
`1,000원권`은 이 레포가 금액 산출에서 제외하는 문맥 정책이다. 지폐 액면가가 화폐가 아니라는 뜻이 아니다.

### 실제 성공·실패 사례와 성능 해석

기본 코퍼스와 규칙은 **같은 사람이 함께** 만들었다. P/R=1.000은 이 자체 코퍼스에서의 값이지 외부 고객 문의에서 완벽하다는 증거가 아니다.
P=TP/(TP+FP), R=TP/(TP+FN); 정규화된 값의 **출현별 multiset**로 비교하여 과다 예측을 중복 TP로 세지 않는다.

실제 한계 진단(전체 원문·gold·예측·FP/FN·원인: `reports/extraction_failures.json`, `reports/01_extraction.md`).
과거 README에 있던 `1588-1234`·`홍길동@example.com`·`삼만원`·`March 15, 2024`·`a_(b)`·`www.example.com?x=1`은
이후 확장으로 **현재는 정상 추출**되므로 실패 표에서 뺐다(회귀 테스트 `tests/test_evaluation_improvements.py`가 유지).
현재 run_all이 실제로 관측하는 실패는 아래 **6건**이다.

| 유형 | 입력 | 실제 결과 | 원인 |
|---|---|---|---|
| 인용 로컬파트 | `"user name"@example.com` | 미추출 | 인용부호·공백 로컬파트 파싱 미지원 |
| 영문 일/월/연 | `15 March 2024` | 미추출 | 월/일/연 순서만 지원 |
| 해외 국제번호 | `+1-202-555-0123` | 미추출 | +82 이외 국가번호 미지원 |
| 원화 기호 접두사 | `₩1000` | 미추출 | 숫자+`원` 접미사만 지원 |
| IP 호스트 URL | `http://192.0.2.1/path` | 미추출 | 도메인 기반 호스트 검증 |
| 한글 TLD + 조사 | `user@도메인.한국으로` | `user@도메인.한국으로` | 한글 TLD와 붙여쓴 조사의 경계를 정할 수 없음 |

이 진단은 일부러 어려운 확장 입력을 고른 것이므로 일반화 성능 표본이 아니다.
미지원 정보를 빈 gold로 바꾸어 '함정 통과'라고 하지 않는다. 5건 요구를 유형 이름 5개로 대신하지 않는다.
기존 7개 형식 섭동을 모두 통과한 것도 이 진단의 실패나 모든 URI 문법을 해소했다는 뜻은 아니다.

## 2. 감성 규칙·평가·오분류

`src/lexicon.py`: 직접 작성한 어휘, 표면형, 출처(core/domain), 점수(±1/±2/±3), 꼬리 whitelist.
**표면형 중복은 제외**하고 어휘 항목 수와 활용형 수를 별도로 보고한다. '200단어' 해석 위험을 없애기 위해 서로 다른 어휘도 200개 이상 확보했다.

`src/sentiment.py`: 정규식 토큰화 → 절 분리 → 사전 매칭 → 규칙 배수 → 점수 합산.
점수=Σ(사전 점수 × 강조/완화 배수 × (−d)^n), 기본 d=0.5.
`좋지 않다`는 −1, `좋다`는 +2, `매우 좋다`는 +3, `나쁘지 않다`와 `재미없는 건 아니야`는 약한 긍정 +1이다.
부정 탐색은 절 안 최대 뒤 2토큰/직전 1토큰이며, 다음 감성어가 나오면 뒤 탐색을 멈춘다(단, `나쁘지도 좋지도 않아요`의 공유 부정 패턴은 예외).

- `전혀/절대/결코`는 부정 **강화 부사**이지 각각 독립적인 반전 연산자가 아니다.
- `double_neg=False`는 감쇠값 d=0.85 대조군 설정이다. 이중부정 전체를 끄는 실험이라고 주장하지 않는다.
- `score()`는 숫자뿐 아니라 어휘·부정수·배수·절별 근거를 반환한다.
- τ=0.5: 점수 >τ는 +1, <−τ는 −1, 그 외 0. 반대 속성이 상쇄돼도 전체 0으로 출력될 수 있다.
- 현재 출력은 3클래스다. 이진 gold에서도 중립 예측은 Accuracy에서 오답이며, 긍/부 F1은 해당 gold 클래스 FN으로 계산한다.

적용 전후 비교는 `reports/03_sentiment.md`의 A0~A5 **같은 데이터**의 Accuracy/F1/새로 맞음/새로 틀림 표다.
현재 설정의 **실제 오분류 12건**과 계산 근거는 `reports/04_errors.md`에 있다:
커버리지 5, 부정범위 1, 중립경계(상쇄) 4, Aspect 2.
예: `품질이 좋다고 할 수 없어요`는 허용 꼬리/부정 범위가 놓치며,
`음식은 맛있는데 가격이 비싸요`는 전체 점수 상쇄와 주석자의 지배적 극성 라벨이 충돌한다.
**새 규칙으로도 오답 개선이 0건이라는 과거 단정은 철회했다.** 가능한 모든 규칙을 실험한 적이 없다.

## 3. 규칙 기반 vs 통계 기반

규칙은 정해진 이메일/연락처/형식, 작은 데이터, 해석 가능한 결정이 필요한 경우에 적합하다.
TF-IDF/머신러닝은 어휘 분포로 일반화하고 충분한 학습 데이터가 있을 때 분류·검색에 적합하다.
규칙은 명시된 형식에서 정밀도가 높은 경향이 있지만, 새 표기·도메인·문맥을 놓쳐 재현율이 낮아지기 쉽다.
그 경향이 모든 데이터의 정리나 본 코퍼스 P/R의 필연적인 결과는 아니다.

보너스 비교(`reports/05_rule_vs_stat.md`)는 통계 repeated CV와 규칙의 자체 코퍼스 평가를 나란히 둔 **탐색적 비교**다.
규칙도 평가 문장 지식을 반영했으므로 독립적인 우열 판단으로 쓸 수 없다. CV 표준편차는 95% 신뢰구간이 아니다.

## 갭 표 — 필수 미달과 한계·선택 범위는 구분

| 항목 | 판정/남은 제한 |
|---|---|
| 필수 5패턴·변형·정규화·감성 규칙·평가/사례/README | 자체 데이터·회귀·산출물 일치 검증 범위에서 충족; 저장된 PASS만으로 판단하지 않음 |
| KNU/NSMC 미사용 | 원문은 직접 구축을 허용/공개 데이터는 추천. **필수 미달 아님**; 외부 커버리지는 별도 미검증 |
| gold 주석자 | 1인. 2인 일치도 κ 미측정, 주관적 감성 라벨 영향 있음 |
| 외적 타당도 | 독립 고객 문의/공개 holdout 미평가. '외적 타당도 0'이라는 수치를 측정한 것은 아님 |
| 반어·비꼼·복합 구문 | 선택/도전 범위. 범용 처리는 미지원; 특정 규칙 처리까지 원리적으로 불가능하다고 단정하지 않음 |
| 장거리/복합 이중부정 | 단일 패턴은 지원, 모든 부정 범위/구문은 아님. `나쁘지 않은 것은 아니다`도 실패하는 알려진 예 |
| 추출 확장 범위 | 국제번호/EAI/IDN/URI 괄호/한글 수사/영문 날짜 등 실제 한계 진단에서 실패 공개 |
| 보너스 1 | 주민번호/카드/전화/이메일 마스킹 예시. 주소 미구현, 유효성/Luhn 검사 없음 — **부분 구현** |
| 보너스 2 | 학습 n=25/43/60/86 탐색. 요구 보너스 10/100/1000 실험 미수행 — **부분 구현** |
| 보너스 3 | 속성 키워드/절 기반 예시 3문장, 정량 평가 없음 — **예시 구현** |
| 공식 제출·평가 | 플랫폼 제출 클릭/평가자 private 접근 권한/공식 통과 **미확인** |

## 구조와 검증 유지

```
src/     patterns → extractors → normalizers
         lexicon → sentiment; corpus_extract / corpus_sentiment / validation_cases
         evaluate / masking / figures / _common
scripts/ run_all / record_gates / check_requirements
reports/ JSON 실측 + 01~05 분석 + metrics/gates/variants/extraction_failures
figures/ 4개 평가 그림
tests/   원래 불변량 + audit_regressions + report_integrity
```

새 패턴은 RAW/PRIORITY/정규화 등록과 gold·변형·충돌 테스트를 함께 추가한다.
새 감성어는 ENTRIES에 출처·점수·활용형을 추가하고, **기존 오답·부정범위·Ablation**도 재검증한다.
이번 사전 확장에서 `부실해서 도움이 안 됐어요`가 새로 오분류된 것을 실제로 관측하여
부정 탐색이 다음 감성어를 넘어가지 않게 고쳤다. 사전 확장도 회귀를 만들 수 있다.
검증 전 계획과 실제 트러블슈팅은 별도 studylog에 보존하며,
`docs/learning-map.md`는 과거 자동 발췌라는 출처를 유지하고 현재 수치의 근거로 재사용하지 않는다.


## 평가 항목 대조 후 개선 (2026-10-11)

구현 보완과 재실행 결과는 [개선 기록](docs/evaluation-improvements.md)에 정리한다. 과제 문항별 답변과 검증 범위를 함께 표시하며, 관측 한계를 성공 수치로 바꾸지 않는다.

## 2026-10-11 원문 재검증

[독립 재검증 기록](docs/independent-reverification.md). 당시에는 미검증/원문 충돌이 남아 판정을 보류했으며, 이후 2026-10-12 재검증과 아래 2026-12-08 수정으로 갱신됐다.

## 2026-12-08 과제 원문 예시 재점검과 수정

과제 원문의 데이터셋 예시 문장을 그대로 넣어 기존 테스트가 놓친 실제 오류 2건을 관측하고 고쳤다.
기존 코퍼스는 이메일/URL 뒤를 항상 띄어 써서(`… 입니다`) 이 오류가 드러나지 않았다.

| 입력 | 수정 전 | 수정 후 |
|---|---|---|
| `이메일은 test.user@sub.domain.co.kr입니다` | `test.user@sub.domain.co.kr입니다` | `test.user@sub.domain.co.kr` |
| `https://example.com/a입니다` | `https://example.com/a입니다` | `https://example.com/a` |
| `총액 1억 2천만원 예정, $100, 10,000원` | `[120000000, 10000]` (`$100` 누락) | `[120000000, 130000, 10000]` |
| `3,000원,5,000원` | `[3000]` | `[3000, 5000]` |

- `src/patterns.py`: 이메일 TLD를 ASCII/비ASCII 대안으로 나누고, URL은 'ASCII 뒤 조사/어미 + 경계'에서 멈추게 했다. 금액 숫자는 3자리 콤마 그룹만 허용한다.
- 코퍼스에 붙여쓰기·문장 쉼표 문장 4개(X05~X08)를 추가했다(74→78문장). 회귀 테스트 15개를 `tests/test_audit_regressions.py`에 추가했다.
- 고치지 못한 경우(`user@도메인.한국으로`)는 한계 진단 L16으로 공개한다.
- 실패 표와 이메일 정책 설명이 현재 코드와 달랐던 부분(과거 '10건'/'ASCII 패턴')을 바로잡았다.
