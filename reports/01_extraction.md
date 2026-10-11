# 01 정보추출 평가

직접 작성 코퍼스 74문장 · 정답 출현 71개.

| 패턴 | P | R | F1 | TP | FP | FN | 정답문장수 |
|---|---|---|---|---|---|---|---|
| email | 1.0 | 1.0 | 1.0 | 14 | 0 | 0 | 13 |
| phone | 1.0 | 1.0 | 1.0 | 16 | 0 | 0 | 15 |
| date | 1.0 | 1.0 | 1.0 | 16 | 0 | 0 | 15 |
| money | 1.0 | 1.0 | 1.0 | 13 | 0 | 0 | 13 |
| url | 1.0 | 1.0 | 1.0 | 12 | 0 | 0 | 11 |

## 평가 방법과 한계

정규화된 값의 **출현별 multiset**로 TP/FP/FN을 계산한다. 같은 예측을 gold 한 번에 두 번 맞출 수 없다. P=TP/(TP+FP), R=TP/(TP+FN), F1=2PR/(P+R). FP/FN 원문은 extraction.json에 저장한다.

코퍼스와 규칙을 **같은 사람이 함께** 만들었다. 자체 코퍼스 1.000을 외부 고객 문의의 완벽한 성능으로 해석하지 않는다. 0건짜리 FP/FN 목록도 실제 결과이며, 별도 한계 진단의 gold를 비워 성공으로 만들지 않는다.

## 패턴별 실제 표기 변형(각 3종)

| 패턴 | 변형 | 입력 | gold | 실측 | 일치 |
|---|---|---|---|---|---|
| email | 기본 | user@domain.com | ['user@domain.com'] | ['user@domain.com'] | True |
| email | 점·서브도메인 | user.name@sub.domain.co.kr | ['user.name@sub.domain.co.kr'] | ['user.name@sub.domain.co.kr'] | True |
| email | 태그·대문자 | CS+ticket@SHOP.CO.KR | ['cs+ticket@shop.co.kr'] | ['cs+ticket@shop.co.kr'] | True |
| phone | 하이픈·서울4자리 | 02-1234-5678 | ['02-1234-5678'] | ['02-1234-5678'] | True |
| phone | 공백·지역번호 | 031 1234 5678 | ['031-1234-5678'] | ['031-1234-5678'] | True |
| phone | 점·휴대전화 | 010.1234.5678 | ['010-1234-5678'] | ['010-1234-5678'] | True |
| date | 한글 | 2024년 1월 15일 | ['2024-01-15'] | ['2024-01-15'] | True |
| date | 슬래시 | 2024/01/15 | ['2024-01-15'] | ['2024-01-15'] | True |
| date | 하이픈 | 2024-01-15 | ['2024-01-15'] | ['2024-01-15'] | True |
| money | 쉼표·원 | 10,000원 | [10000] | [10000] | True |
| money | 복합 단위 | 1억 2천만원 | [120000000] | [120000000] | True |
| money | 외화 기호 | $100 | [130000] | [130000] | True |
| url | HTTPS·쿼리 | https://www.example.com/path?query=value | ['https://www.example.com/path?query=value'] | ['https://www.example.com/path?query=value'] | True |
| url | HTTP·포트 | http://example.com:8080/a | ['http://example.com:8080/a'] | ['http://example.com:8080/a'] | True |
| url | www·스킴생략 | www.example.co.kr/path | ['www.example.co.kr/path'] | ['www.example.co.kr/path'] | True |

## 실제 실패 5건과 원인

다음은 필수 예시 외의 형식/범위를 겨냥한 **진단용 challenge**다. 전부를 일반화 성능 표본으로 쓰지 않는다. 정책상 미지원과 값 일부 소실을 구분하고 원문·gold·실측을 공개한다.

| id | 패턴 | 유형 | 입력 | gold | 실측 | FP | FN | 원인 |
|---|---|---|---|---|---|---|---|---|
| L11 | email | quoted local part | 메일 "user name"@example.com | ['"user name"@example.com'] | [] | 0 | 1 | 인용된 로컬파트의 공백/이스케이프 파싱은 미지원. |
| L12 | date | day month year | 기한 15 March 2024 | ['2024-03-15'] | [] | 0 | 1 | 영문 일/월/연 순서는 현재 월/일/연 확장과 별도이다. |
| L13 | phone | foreign country | 전화 +1-202-555-0123 | ['+1-202-555-0123'] | [] | 0 | 1 | 국제번호는 한국 +82만 지원하고 타국가 번호는 미지원. |
| L14 | money | won symbol | 가격 ₩1000 | [1000] | [] | 0 | 1 | 원화 기호 접두사 파싱은 숫자+원 접미사 지원과 별도이다. |
| L15 | url | IP literal | 링크 http://192.0.2.1/path | ['http://192.0.2.1/path'] | [] | 0 | 1 | URL 호스트는 도메인 기반 검증으로 IP literal은 미지원. |

## 기존 형식 섭동(수정 후)

| 섭동 | P | R | F1 | 변화 |
|---|---|---|---|---|
| URL 스킴 대문자 | 1.0 | 1.0 | 1.0 | 0.0 |
| 전화번호 구분자에 공백 | 1.0 | 0.9859 | 0.9929 | -0.0071 |
| 금액 단위 앞 공백 | 1.0 | 1.0 | 1.0 | 0.0 |
| 날짜 한글 표기 공백 제거 | 1.0 | 1.0 | 1.0 | 0.0 |
| 이메일 대문자 | 1.0 | 1.0 | 1.0 | 0.0 |
| 문장 끝 마침표 추가 | 1.0 | 1.0 | 1.0 | 0.0 |
| 첫 공백 → 줄바꿈 | 1.0 | 1.0 | 1.0 | 0.0 |

모든 기존 섭동을 통과해도 보편적 강건성이 입증되는 것은 아니다. 별도 challenge에서는 미지원이 남는다.
