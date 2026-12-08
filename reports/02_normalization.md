# 02 정규화 정책·전후 비교

고정 FX={'USD': 1300, 'EUR': 1400, 'JPY': 9}. 금액은 Decimal/HALF_UP으로 원화 정수에 반올림한다. 0과 None은 구분한다. 연도 1900~2100과 실제 달력/윤년을 검사한다. 서울 02는 2자리 지역번호다. URL의 scheme/host만 소문자, path/query/fragment 대소문자는 유지한다.

| 패턴 | 원문 | 값 | 기대 | 이유 | 일치 |
|---|---|---|---|---|---|
| date | 2024년 3월 15일 | 2024-03-15 | 2024-03-15 | 정규화 성공 | True |
| date | 2024/03/15 | 2024-03-15 | 2024-03-15 | 정규화 성공 | True |
| date | 2024-03-15 | 2024-03-15 | 2024-03-15 | 정규화 성공 | True |
| date | 2024. 3. 2. | 2024-03-02 | 2024-03-02 | 정규화 성공 | True |
| date | 24-03-15 | None | None | 패턴 미매칭(정책상 미추출) | True |
| date | 2024년 3월 | None | None | 패턴 미매칭(정책상 미추출) | True |
| date | 2024/13/45 | None | None | 정규화 거부(무효 값) | True |
| money | 10,000원 | 10000 | 10000 | 정규화 성공 | True |
| money | 1억 2천만원 | 120000000 | 120000000 | 정규화 성공 | True |
| money | 5천원 | 5000 | 5000 | 정규화 성공 | True |
| money | 3만원 | 30000 | 30000 | 정규화 성공 | True |
| money | 1백만원 | 1000000 | 1000000 | 정규화 성공 | True |
| money | $100 | 130000 | 130000 | 정규화 성공 | True |
| money | 1,000원권 | None | None | 패턴 미매칭(정책상 미추출) | True |
| phone | 010-1234-5678 | 010-1234-5678 | 010-1234-5678 | 정규화 성공 | True |
| phone | 02 123 4567 | 02-123-4567 | 02-123-4567 | 정규화 성공 | True |
| phone | 01012345678 | 010-1234-5678 | 010-1234-5678 | 정규화 성공 | True |
| phone | 031-1234-5678 | 031-1234-5678 | 031-1234-5678 | 정규화 성공 | True |
| email | CS-TEAM@SHOP.CO.KR | cs-team@shop.co.kr | cs-team@shop.co.kr | 정규화 성공 | True |
| email | user @ domain .com | None | None | 패턴 미매칭(정책상 미추출) | True |
| url | https://www.example.com/path?query=value | https://www.example.com/path?query=value | https://www.example.com/path?query=value | 정규화 성공 | True |
| url | https://www.example.com. | https://www.example.com | https://www.example.com | 정규화 성공 | True |
| url | http://localhost:8080 | None | None | 정규화 거부(무효 값) | True |
| phone | 02-1234-5678 | 02-1234-5678 | 02-1234-5678 | 정규화 성공 | True |
| phone | 0212345678 | 02-1234-5678 | 02-1234-5678 | 정규화 성공 | True |
| phone | 010 - 1234 - 5678 | 010-1234-5678 | 010-1234-5678 | 정규화 성공 | True |
| date | 2024-02-29 | 2024-02-29 | 2024-02-29 | 정규화 성공 | True |
| date | 2023-02-29 | None | None | 정규화 거부(무효 값) | True |
| date | 2024-02-31 | None | None | 정규화 거부(무효 값) | True |
| date | 2024년 4월 31일 | None | None | 정규화 거부(무효 값) | True |
| money | 0원 | 0 | 0 | 정규화 성공 | True |
| money | 1.5만원 | 15000 | 15000 | 정규화 성공 | True |
| money | -100원 | -100 | -100 | 정규화 성공 | True |
| money | 1,00원 | None | None | 패턴 미매칭(정책상 미추출) | True |
| url | HTTPS://www.example.com/path?q=1 | https://www.example.com/path?q=1 | https://www.example.com/path?q=1 | 정규화 성공 | True |
| url | https://example.com:8443/path?q=1 | https://example.com:8443/path?q=1 | https://example.com:8443/path?q=1 | 정규화 성공 | True |

None은 미매칭과 유효성 거부로 나누어 기록한다. 원권은 금액에서 제외하는 이 레포의 **문맥 정책**이지 화폐가 아니라는 주장이 아니다.
