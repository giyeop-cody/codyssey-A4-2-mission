# 02 정규화 (전 → 후, 실패는 None)

정책 상수: `USD=1300`, `EUR=1400`, `JPY=9`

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

**None 의 두 가지 이유를 구분한다**: 패턴이 아예 안 잡은 것(정책상 미추출)과,
잡았지만 값이 무효라 정규화 단계에서 거부한 것(예: `2024/13/45`).
