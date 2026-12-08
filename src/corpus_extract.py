"""정보추출 평가용 테스트 코퍼스 (직접 작성 · 78문장).

구성 원칙(학습기록 docs/04 P1)
- **정답과 함정을 같은 파일에 둔다.** 추출 재현율은 '형식 변형'에서, 정밀도는 '문맥(함정)'에서 죽는다.
  둘을 섞어야 P·R 이 동시에 의미를 갖는다.
- gold 는 **정규화된 값**으로 적는다(원문 스팬이 아니라). 추출과 정규화를 따로 평가하기 위해.
- gold 가 비어 있으면([]) '그 패턴으로는 아무것도 뽑지 말아야 한다'는 뜻이다(함정/정책).

⚠️ 한계(README 갭 표에도 적는다): gold 는 **작성자 1인**이 붙였고, 규칙을 만들면서 함께 작성했다.
그래서 이 P/R 은 '실제 고객 문의 텍스트에서의 성능'이 아니라 **'내가 정의한 형식·함정에 대한 성능'**이다.
교차 검증(2인 주석)은 하지 않았으며, 그 사실을 성능 수치 옆에 병기한다.
"""

# cat: 표준 / 변형 / 함정 / 오탈자 / 중첩
CASES = [
    # ── email ───────────────────────────────────────────────────────────
    dict(id="E01", cat="표준", text="문의사항은 user@domain.com 으로 보내주세요.", gold={"email": ["user@domain.com"]}),
    dict(id="E02", cat="표준", text="이메일은 test.user@sub.domain.co.kr 입니다.", gold={"email": ["test.user@sub.domain.co.kr"]}),
    dict(id="E03", cat="표준", text="담당자: 김철수 <kim99@naver.co.kr>", gold={"email": ["kim99@naver.co.kr"]}),
    dict(id="E04", cat="변형", text="first.last+tag@company.co.jp 로도 접수됩니다.", gold={"email": ["first.last+tag@company.co.jp"]}),
    dict(id="E05", cat="변형", text="admin@site.org", gold={"email": ["admin@site.org"]}),
    dict(id="E06", cat="변형", text="CS-TEAM@SHOP.CO.KR 로 회신 부탁드립니다.", gold={"email": ["cs-team@shop.co.kr"]}),
    dict(id="E07", cat="변형", text="a_b@daum.net.", gold={"email": ["a_b@daum.net"]}),
    dict(id="E08", cat="변형", text="hong.gildong@gmail.com, park@hanmail.net 두 주소로 보냈어요.",
         gold={"email": ["hong.gildong@gmail.com", "park@hanmail.net"]}),
    dict(id="E09", cat="표준", text="support@codyssey.ai 로 접수해 주세요.", gold={"email": ["support@codyssey.ai"]}),
    dict(id="E10", cat="표준", text="영수증은 receipt-2024@shop.co.kr 에서 확인하세요.", gold={"email": ["receipt-2024@shop.co.kr"]}),
    dict(id="E11", cat="함정", text="이메일: user @ domain .com (공백)", gold={}),
    dict(id="E12", cat="함정", text="contact user@domain (TLD 없음)", gold={}),
    dict(id="E13", cat="오탈자", text="user@@domain.com 으로 보냈는데 반송됐어요.", gold={}),
    dict(id="E14", cat="오탈자", text="hong@gmail.cm (TLD 오타)", gold={"email": ["hong@gmail.cm"]}),

    # ── phone ───────────────────────────────────────────────────────────
    dict(id="P01", cat="표준", text="연락처: 010-1234-5678", gold={"phone": ["010-1234-5678"]}),
    dict(id="P02", cat="표준", text="전화번호는 02-123-4567 입니다", gold={"phone": ["02-123-4567"]}),
    dict(id="P03", cat="변형", text="ARS 031 1234 5678 로 전화주세요", gold={"phone": ["031-1234-5678"]}),
    dict(id="P04", cat="변형", text="010.1234.5678 로 문자 주세요", gold={"phone": ["010-1234-5678"]}),
    dict(id="P05", cat="변형", text="01012345678 (붙여쓰기)", gold={"phone": ["010-1234-5678"]}),
    dict(id="P06", cat="표준", text="070-1234-5678 번으로 연락드려요", gold={"phone": ["070-1234-5678"]}),
    dict(id="P07", cat="변형", text="02 123 4567 (공백 구분)", gold={"phone": ["02-123-4567"]}),
    dict(id="P08", cat="변형", text="부산 지점 051-123-4567", gold={"phone": ["051-123-4567"]}),
    dict(id="P09", cat="중첩", text="휴대폰 010-9876-5432 또는 사무실 02-456-7890",
         gold={"phone": ["010-9876-5432", "02-456-7890"]}),
    dict(id="P10", cat="변형", text="011-123-4567 (구형 번호)", gold={"phone": ["011-123-4567"]}),
    dict(id="P11", cat="변형", text="032-1234-5678 인천 물류센터", gold={"phone": ["032-1234-5678"]}),
    dict(id="P12", cat="변형", text="고객센터 1588-1234", gold={"phone": ["1588-1234"]}),
    dict(id="P13", cat="오탈자", text="010_1234_5678 (밑줄 구분)", gold={}),

    # ── date ────────────────────────────────────────────────────────────
    dict(id="D01", cat="표준", text="일시: 2024년 3월 15일", gold={"date": ["2024-03-15"]}),
    dict(id="D02", cat="표준", text="기한: 2024/03/15 까지", gold={"date": ["2024-03-15"]}),
    dict(id="D03", cat="표준", text="작성 2024-03-15 10시", gold={"date": ["2024-03-15"]}),
    dict(id="D04", cat="변형", text="2024.01.15 까지 입금", gold={"date": ["2024-01-15"]}),
    dict(id="D05", cat="변형", text="2025년 1월 5일(일) 방문", gold={"date": ["2025-01-05"]}),
    dict(id="D06", cat="변형", text="결제일 2024. 3. 2. 로 잡혔어요", gold={"date": ["2024-03-02"]}),
    dict(id="D07", cat="표준", text="2024년 12월 31일까지 사용 가능", gold={"date": ["2024-12-31"]}),
    dict(id="D08", cat="표준", text="방문 2023/11/02 예정입니다", gold={"date": ["2023-11-02"]}),
    dict(id="D09", cat="변형", text="2024-1-5 배송 완료", gold={"date": ["2024-01-05"]}),
    dict(id="D10", cat="중첩", text="배송은 2024년 6월 10일, 설치는 2024년 6월 12일",
         gold={"date": ["2024-06-10", "2024-06-12"]}),
    dict(id="D11", cat="표준", text="주문일 2024/05/01", gold={"date": ["2024-05-01"]}),
    dict(id="D12", cat="함정", text="24-03-15 (2자리 연도)", gold={}),
    dict(id="D13", cat="함정", text="2024년 3월 (일 누락)", gold={}),
    dict(id="D14", cat="오탈자", text="2024/13/45 (무효 날짜)", gold={}),

    # ── money ───────────────────────────────────────────────────────────
    dict(id="M01", cat="표준", text="가격: 10,000원", gold={"money": [10000]}),
    dict(id="M02", cat="표준", text="총액 1억 2천만원 예정", gold={"money": [120_000_000]}),
    dict(id="M03", cat="변형", text="수수료 $100 부가세 별도", gold={"money": [130000]}),
    dict(id="M04", cat="변형", text="3만원 결제했어요", gold={"money": [30000]}),
    dict(id="M05", cat="표준", text="1,200,000원 결제 완료", gold={"money": [1200000]}),
    dict(id="M06", cat="변형", text="5천원 할인쿠폰", gold={"money": [5000]}),
    dict(id="M07", cat="변형", text="1백만원 상당", gold={"money": [1_000_000]}),
    dict(id="M08", cat="표준", text="월 9,900원 구독", gold={"money": [9900]}),
    dict(id="M09", cat="표준", text="환불액 1200원", gold={"money": [1200]}),
    dict(id="M10", cat="변형", text="견적 3억 5천만원", gold={"money": [350_000_000]}),
    dict(id="M11", cat="변형", text="$1,200 (달러 결제)", gold={"money": [1560000]}),
    dict(id="M12", cat="표준", text="배송비 3,000원 별도", gold={"money": [3000]}),
    dict(id="M13", cat="함정", text="1,000원권 지폐입니다", gold={}),
    dict(id="M14", cat="함정", text="3개월 무이자 할부", gold={}),
    dict(id="M15", cat="오탈자", text="1O,OOO원 (영문 O)", gold={}),

    # ── url ─────────────────────────────────────────────────────────────
    dict(id="U01", cat="표준", text="링크: https://www.example.com/path?query=value",
         gold={"url": ["https://www.example.com/path?query=value"]}),
    dict(id="U02", cat="표준", text="http://a-b.io/x/1 참고", gold={"url": ["http://a-b.io/x/1"]}),
    dict(id="U03", cat="변형", text="www.example.co.kr 에서 확인", gold={"url": ["www.example.co.kr"]}),
    dict(id="U04", cat="표준", text="https://shop.co.kr/goods/1234", gold={"url": ["https://shop.co.kr/goods/1234"]}),
    dict(id="U05", cat="변형", text="https://codyssey.ai/docs?lang=ko", gold={"url": ["https://codyssey.ai/docs?lang=ko"]}),
    dict(id="U06", cat="변형", text="ftp://files.server.net/pub 자료", gold={"url": ["ftp://files.server.net/pub"]}),
    dict(id="U07", cat="변형", text="안내 https://www.example.com.", gold={"url": ["https://www.example.com"]}),
    dict(id="U08", cat="중첩", text="https://a.io/x, https://b.io/y 둘 다 열려요",
         gold={"url": ["https://a.io/x", "https://b.io/y"]}),
    dict(id="U09", cat="중첩", text="https://shop.co.kr/item?price=3만원",
         gold={"url": ["https://shop.co.kr/item?price=3만원"]}),
    dict(id="U10", cat="변형", text="https://www.example.com/ko/notice?id=7&page=2",
         gold={"url": ["https://www.example.com/ko/notice?id=7&page=2"]}),
    dict(id="U11", cat="함정", text="예: www.example (TLD 없음)", gold={}),
    dict(id="U12", cat="함정", text="example.com (스킴·www 없음)", gold={}),
    dict(id="U13", cat="함정", text="http://localhost:8080 (내부망)", gold={}),
    dict(id="U14", cat="오탈자", text="htp://example.com (스킴 오타)", gold={}),

    # ── 여러 패턴이 한 문장에 (우선순위 검증) ───────────────────────────
    dict(id="X01", cat="중첩", text="김철수(kim99@naver.co.kr, 010-1234-5678) 님 2024년 3월 15일 주문 건",
         gold={"email": ["kim99@naver.co.kr"], "phone": ["010-1234-5678"], "date": ["2024-03-15"]}),
    dict(id="X02", cat="중첩", text="결제 2024/05/01, 24,900원, 영수증 https://shop.co.kr/r/1",
         gold={"date": ["2024-05-01"], "money": [24900], "url": ["https://shop.co.kr/r/1"]}),
    dict(id="X03", cat="중첩", text="문의 cs@shop.co.kr 또는 02-123-4567 (평일 2024년 7월 1일부터)",
         gold={"email": ["cs@shop.co.kr"], "phone": ["02-123-4567"], "date": ["2024-07-01"]}),
    dict(id="X04", cat="중첩", text="배송 2024/06/01 출발, 연락처 010-5555-6666",
         gold={"date": ["2024-06-01"], "phone": ["010-5555-6666"]}),

    # ── 조사 붙여쓰기·문장 쉼표 (2026-12-08 추가: 과제 원문 예시를 그대로 넣어 발견한 반례) ──
    # 기존 코퍼스는 이메일/URL 뒤를 모두 띄어 써서 '…co.kr입니다' 가 조사까지 추출되는 오류를 숨겼다.
    dict(id="X05", cat="변형", text="이메일은 test.user@sub.domain.co.kr입니다",
         gold={"email": ["test.user@sub.domain.co.kr"]}),
    dict(id="X06", cat="변형", text="견적서는 sales@shop.co.kr로 보내고 https://shop.co.kr/quote에서 확인하세요",
         gold={"email": ["sales@shop.co.kr"], "url": ["https://shop.co.kr/quote"]}),
    dict(id="X07", cat="중첩", text="총액 1억 2천만원 예정, $100, 10,000원",
         gold={"money": [120_000_000, 130000, 10000]}),
    dict(id="X08", cat="변형", text="자세한 내용은 https://www.example.com/path?q=1입니다.",
         gold={"url": ["https://www.example.com/path?q=1"]}),
]

PATTERN_NAMES = ["email", "phone", "date", "money", "url"]


def gold_of(case, name):
    return list(case["gold"].get(name, []))


def count_sentences_with_gold(name):
    """패턴별 '정답이 있는 문장' 수(명세 요구: 패턴별 10문장 이상)."""
    return sum(1 for c in CASES if gold_of(c, name))
