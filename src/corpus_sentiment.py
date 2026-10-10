"""감성 평가용 레이블 코퍼스 (직접 작성 · 120건 = 이진 108 + 중립 12).

왜 직접 작성했나(학습기록 docs/03 결정 7)
- 원문은 NSMC를 추천한다. 초기 기록은 다운로드 제약을 적었지만 이번 검증은 다운로드를 시도하지 않았다.
- 붙인 레이블은 **작성자 1인 판정**이다. 은행·의료 같은 전문 도메인이 아니라
  '고객 문의/리뷰' 수준의 문장이라 1인 판정의 재현성은 검증되지 않았고,
  **교차 주석자 간 일치도(Cohen's κ)는 측정하지 않았다** — 갭 표에 그대로 적는다.

구성(괄호는 건수)
- plain(56): 사전에 있는 극성어가 그대로 드러나는 문장
- neg(17): 부정어 처리가 있어야 맞는 문장
- emph(16): 강조어가 극성 크기를 키우는 문장
- dblneg(11, 중립 gold 2건 포함): 부정 극성어 + 부정 = 약한 긍정/중립
- mixed(10): 절마다 극성이 갈리는 문장(규칙의 합산이 무너지는 지점 — 라벨은 '지배적 극성')
- neutral(10): 극성이 없거나 상쇄되는 문장(3-class 평가에만 포함)

⚠️ 'mixed' 10건과 'neutral' 10건은 **의도적으로 규칙이 약한 지점**을 겨냥했다.
이 코퍼스의 정확도는 '쉬운 문장에서의 성능'이 아니라 '이 규칙이 어디서 깨지는지'를 재는 자다.
"""

# tag: plain | neg | emph | dblneg | mixed | neutral
CASES = [
    dict(id="S001", tag="emph", label=1, text="배송이 정말 빨라서 만족합니다"),
    dict(id="S002", tag="plain", label=1, text="포장이 깔끔하고 제품이 튼튼해요"),
    dict(id="S003", tag="plain", label=1, text="가격이 저렴하고 품질이 좋아요"),
    dict(id="S004", tag="plain", label=1, text="상담원이 친절하고 설명이 정확했어요"),
    dict(id="S005", tag="plain", label=1, text="사용법이 간편해서 편리합니다"),
    dict(id="S006", tag="plain", label=1, text="색상이 예쁘고 마감이 우수해요"),
    dict(id="S007", tag="plain", label=1, text="음식이 신선하고 맛있어요"),
    dict(id="S008", tag="neg", label=1, text="앱이 안정적이고 오류가 없어요"),
    dict(id="S009", tag="plain", label=1, text="매장 직원이 친절하고 응대가 빨랐어요"),
    dict(id="S010", tag="plain", label=1, text="가성비가 최고입니다"),
    dict(id="S011", tag="plain", label=1, text="환불 처리가 신속했어요"),
    dict(id="S012", tag="plain", label=1, text="제품이 견고하고 믿음직스러워요"),
    dict(id="S013", tag="plain", label=1, text="재질이 부드럽고 착용감이 편해요"),
    dict(id="S014", tag="plain", label=1, text="기사님이 세심하게 설치해 주셨어요"),
    dict(id="S015", tag="plain", label=1, text="품질이 기대보다 훌륭합니다"),
    dict(id="S016", tag="plain", label=1, text="향이 좋고 지속력도 뛰어나요"),
    dict(id="S017", tag="plain", label=1, text="설명서가 자세해서 도움이 됐어요"),
    dict(id="S018", tag="plain", label=1, text="다시 주문하고 싶을 만큼 만족스러웠어요"),
    dict(id="S019", tag="plain", label=1, text="화면이 선명하고 소리도 좋아요"),
    dict(id="S020", tag="plain", label=1, text="수리 후 상태가 완벽해요"),
    dict(id="S021", tag="plain", label=1, text="배송 조회 정보가 정확했어요"),
    dict(id="S022", tag="plain", label=1, text="신선도가 좋고 양도 푸짐해요"),
    dict(id="S023", tag="plain", label=1, text="업데이트 후 속도가 개선됐어요"),
    dict(id="S024", tag="plain", label=1, text="강력 추천합니다 성능이 훌륭해요"),
    dict(id="S025", tag="plain", label=1, text="상담원이 끝까지 친절하게 안내해 줬어요"),
    dict(id="S026", tag="plain", label=1, text="마감이 고급스럽고 만족도가 높아요"),
    dict(id="S027", tag="plain", label=1, text="쓸수록 편하고 유용해요"),
    dict(id="S028", tag="plain", label=1, text="문제가 바로 해결돼서 감사합니다"),

    dict(id="S029", tag="emph", label=-1, text="배송이 너무 느려서 실망했어요"),
    dict(id="S030", tag="plain", label=-1, text="포장이 엉성하고 제품이 파손됐어요"),
    dict(id="S031", tag="plain", label=-1, text="가격이 비싸고 품질이 별로예요"),
    dict(id="S032", tag="plain", label=-1, text="상담 연결이 어렵고 답답했어요"),
    dict(id="S033", tag="plain", label=-1, text="사용법이 복잡해서 불편합니다"),
    dict(id="S034", tag="plain", label=-1, text="마감이 조잡하고 색상이 달라요"),
    dict(id="S035", tag="plain", label=-1, text="음식이 식어서 맛없었어요"),
    dict(id="S036", tag="plain", label=-1, text="앱이 자주 멈추고 오류가 많아요"),
    dict(id="S037", tag="plain", label=-1, text="대기 시간이 길고 답변이 늦었어요"),
    dict(id="S038", tag="plain", label=-1, text="가성비가 최악입니다"),
    dict(id="S039", tag="plain", label=-1, text="환불이 지연되고 안내가 없어요"),
    dict(id="S040", tag="plain", label=-1, text="제품이 약하고 고장이 잦아요"),
    dict(id="S041", tag="plain", label=-1, text="재질이 거칠고 착용감이 불편해요"),
    dict(id="S042", tag="plain", label=-1, text="설치가 미뤄지고 연락이 없었어요"),
    dict(id="S043", tag="plain", label=-1, text="품질이 기대에 못 미쳐요"),
    dict(id="S044", tag="plain", label=-1, text="냄새가 심하고 상태가 불량해요"),
    dict(id="S045", tag="neg", label=-1, text="설명서가 부실해서 도움이 안 됐어요"),
    dict(id="S046", tag="plain", label=-1, text="다시는 주문하지 않을 것 같아요"),
    dict(id="S047", tag="plain", label=-1, text="화면에 불량 화소가 있고 소리가 작아요"),
    dict(id="S048", tag="plain", label=-1, text="두 번이나 수리를 받았어요"),
    dict(id="S049", tag="plain", label=-1, text="조회 정보가 틀렸어요"),
    dict(id="S050", tag="plain", label=-1, text="신선도가 떨어지고 양이 적어요"),
    dict(id="S051", tag="plain", label=-1, text="업데이트 후 속도가 느려졌어요"),
    dict(id="S052", tag="neg", label=-1, text="추천하지 않습니다 성능이 나빠요"),
    dict(id="S053", tag="plain", label=-1, text="상담원이 대충 안내하고 끊었어요"),
    dict(id="S054", tag="plain", label=-1, text="제품 상태가 엉망이고 만족도가 낮아요"),
    dict(id="S055", tag="plain", label=-1, text="쓸모가 없고 후회돼요"),
    dict(id="S056", tag="neg", label=-1, text="문의가 며칠째 해결되지 않았어요"),

    dict(id="S057", tag="neg", label=-1, text="좋지 않아요"),
    dict(id="S058", tag="neg", label=-1, text="기대만큼 좋지는 않았어요"),
    dict(id="S059", tag="neg", label=-1, text="만족하지 못했어요"),
    dict(id="S060", tag="neg", label=-1, text="안 좋아요"),
    dict(id="S061", tag="neg", label=-1, text="추천하지 않아요"),
    dict(id="S062", tag="neg", label=-1, text="품질이 좋다고 할 수 없어요"),
    dict(id="S063", tag="neg", label=-1, text="배송이 빠르지 않았어요"),
    dict(id="S064", tag="neg", label=-1, text="설명이 정확하지 않네요"),
    dict(id="S065", tag="neg", label=-1, text="편하지 않아요"),
    dict(id="S066", tag="neg", label=-1, text="맛있지 않았어요"),
    dict(id="S067", tag="neg", label=-1, text="친절하지 않았어요"),
    dict(id="S068", tag="neg", label=-1, text="문제가 해결되지 않았어요"),
    dict(id="S069", tag="neg", label=-1, text="재구매 의사가 없어요"),
    dict(id="S070", tag="dblneg", label=1, text="불만은 없어요"),
    dict(id="S071", tag="dblneg", label=1, text="오류가 없어요"),
    dict(id="S072", tag="dblneg", label=1, text="불편한 점이 없었어요"),

    dict(id="S073", tag="emph", label=1, text="정말 좋아요"),
    dict(id="S074", tag="emph", label=-1, text="너무 비싸요"),
    dict(id="S075", tag="emph", label=-1, text="엄청 느려요"),
    dict(id="S076", tag="emph", label=1, text="진짜 최고예요"),
    dict(id="S077", tag="emph", label=1, text="아주 만족스러워요"),
    dict(id="S078", tag="emph", label=-1, text="굉장히 불편해요"),
    dict(id="S079", tag="emph", label=1, text="무척 친절했어요"),
    dict(id="S080", tag="emph", label=-1, text="완전 별로예요"),
    dict(id="S081", tag="emph", label=1, text="되게 맛있어요"),
    dict(id="S082", tag="emph", label=-1, text="가장 실망스러웠어요"),
    dict(id="S083", tag="emph", label=1, text="훨씬 좋아졌어요"),
    dict(id="S084", tag="emph", label=1, text="꽤 괜찮아요"),

    dict(id="S085", tag="dblneg", label=1, text="나쁘지 않아요"),
    dict(id="S086", tag="dblneg", label=1, text="최악은 아니에요"),
    dict(id="S087", tag="dblneg", label=1, text="별로는 아니에요"),
    dict(id="S088", tag="dblneg", label=1, text="싫지 않은데요"),
    dict(id="S089", tag="dblneg", label=1, text="나쁘진 않아요"),
    dict(id="S090", tag="dblneg", label=1, text="맛없지는 않아요"),
    dict(id="S091", tag="dblneg", label=0, text="나쁘지도 않고 좋지도 않아요"),
    dict(id="S092", tag="dblneg", label=0, text="나쁘지는 않지만 좋지도 않아요"),

    dict(id="S093", tag="mixed", label=-1, text="음식은 맛있는데 가격이 비싸요"),
    dict(id="S094", tag="mixed", label=-1, text="배송은 빨랐는데 포장이 엉망이에요"),
    dict(id="S095", tag="mixed", label=-1, text="품질은 좋은데 서비스가 별로예요"),
    dict(id="S096", tag="mixed", label=-1, text="디자인은 예쁜데 내구성이 약해요"),
    dict(id="S097", tag="mixed", label=-1, text="가격은 저렴한데 품질이 나빠요"),
    dict(id="S098", tag="mixed", label=-1, text="앱은 편한데 오류가 잦아요"),
    dict(id="S099", tag="mixed", label=-1, text="소리는 좋은데 배터리가 빨리 닳아요"),
    dict(id="S100", tag="mixed", label=-1, text="위치는 좋은데 주차가 불편해요"),
    dict(id="S101", tag="mixed", label=-1, text="직원은 친절한데 대기 시간이 길어요"),
    dict(id="S102", tag="mixed", label=-1, text="맛은 괜찮은데 양이 너무 적어요"),

    dict(id="S113", tag="plain", label=1, text="문의에 대한 답변이 빠르고 정확했어요"),
    dict(id="S114", tag="plain", label=1, text="교환 절차가 간편하고 처리도 신속했어요"),
    dict(id="S115", tag="plain", label=1, text="무료배송이라 좋고 포장도 꼼꼼했어요"),
    dict(id="S116", tag="emph", label=1, text="정말 만족스러운 구매였어요"),
    dict(id="S117", tag="plain", label=-1, text="결제 오류가 나고 취소도 안 됐어요"),
    dict(id="S118", tag="plain", label=-1, text="제품이 불량이고 교환도 거부당했어요"),
    dict(id="S119", tag="plain", label=-1, text="약속 시간에 오지 않고 연락도 없었어요"),
    dict(id="S120", tag="emph", label=-1, text="너무 실망스럽고 다시는 안 살래요"),
    dict(id="S103", tag="neutral", label=0, text="그냥 그랬어요"),
    dict(id="S104", tag="neutral", label=0, text="보통이에요"),
    dict(id="S105", tag="neutral", label=0, text="그럭저럭 쓸 만해요"),
    dict(id="S106", tag="neutral", label=0, text="장단점이 있어요"),
    dict(id="S107", tag="neutral", label=0, text="처음 써 봐서 잘 모르겠어요"),
    dict(id="S108", tag="neutral", label=0, text="기대 없이 주문했어요"),
    dict(id="S109", tag="neutral", label=0, text="무난하게 사용 중이에요"),
    dict(id="S110", tag="neutral", label=0, text="나쁘지도 좋지도 않아요"),
    dict(id="S111", tag="neutral", label=0, text="가격은 그냥 그래요"),
    dict(id="S112", tag="neutral", label=0, text="배송은 왔는데 아직 안 써봤어요"),
]


def binary_cases():
    """이진 분류 평가 대상(중립 제외, 108건)."""
    return [c for c in CASES if c["label"] != 0]


def tag_counts():
    out = {}
    for c in CASES:
        out[c["tag"]] = out.get(c["tag"], 0) + 1
    return out
