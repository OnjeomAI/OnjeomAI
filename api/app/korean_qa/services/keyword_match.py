"""주관식 키워드 매칭 — 조사·어미가 붙거나 띄어쓰기가 달라도 키워드를 찾는다.

예) 키워드 "인과 관계" ↔ 답변 "인과관계를 파악했다"
    키워드 "분석하다"  ↔ 답변 "원인을 분석했다"

키워드의 '내용 형태소'(명사·동사·형용사 어간 등)가 답변에 **모두** 있어야 일치로 본다.
하나만 겹쳐도 일치로 보면 "관계가 없다"가 "인과 관계"와 맞는 것으로 처리되기 때문.
kiwipiepy가 없으면 단순 문자열 포함으로만 판단한다.
"""
from __future__ import annotations

import logging

try:
    from kiwipiepy import Kiwi
    _kiwi = Kiwi()
except Exception:  # 설치 안 됨·모델 로드 실패
    _kiwi = None
    logging.warning("kiwipiepy 로드 실패 — 키워드는 단순 문자열 매칭으로 채점")

# 내용어로 보는 품사: 일반·고유명사, 동사, 형용사, 어근, 외국어, 숫자
_CONTENT_TAGS = ("NNG", "NNP", "VV", "VA", "XR", "SL", "SN")


def _norm(text: str) -> str:
    return "".join(text.split())


def content_lemmas(text: str) -> set[str]:
    if _kiwi is None:
        return set()
    try:
        return {
            (t.lemma or t.form)
            for t in _kiwi.tokenize(text)
            if t.tag.startswith(_CONTENT_TAGS)
        }
    except Exception:
        return set()


def keyword_in_answer(keyword: str, answer: str, answer_lemmas: set[str] | None = None) -> bool:
    if keyword in answer or _norm(keyword) in _norm(answer):
        return True
    kw = content_lemmas(keyword)
    if not kw:
        return False
    if answer_lemmas is None:
        answer_lemmas = content_lemmas(answer)
    if kw <= answer_lemmas:
        return True
    # "인과관계"처럼 붙여 쓴 복합명사가 한 덩어리로 분석되는 경우
    joined = "".join(sorted(kw, key=keyword.find))
    return any(joined in lem for lem in answer_lemmas)
