"""korean_qa 1단계 키워드 채점 — 조사·어미·띄어쓰기가 달라도 키워드를 찾는지 (GPU 불필요)"""
import sys
from unittest.mock import MagicMock

import pytest

sys.modules.setdefault("app.core.model", MagicMock())  # LLM 로드 차단

pytest.importorskip("kiwipiepy")

from app.korean_qa.services.grading_service import GradingService  # noqa: E402
from app.korean_qa.services.keyword_match import keyword_in_answer  # noqa: E402


@pytest.mark.parametrize("keyword, answer", [
    ("인과 관계", "두 사건의 인과관계를 파악했다"),   # 띄어쓰기 + 조사
    ("분석하다", "글쓴이는 원인을 분석했다"),          # 어미 활용
    ("비판적 사고", "비판적인 사고가 필요하다"),
])
def test_matches_inflected_keyword(keyword, answer):
    assert keyword_in_answer(keyword, answer)


@pytest.mark.parametrize("keyword, answer", [
    ("인과 관계", "두 사람은 관계가 없다"),            # 일부만 겹침
    ("분석하다", "원인을 찾았다"),
])
def test_rejects_partial_overlap(keyword, answer):
    assert not keyword_in_answer(keyword, answer)


def test_keyword_score_counts_inflected_forms():
    score, missing, found = GradingService()._keyword_grade(
        "두 사건의 인과관계를 분석했다",
        [{"keyword": "인과 관계", "weight": 50}, {"keyword": "분석하다", "weight": 30},
         {"keyword": "반론", "weight": 20}],
    )
    assert score == 80
    assert found == ["인과 관계", "분석하다"]
    assert [k["keyword"] for k in missing] == ["반론"]
