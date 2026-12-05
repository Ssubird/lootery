"""Portfolio selection contracts and overlap-gated implementation.

组合内两注票共享的号码越多，它们越容易一起中/一起不中，"至少中一注"的概率越低。
iid 下 P(至少中一注) 在互不共号(``DISJOINT``)时取到上界，实测见
``reports/experiments/ticket_geometry_20260820/findings.md``。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from co_data_mingpan.evaluation.expanded_ticket_pool import CandidateTicket


#: 两注票允许共享的号码数上限。0 = 互不共号，iid 下 P(至少中一注) 的理论上界。
DISJOINT = 0
#: 生产 5 主 + 2 探索 = 7 注的实测最优。候选池凑不出 7 注互不共号（最多 6 注），
#: 放宽到共享 1 个号即可凑满 7 注，iid P(至少中一注) 6.55% → 8.53%（同样 14 元）。
PRODUCTION_MAX_SHARED_NUMBERS = 1
#: 旧 ``jaccard <= 0.6`` 门控在 5 号票上的等价值，仅供锚点实验保持产物可比。
LEGACY_JACCARD_EQUIVALENT = 3


@dataclass(frozen=True)
class RankedCandidate:
    ticket: tuple[int, ...]
    score: float
    source_layer: str


@dataclass(frozen=True)
class SelectedTicket:
    ticket: tuple[int, ...]
    verifier_score: float
    source_layer: str
    rationale: str


@dataclass(frozen=True)
class PortfolioSelectionRequest:
    ranked_candidates: tuple[RankedCandidate, ...]
    max_main: int
    max_exploration: int
    max_shared_numbers: int


@dataclass(frozen=True)
class PortfolioSelectionResult:
    main: tuple[SelectedTicket, ...]
    exploration: tuple[SelectedTicket, ...]
    abstain: bool
    abstain_reason: str | None


@dataclass(frozen=True)
class ScoredPortfolioRequest:
    scores: dict[tuple[int, ...], float]
    candidates: tuple[CandidateTicket, ...]
    topk_size: int
    max_main: int
    max_exploration: int
    max_shared_numbers: int


class PortfolioSelector(Protocol):
    def select(self, request: PortfolioSelectionRequest) -> PortfolioSelectionResult: ...


class DiversityPortfolioSelector:
    MAIN_RATIONALE = "live GBM forecast + overlap gate"
    EXPLORATION_RATIONALE = "live GBM exploration diversity"
    SCORE_RATIO = 0.3

    def select(self, request: PortfolioSelectionRequest) -> PortfolioSelectionResult:
        if not request.ranked_candidates:
            return PortfolioSelectionResult((), (), True, "no_candidates")
        main = self._select_main(request)
        exploration = self._select_exploration(request, main)
        return PortfolioSelectionResult(tuple(main), tuple(exploration), False, None)

    def _select_main(self, request: PortfolioSelectionRequest) -> list[SelectedTicket]:
        selected: list[SelectedTicket] = []
        threshold = request.ranked_candidates[0].score * self.SCORE_RATIO
        for candidate in request.ranked_candidates:
            if candidate.score < threshold:
                break
            if self._too_similar(candidate, selected, request.max_shared_numbers):
                continue
            selected.append(self._selected(candidate, self.MAIN_RATIONALE))
            if len(selected) >= request.max_main:
                break
        return selected

    def _select_exploration(
        self,
        request: PortfolioSelectionRequest,
        main: list[SelectedTicket],
    ) -> list[SelectedTicket]:
        selected: list[SelectedTicket] = []
        for candidate in request.ranked_candidates:
            if any(candidate.ticket == item.ticket for item in main):
                continue
            if self._too_similar(candidate, main + selected, request.max_shared_numbers):
                continue
            selected.append(self._selected(candidate, self.EXPLORATION_RATIONALE))
            if len(selected) >= request.max_exploration:
                break
        return selected

    @staticmethod
    def _selected(candidate: RankedCandidate, rationale: str) -> SelectedTicket:
        return SelectedTicket(
            candidate.ticket,
            candidate.score,
            candidate.source_layer,
            rationale,
        )

    @staticmethod
    def _too_similar(
        candidate: RankedCandidate,
        selected: list[SelectedTicket],
        maximum: int,
    ) -> bool:
        return any(len(set(candidate.ticket) & set(item.ticket)) > maximum for item in selected)


def build_portfolio(
    request: ScoredPortfolioRequest,
    selector: PortfolioSelector,
) -> dict[str, object]:
    """选票走完整候选池：``topk_size`` 只是展示用的截断，不该限制去重号门控的搜索范围。

    前 30 名的票只覆盖约 14 个号码，在里面永远凑不出互不共号的组合。
    """
    result = selector.select(PortfolioSelectionRequest(
        ranked_candidates=_ranked(request),
        max_main=request.max_main,
        max_exploration=request.max_exploration,
        max_shared_numbers=request.max_shared_numbers,
    ))
    return {
        "main": [_selected_payload(item) for item in result.main],
        "exploration": [_selected_payload(item) for item in result.exploration],
        "abstain": result.abstain,
        "abstain_reason": result.abstain_reason,
        "max_shared_numbers": request.max_shared_numbers,
        "distinct_numbers": len({number for item in result.main for number in item.ticket}),
        "main_shortfall": request.max_main - len(result.main),
        "exploration_shortfall": request.max_exploration - len(result.exploration),
    }


def topk_payload(request: ScoredPortfolioRequest) -> list[dict[str, object]]:
    return [
        {
            "ticket": list(candidate.ticket),
            "score": candidate.score,
            "source_layer": candidate.source_layer,
        }
        for candidate in _ranked(request)[: request.topk_size]
    ]


def _ranked(request: ScoredPortfolioRequest) -> tuple[RankedCandidate, ...]:
    by_ticket = {item.ticket: item for item in request.candidates}
    return tuple(
        RankedCandidate(
            ticket=ticket,
            score=float(score),
            source_layer=by_ticket[ticket].source_layer if ticket in by_ticket else "unknown",
        )
        for ticket, score in sorted(request.scores.items(), key=lambda item: item[1], reverse=True)
    )


def _selected_payload(item: SelectedTicket) -> dict[str, object]:
    return {
        "ticket": list(item.ticket),
        "verifier_score": item.verifier_score,
        "source_layer": item.source_layer,
        "rationale": item.rationale,
    }


def jaccard(first: Sequence[int], second: Sequence[int]) -> float:
    first_set, second_set = set(first), set(second)
    union = first_set | second_set
    return len(first_set & second_set) / len(union) if union else 0.0
