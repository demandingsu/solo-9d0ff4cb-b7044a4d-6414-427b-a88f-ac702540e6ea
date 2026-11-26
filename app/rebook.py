"""改签救援车的核心算法（纯函数，不访问数据库）。

业务规则
--------
- 一组候车乘客对应一条原接驳（前车 -> 后车，最少换乘 w）。
  前车实发 + w 是该组的**可登车时刻**；后车实发早于它才算失接；
  前车或后车缺实发时该组**待核**，不参与分配。
- 一趟救援车可以被多组共享，但每组只能整组搭同一趟车（不拆组）。
- 救援车发车时乘客须已可登车（发车 >= 可登车时刻），且发车不得早于
  当前分钟。
- 目标：让本批**新安置**的人数最多（已改签组原样重放，不参与再分配）。

求解
----
一批最多 8 组、每晚最多 3 趟救援车，每组的选择至多是
{不安置, 救援车 1, 救援车 2, 救援车 3} 共 4 种，整体解空间至多
4^8 = 65536，直接 DFS 枚举所有可行整组分配，按
``(新安置人数降序, 新安置组数降序, 确定性平局键)`` 取最优。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Mapping, Sequence

MAX_RESCUES_PER_NIGHT = 3
MAX_GROUPS_PER_BATCH = 8

# 各组去向状态
STATUS_REPLAYED = "replayed"
STATUS_PLACED = "placed"
STATUS_UNPLACED = "unplaced"
STATUS_REVIEW = "review"

REASON_REPLAYED = "该组已改签，原样返回原去向"
REASON_PLACED = "已整组安置到救援车 {rescue_id}"
REASON_NOT_MISSED = "后车实发不早于可登车时刻，未失接，无需改签"
REASON_REVIEW = "原接驳涉及的车次缺实发，待人工核实"
REASON_NO_TIMELY_RESCUE = (
    "可乘救援车都无法同时满足：发车不早于可登车时刻、且不早于当前分钟"
)
REASON_INSUFFICIENT_SEATS = "可乘救援车余座不足以整组容纳"


@dataclass(frozen=True)
class RescueSpec:
    rescue_id: str
    departure_minute: int
    seats: int


@dataclass(frozen=True)
class GroupSpec:
    group_id: str
    connection_id: str
    headcount: int
    # 已去重排序的可乘救援车编号；非空由 schema 校验保证
    eligible_rescue_ids: tuple[str, ...]


@dataclass(frozen=True)
class ConnectionFacts:
    """一条原接驳在当前实发快照下的事实。"""

    from_actual: int | None
    to_actual: int | None
    min_transfer_minutes: int

    @property
    def board_minute(self) -> int | None:
        """可登车时刻 = 前车实发 + 换乘分钟；缺前车实发时为 None。"""
        if self.from_actual is None:
            return None
        return self.from_actual + self.min_transfer_minutes

    @property
    def needs_review(self) -> bool:
        return self.from_actual is None or self.to_actual is None

    @property
    def is_missed(self) -> bool:
        """失接：后车实发早于可登车时刻（两端实发齐全时才有结论）。"""
        if self.needs_review:
            return False
        return self.to_actual < self.board_minute  # type: ignore[operator]


@dataclass(frozen=True)
class GroupOutcome:
    group_id: str
    status: str  # placed | unplaced | review
    rescue_id: str | None
    reason: str


@dataclass
class AllocationResult:
    outcomes: dict[str, GroupOutcome]
    placed_headcount: int
    placed_group_count: int
    # 分配后每趟救援车的剩余座位（含历史占座）
    remaining_seats: dict[str, int]
    # 本批新占座：rescue_id -> 人数
    new_occupancy: dict[str, int]


def group_fingerprint(
    connection_id: str,
    headcount: int,
    eligible_rescue_ids: Sequence[str],
) -> str:
    """组录入信息的指纹；原样重交时指纹一致，任何改动都会变化。"""
    canonical = (
        f"{connection_id}|{headcount}|"
        f"{','.join(sorted(eligible_rescue_ids))}"
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _eligible_rescues(
    group: GroupSpec,
    facts: ConnectionFacts,
    rescue_by_id: Mapping[str, RescueSpec],
    current_minute: int,
) -> list[RescueSpec]:
    """该失接组在时刻规则下真正能搭的救援车（不含容量判断）。"""
    board = facts.board_minute
    assert board is not None  # 失接组两端实发必然齐全
    result: list[RescueSpec] = []
    for rescue_id in group.eligible_rescue_ids:
        rescue = rescue_by_id.get(rescue_id)
        if rescue is None:
            continue
        # 发车时乘客须已可登车，且发车不得早于当前分钟。
        if rescue.departure_minute >= board and rescue.departure_minute >= current_minute:
            result.append(rescue)
    return result


def allocate(
    groups: Sequence[GroupSpec],
    rescues: Sequence[RescueSpec],
    facts_by_connection: Mapping[str, ConnectionFacts],
    current_minute: int,
    existing_occupancy: Mapping[str, int],
) -> AllocationResult:
    """对一批（尚未改签的）组做整组分配。

    ``existing_occupancy`` 是本批之前已占的座位（历史改签 + 同批重放组），
    按救援车编号给出已占用座位数。函数不读外部状态。
    """
    rescue_by_id = {r.rescue_id: r for r in rescues}
    total_seats = {r.rescue_id: r.seats for r in rescues}
    remaining = {
        r.rescue_id: r.seats - existing_occupancy.get(r.rescue_id, 0)
        for r in rescues
    }

    outcomes: dict[str, GroupOutcome] = {}
    # 候选 = 失接且存在时刻合规救援车的组；其余组去向先固定。
    candidates: list[tuple[GroupSpec, list[RescueSpec]]] = []
    for group in groups:
        facts = facts_by_connection[group.connection_id]
        if facts.needs_review:
            outcomes[group.group_id] = GroupOutcome(
                group.group_id, STATUS_REVIEW, None, REASON_REVIEW
            )
            continue
        if not facts.is_missed:
            outcomes[group.group_id] = GroupOutcome(
                group.group_id, STATUS_UNPLACED, None, REASON_NOT_MISSED
            )
            continue
        usable = _eligible_rescues(group, facts, rescue_by_id, current_minute)
        if not usable:
            outcomes[group.group_id] = GroupOutcome(
                group.group_id, STATUS_UNPLACED, None, REASON_NO_TIMELY_RESCUE
            )
            continue
        candidates.append((group, usable))

    # DFS 枚举候选组的整组去向：不安置 或 上一趟余座足够的救援车。
    best: dict[str, str | None] | None = None
    best_key: tuple | None = None

    def choice_key(assignment: dict[str, str | None]) -> tuple:
        # 确定性平局键：按组的录入顺序，安置优先于不安置，
        # 同是安置时救援车编号字典序小者优先。
        parts: list[tuple[int, str]] = []
        for group, _ in candidates:
            rescue_id = assignment[group.group_id]
            if rescue_id is None:
                parts.append((0, ""))
            else:
                parts.append((1, rescue_id))
        return tuple(parts)  # type: ignore[return-value]

    def score(assignment: dict[str, str | None]) -> tuple:
        placed_people = sum(
            group.headcount
            for group, _ in candidates
            if assignment[group.group_id] is not None
        )
        placed_groups = sum(
            1 for group, _ in candidates if assignment[group.group_id] is not None
        )
        return (-placed_people, -placed_groups, choice_key(assignment))

    def dfs(index: int, assignment: dict[str, str | None]) -> None:
        nonlocal best, best_key
        if index == len(candidates):
            key = score(assignment)
            if best_key is None or key < best_key:
                best_key = key
                best = dict(assignment)
            return

        group, usable = candidates[index]
        # 选择 1：不安置。
        assignment[group.group_id] = None
        dfs(index + 1, assignment)
        # 选择 2：上某趟时刻合规且余座足够的救援车。
        for rescue in usable:
            if remaining[rescue.rescue_id] >= group.headcount:
                remaining[rescue.rescue_id] -= group.headcount
                assignment[group.group_id] = rescue.rescue_id
                dfs(index + 1, assignment)
                remaining[rescue.rescue_id] += group.headcount
        assignment[group.group_id] = None

    dfs(0, {})
    assert best is not None

    new_occupancy: dict[str, int] = {}
    for group, _ in candidates:
        rescue_id = best[group.group_id]
        if rescue_id is None:
            outcomes[group.group_id] = GroupOutcome(
                group.group_id,
                STATUS_UNPLACED,
                None,
                REASON_INSUFFICIENT_SEATS,
            )
        else:
            outcomes[group.group_id] = GroupOutcome(
                group.group_id,
                STATUS_PLACED,
                rescue_id,
                REASON_PLACED.format(rescue_id=rescue_id),
            )
            new_occupancy[rescue_id] = (
                new_occupancy.get(rescue_id, 0) + group.headcount
            )
            remaining[rescue_id] -= group.headcount

    placed_people = sum(
        group.headcount
        for group, _ in candidates
        if best[group.group_id] is not None
    )
    placed_groups = sum(
        1 for group, _ in candidates if best[group.group_id] is not None
    )

    # remaining 只含本晚救援车；顺带断言不会出现超卖。
    for rescue_id, seats_left in remaining.items():
        assert seats_left >= 0
        assert total_seats[rescue_id] - seats_left >= 0

    return AllocationResult(
        outcomes=outcomes,
        placed_headcount=placed_people,
        placed_group_count=placed_groups,
        remaining_seats=dict(remaining),
        new_occupancy=new_occupancy,
    )
