"""改签分配算法的单元测试（纯函数，不碰数据库）。"""

import pytest

from app.rebook import (
    ConnectionFacts,
    GroupSpec,
    RescueSpec,
    STATUS_PLACED,
    STATUS_REVIEW,
    STATUS_UNPLACED,
    allocate,
    group_fingerprint,
)


def facts(from_actual, to_actual, transfer):
    return ConnectionFacts(
        from_actual=from_actual,
        to_actual=to_actual,
        min_transfer_minutes=transfer,
    )


def group(gid, cid, people, rescues):
    return GroupSpec(
        group_id=gid,
        connection_id=cid,
        headcount=people,
        eligible_rescue_ids=tuple(rescues),
    )


def rescue(rid, departure, seats):
    return RescueSpec(rescue_id=rid, departure_minute=departure, seats=seats)


def test_board_minute_and_missed_detection():
    f = facts(from_actual=60, to_actual=65, transfer=10)
    assert f.board_minute == 70
    assert f.is_missed is True  # 后车 65 < 可登车 70

    kept = facts(from_actual=60, to_actual=70, transfer=10)
    assert kept.is_missed is False  # 恰好等于，不算失接

    review = facts(from_actual=None, to_actual=70, transfer=10)
    assert review.needs_review is True
    assert review.board_minute is None
    assert review.is_missed is False


def test_review_and_not_missed_groups_are_not_allocated():
    rescues = [rescue("R1", 90, 100)]
    groups = [
        group("G1", "C1", 5, ["R1"]),  # 待核
        group("G2", "C2", 7, ["R1"]),  # 未失接
        group("G3", "C3", 3, ["R1"]),  # 失接
    ]
    fmap = {
        "C1": facts(None, 80, 10),
        "C2": facts(50, 90, 10),
        "C3": facts(60, 65, 10),
    }
    result = allocate(groups, rescues, fmap, current_minute=0, existing_occupancy={})

    assert result.outcomes["G1"].status == STATUS_REVIEW
    assert result.outcomes["G2"].status == STATUS_UNPLACED
    assert "未失接" in result.outcomes["G2"].reason
    assert result.outcomes["G3"].status == STATUS_PLACED
    assert result.outcomes["G3"].rescue_id == "R1"
    assert result.placed_headcount == 3
    assert result.placed_group_count == 1
    assert result.new_occupancy == {"R1": 3}
    assert result.remaining_seats == {"R1": 97}


def test_rescue_must_be_both_boardable_and_not_before_current():
    # 可登车时刻 70；当前 80。
    fmap = {"C1": facts(60, 65, 10)}
    groups = [group("G1", "C1", 2, ["R_EARLY", "R_PAST", "R_OK"])]
    rescues = [
        rescue("R_EARLY", 65, 10),  # 早于可登车 70
        rescue("R_PAST", 75, 10),   # 晚于可登车但早于当前 80
        rescue("R_OK", 85, 10),
    ]
    result = allocate(groups, rescues, fmap, current_minute=80, existing_occupancy={})
    assert result.outcomes["G1"].status == STATUS_PLACED
    assert result.outcomes["G1"].rescue_id == "R_OK"


def test_no_timely_rescue_reason():
    fmap = {"C1": facts(60, 65, 10)}
    groups = [group("G1", "C1", 2, ["R1"])]
    rescues = [rescue("R1", 65, 10)]  # 65 < 可登车 70
    result = allocate(groups, rescues, fmap, current_minute=0, existing_occupancy={})
    assert result.outcomes["G1"].status == STATUS_UNPLACED
    assert "可登车" in result.outcomes["G1"].reason


def test_whole_group_competition_maximizes_headcount():
    # R1 只有 5 座：5 人组与 3+3 两组竞争，应选 5 人组（安置人数最多）。
    fmap = {
        "C1": facts(60, 65, 10),
        "C2": facts(60, 65, 10),
        "C3": facts(60, 65, 10),
    }
    groups = [
        group("BIG", "C1", 5, ["R1"]),
        group("S1", "C2", 3, ["R1"]),
        group("S2", "C3", 3, ["R1"]),
    ]
    rescues = [rescue("R1", 90, 5)]
    result = allocate(groups, rescues, fmap, current_minute=0, existing_occupancy={})

    assert result.outcomes["BIG"].status == STATUS_PLACED
    assert result.outcomes["BIG"].rescue_id == "R1"
    assert result.outcomes["S1"].status == STATUS_UNPLACED
    assert result.outcomes["S2"].status == STATUS_UNPLACED
    assert "余座不足" in result.outcomes["S1"].reason
    assert result.placed_headcount == 5
    assert result.remaining_seats == {"R1": 0}


def test_whole_group_cannot_split_across_rescues():
    # 8 人组不能拆成 5+3；任何单趟都装不下 -> 不安置。
    fmap = {"C1": facts(60, 65, 10)}
    groups = [group("G1", "C1", 8, ["R1", "R2"])]
    rescues = [rescue("R1", 90, 5), rescue("R2", 95, 3)]
    result = allocate(groups, rescues, fmap, current_minute=0, existing_occupancy={})
    assert result.outcomes["G1"].status == STATUS_UNPLACED
    assert result.new_occupancy == {}
    assert result.remaining_seats == {"R1": 5, "R2": 3}


def test_shared_rescue_packs_groups_and_uses_second_rescue():
    # R1 可装两组共 8 人；第三组 5 人转 R2。
    fmap = {cid: facts(60, 65, 10) for cid in ("C1", "C2", "C3")}
    groups = [
        group("G1", "C1", 4, ["R1", "R2"]),
        group("G2", "C2", 4, ["R1", "R2"]),
        group("G3", "C3", 5, ["R1", "R2"]),
    ]
    rescues = [rescue("R1", 90, 8), rescue("R2", 95, 10)]
    result = allocate(groups, rescues, fmap, current_minute=0, existing_occupancy={})

    assert result.placed_headcount == 13
    assert result.placed_group_count == 3
    by = {g.group_id: result.outcomes[g.group_id].rescue_id for g in groups}
    assert result.remaining_seats["R1"] == 0
    assert result.remaining_seats["R2"] == 5
    # R1 上恰有两组（8 人），R2 上一组（5 人）
    r1_groups = [gid for gid, rid in by.items() if rid == "R1"]
    r2_groups = [gid for gid, rid in by.items() if rid == "R2"]
    assert sorted(r1_groups) == ["G1", "G2"]
    assert r2_groups == ["G3"]


def test_existing_occupancy_is_respected():
    fmap = {"C1": facts(60, 65, 10)}
    groups = [group("G1", "C1", 6, ["R1"])]
    rescues = [rescue("R1", 90, 10)]
    result = allocate(
        groups, rescues, fmap, current_minute=0, existing_occupancy={"R1": 5}
    )
    assert result.outcomes["G1"].status == STATUS_UNPLACED  # 仅剩 5 座
    assert result.remaining_seats == {"R1": 5}

    result2 = allocate(
        groups, rescues, fmap, current_minute=0, existing_occupancy={"R1": 4}
    )
    assert result2.outcomes["G1"].status == STATUS_PLACED
    assert result2.remaining_seats == {"R1": 0}


def test_headcount_primary_then_group_count_then_determinism():
    # 一个 6 人组 与 两个 3 人组竞争同一辆 6 座车：
    # 任一方安置人数都是 6，人数打平时组数多者（两个 3 人组）优先。
    fmap = {cid: facts(60, 65, 10) for cid in ("C1", "C2", "C3")}
    groups = [
        group("BIG", "C1", 6, ["R1"]),
        group("S1", "C2", 3, ["R1"]),
        group("S2", "C3", 3, ["R1"]),
    ]
    rescues = [rescue("R1", 90, 6)]
    result = allocate(groups, rescues, fmap, current_minute=0, existing_occupancy={})
    assert result.placed_headcount == 6
    assert result.placed_group_count == 2
    assert result.outcomes["BIG"].status == STATUS_UNPLACED
    assert result.outcomes["S1"].status == STATUS_PLACED
    assert result.outcomes["S2"].status == STATUS_PLACED

    # 人数优先于组数：5 座车下 5 人组胜过两个 3 人组（后者只能上 3 人）。
    groups_b = [
        group("BIG", "C1", 5, ["R1"]),
        group("S1", "C2", 3, ["R1"]),
        group("S2", "C3", 3, ["R1"]),
    ]
    rescues_b = [rescue("R1", 90, 5)]
    result_b = allocate(
        groups_b, rescues_b, fmap, current_minute=0, existing_occupancy={}
    )
    assert result_b.placed_headcount == 5
    assert result_b.outcomes["BIG"].status == STATUS_PLACED
    assert result_b.outcomes["S1"].status == STATUS_UNPLACED

    # 完全平局时结果稳定：重复调用、同输入同输出。
    fmap2 = {cid: facts(60, 65, 10) for cid in ("C1", "C2")}
    groups2 = [
        group("G1", "C1", 3, ["R1", "R2"]),
        group("G2", "C2", 3, ["R1", "R2"]),
    ]
    rescues2 = [rescue("R1", 90, 3), rescue("R2", 95, 3)]
    r_a = allocate(groups2, rescues2, fmap2, 0, {})
    r_b = allocate(groups2, rescues2, fmap2, 0, {})
    assign_a = {gid: o.rescue_id for gid, o in r_a.outcomes.items()}
    assign_b = {gid: o.rescue_id for gid, o in r_b.outcomes.items()}
    assert assign_a == assign_b
    assert assign_a == {"G1": "R1", "G2": "R2"}


def test_eight_groups_three_rescues_enumeration_feasible():
    # 规模上限冒烟：8 组 x 3 车，全部可安置。
    fmap = {f"C{i}": facts(60, 65, 10) for i in range(8)}
    groups = [
        group(f"G{i}", f"C{i}", 2, ["R1", "R2", "R3"]) for i in range(8)
    ]
    rescues = [
        rescue("R1", 90, 6),
        rescue("R2", 95, 6),
        rescue("R3", 100, 6),
    ]
    result = allocate(groups, rescues, fmap, current_minute=0, existing_occupancy={})
    assert result.placed_headcount == 16
    assert result.placed_group_count == 8
    assert sum(result.new_occupancy.values()) == 16
    for rid, left in result.remaining_seats.items():
        assert left >= 0


def test_fingerprint_changes_when_any_field_changes():
    base = group_fingerprint("C1", 5, ["R1", "R2"])
    assert base == group_fingerprint("C1", 5, ["R2", "R1"])  # 顺序无关
    assert base != group_fingerprint("C2", 5, ["R1", "R2"])
    assert base != group_fingerprint("C1", 6, ["R1", "R2"])
    assert base != group_fingerprint("C1", 5, ["R1"])


@pytest.mark.parametrize("current_minute", [0, 70, 85])
def test_departure_equal_to_board_or_current_is_allowed(current_minute):
    # 边界：发车 == 可登车时刻、发车 == 当前分钟都合规（>=）。
    fmap = {"C1": facts(60, 65, 10)}  # board = 70
    groups = [group("G1", "C1", 1, ["R1"])]
    rescues = [rescue("R1", max(70, current_minute), 5)]
    result = allocate(
        groups, rescues, fmap, current_minute=current_minute, existing_occupancy={}
    )
    assert result.outcomes["G1"].status == STATUS_PLACED
