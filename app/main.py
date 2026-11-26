"""FastAPI 应用：末班接驳调度与失接改签。

端点
----
- ``PUT    /api/night``             整晚录入（最多 10 趟车 / 12 条接驳 / 3 趟救援车）
- ``GET    /api/night``             查看录入、实发、救援车与改签
- ``DELETE /api/night``             清空当晚（已有实发时默认拒绝，同时清旧改签）
- ``POST   /api/trips/{id}/actual`` 报实发（只记首次）
- ``GET    /api/dispatch``          查留车指令（同一份已提交实发快照）
- ``POST   /api/rebook``            失接组改签救援车（整组分配，占座一起生效）
- ``GET    /health``                健康检查
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import RedirectResponse

from . import db
from .rebook import (
    ConnectionFacts,
    GroupSpec,
    REASON_REPLAYED,
    RescueSpec as RebookRescueSpec,
    STATUS_PLACED,
    STATUS_REPLAYED,
    allocate,
    group_fingerprint,
)
from .scheduler import ConnectionSpec, TripSpec, schedule
from .schemas import (
    ActualEntry,
    ActualIn,
    ActualReportResponse,
    ActualSnapshot,
    ConnectionInstruction,
    ConnectionView,
    DeleteNightResponse,
    DispatchResponse,
    GroupRebookResult,
    HealthResponse,
    NightIn,
    NightResponse,
    NightTripView,
    RebookIn,
    RebookResponse,
    RebookingView,
    RescueView,
    TripInstruction,
)

DEFAULT_DB_PATH = "lastbus.db"


def _db_path() -> str:
    return os.environ.get("LASTBUS_DB_PATH", DEFAULT_DB_PATH)


def _digest(actuals: dict[str, int]) -> str:
    canonical = ";".join(
        f"{trip_id}={minute}" for trip_id, minute in sorted(actuals.items())
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _outside_window(planned: int, latest: int, minute: int) -> bool:
    """实发是否落在录入的 [计划, 最晚] 之外。仅提示，不影响保留。"""
    return not (planned <= minute <= latest)


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db(_db_path())
    yield


app = FastAPI(
    title="末班接驳调度 API",
    version="1.1.0",
    lifespan=lifespan,
    description=(
        "录入一晚的班次、接驳与救援车，报实发（只记首次），查询留车指令，"
        "为失接候车组办理改签。\n\n"
        "所有时刻均为当晚起算的整数分钟。查指令时：\n"
        "- 待发车窗口下界 = max(当前时刻, 计划时刻)，上界仍为录入的最晚时刻；\n"
        "- 过了最晚时刻仍未报实发的车，以及与它相关的接驳，单列待核；\n"
        "- 其余接驳在固定实发 + 待发窗口下整体排班：先最大化保住条数，"
        "同条数时最小化待发车总晚点。\n\n"
        "改签（POST /api/rebook）：前车实发+换乘分钟为可登车时刻，后车实发"
        "早于它才算失接；缺实发的组待核。每组整组搭同一趟救援车，发车须不"
        "早于可登车时刻与当前分钟；按本批新安置人数最大化分配，改签与占座"
        "在一个事务里一起生效。一份答复只读一次已提交的实发快照。"
    ),
)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse, tags=["运维"], summary="健康检查")
def health() -> HealthResponse:
    try:
        with db.read_snapshot(_db_path()) as conn:
            conn.execute("SELECT 1 FROM trips LIMIT 1").fetchone()
    except sqlite3.Error:
        raise HTTPException(status_code=503, detail="database unavailable")
    return HealthResponse(status="ok")


@app.put(
    "/api/night",
    response_model=NightResponse,
    tags=["录入"],
    summary="整晚录入班次与接驳",
)
def put_night(
    payload: NightIn,
    force: bool = Query(False, description="已有实发时是否允许覆盖并丢弃实发"),
) -> NightResponse:
    trip_specs = [
        TripSpec(
            trip_id=trip.trip_id,
            planned_departure=trip.planned_departure,
            latest_departure=trip.latest_departure,
        )
        for trip in payload.trips
    ]
    connection_specs = [
        ConnectionSpec(
            connection_id=conn.connection_id,
            from_trip_id=conn.from_trip_id,
            to_trip_id=conn.to_trip_id,
            min_transfer_minutes=conn.min_transfer_minutes,
        )
        for conn in payload.connections
    ]
    rescue_specs = [
        RebookRescueSpec(
            rescue_id=rescue.rescue_id,
            departure_minute=rescue.departure_minute,
            seats=rescue.seats,
        )
        for rescue in payload.rescues
    ]
    try:
        with db.write_tx(_db_path()) as conn:
            if db.has_actuals(conn) and not force:
                raise HTTPException(
                    status_code=409,
                    detail="当晚已有实发记录；如需重新录入并丢弃实发，请加 ?force=true",
                )
            db.replace_night(conn, trip_specs, connection_specs, rescue_specs)
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail=f"录入冲突: {exc}") from exc
    return _night_response()


def _night_response() -> NightResponse:
    with db.read_snapshot(_db_path()) as conn:
        night = db.load_night(conn)
        rows = conn.execute(
            "SELECT trip_id, minute, recorded_at FROM actual_departures "
            "ORDER BY trip_id"
        ).fetchall()
        entries = [
            (row["trip_id"], row["minute"], row["recorded_at"]) for row in rows
        ]
        rescues = db.load_rescues(conn)
        occupancy = db.rescue_occupancy(conn)
        rebooking_rows = db.load_rebookings(conn)
        version = db.get_night_version(conn)

    if night is None:
        return NightResponse(
            trips=[],
            connections=[],
            rescues=[],
            rebookings=[],
            actuals=[],
            snapshot_digest=_digest({}),
            night_version=version,
        )

    trips_by_id = {trip.trip_id: trip for trip in night.trips}
    return NightResponse(
        trips=[
            NightTripView(
                trip_id=trip.trip_id,
                planned_departure=trip.planned_departure,
                latest_departure=trip.latest_departure,
                actual_departure=night.actuals.get(trip.trip_id),
            )
            for trip in night.trips
        ],
        connections=[
            ConnectionView(
                connection_id=conn.connection_id,
                from_trip_id=conn.from_trip_id,
                to_trip_id=conn.to_trip_id,
                min_transfer_minutes=conn.min_transfer_minutes,
            )
            for conn in night.connections
        ],
        rescues=[
            RescueView(
                rescue_id=rescue.rescue_id,
                departure_minute=rescue.departure_minute,
                seats=rescue.seats,
                occupied_seats=occupancy.get(rescue.rescue_id, 0),
                remaining_seats=rescue.seats
                - occupancy.get(rescue.rescue_id, 0),
            )
            for rescue in rescues
        ],
        rebookings=[
            RebookingView(
                group_id=row.group_id,
                connection_id=row.connection_id,
                headcount=row.headcount,
                rescue_id=row.rescue_id,
                created_at=row.created_at,
            )
            for row in rebooking_rows
        ],
        actuals=[
            ActualEntry(
                trip_id=trip_id,
                minute=minute,
                recorded_at=recorded_at,
                outside_plan_window=_outside_window(
                    trips_by_id[trip_id].planned_departure,
                    trips_by_id[trip_id].latest_departure,
                    minute,
                ),
            )
            for trip_id, minute, recorded_at in entries
        ],
        snapshot_digest=_digest(night.actuals),
        night_version=version,
    )


@app.get(
    "/api/night",
    response_model=NightResponse,
    tags=["录入"],
    summary="查看当晚录入与实发",
)
def get_night() -> NightResponse:
    return _night_response()


@app.delete(
    "/api/night",
    response_model=DeleteNightResponse,
    tags=["录入"],
    summary="清空当晚数据",
)
def delete_night(
    force: bool = Query(False, description="已有实发时是否允许一并丢弃"),
) -> DeleteNightResponse:
    with db.write_tx(_db_path()) as conn:
        if not db.night_exists(conn):
            return DeleteNightResponse(deleted=False, actuals_discarded=0)
        actual_count = conn.execute(
            "SELECT COUNT(*) AS n FROM actual_departures"
        ).fetchone()["n"]
        if actual_count and not force:
            raise HTTPException(
                status_code=409,
                detail=f"已有 {actual_count} 条实发记录；如确认丢弃，请加 ?force=true",
            )
        db.clear_night(conn)
    return DeleteNightResponse(deleted=True, actuals_discarded=actual_count)


@app.post(
    "/api/trips/{trip_id}/actual",
    response_model=ActualReportResponse,
    tags=["实发"],
    summary="报实发时刻（只记首次）",
    responses={404: {"description": "车次未录入"}},
)
def report_actual(trip_id: str, payload: ActualIn) -> ActualReportResponse:
    try:
        with db.write_tx(_db_path()) as conn:
            row = conn.execute(
                "SELECT planned_minute, latest_minute FROM trips WHERE trip_id = ?",
                (trip_id,),
            ).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail=f"车次未录入: {trip_id}")
            planned, latest = row["planned_minute"], row["latest_minute"]
            created = db.record_actual(conn, trip_id, payload.minute)
            if created:
                # 实发变化会让在途改签批次的乐观校验失效，推进版本号。
                db._bump_night_version(conn)
            stored = conn.execute(
                "SELECT minute, recorded_at FROM actual_departures "
                "WHERE trip_id = ?",
                (trip_id,),
            ).fetchone()
    except sqlite3.Error as exc:
        raise HTTPException(status_code=503, detail="database unavailable") from exc

    kept = stored["minute"]
    outside = _outside_window(planned, latest, kept)
    if created:
        message = "已记录首次实发时刻"
    else:
        message = f"该车已有实发 {kept} 分钟，本次上报未覆盖"
    if outside:
        message += "（实发超出录入窗口，仍按实保留）"

    return ActualReportResponse(
        trip_id=trip_id,
        created=created,
        actual_departure=kept,
        first_reported_at=stored["recorded_at"],
        outside_plan_window=outside,
        message=message,
    )


@app.get(
    "/api/dispatch",
    response_model=DispatchResponse,
    tags=["调度"],
    summary="查留车指令",
    responses={404: {"description": "尚未录入当晚班次"}},
)
def get_dispatch(
    current_minute: int = Query(
        ..., ge=0, description="当前时刻（当晚起算的整数分钟）"
    ),
) -> DispatchResponse:
    # 只开一个读事务：班次、接驳、实发来自同一已提交状态。
    with db.read_snapshot(_db_path()) as conn:
        night = db.load_night(conn)
        if night is None:
            raise HTTPException(status_code=404, detail="尚未录入当晚班次")
        actuals = dict(night.actuals)

    digest = _digest(actuals)
    result = schedule(
        trips=night.trips,
        connections=night.connections,
        actuals=actuals,
        current_minute=current_minute,
    )

    trip_instructions = []
    for trip in night.trips:
        state = result.trip_states[trip.trip_id]
        outside = (
            _outside_window(
                trip.planned_departure, trip.latest_departure, state.departure
            )
            if state.status == "actual" and state.departure is not None
            else None
        )
        trip_instructions.append(
            TripInstruction(
                trip_id=trip.trip_id,
                planned_departure=trip.planned_departure,
                latest_departure=trip.latest_departure,
                status=state.status,
                earliest_departure=state.earliest_departure,
                actual_departure=actuals.get(trip.trip_id),
                suggested_departure=state.departure,
                delay_minutes=state.delay_minutes,
                outside_plan_window=outside,
            )
        )

    connection_instructions = []
    for conn in night.connections:
        from_state = result.trip_states[conn.from_trip_id]
        to_state = result.trip_states[conn.to_trip_id]
        if conn.connection_id in result.review_connection_ids:
            status = "review"
            reason = "涉及过了最晚时刻仍未报实发的车，需人工核实"
        elif conn.connection_id in result.kept_connection_ids:
            status = "kept"
            reason = "换乘间隔满足"
        else:
            status = "unkept"
            reason = "窗口内无法满足换乘间隔，未保住"
        gap = (
            None
            if from_state.departure is None or to_state.departure is None
            else to_state.departure - from_state.departure
        )
        connection_instructions.append(
            ConnectionInstruction(
                connection_id=conn.connection_id,
                from_trip_id=conn.from_trip_id,
                to_trip_id=conn.to_trip_id,
                min_transfer_minutes=conn.min_transfer_minutes,
                status=status,
                from_departure=from_state.departure,
                to_departure=to_state.departure,
                gap_minutes=gap,
                slack_minutes=(
                    None if gap is None else gap - conn.min_transfer_minutes
                ),
                reason=reason,
            )
        )

    return DispatchResponse(
        current_minute=current_minute,
        actual_snapshot=ActualSnapshot(digest=digest, actual_count=len(actuals)),
        actual_departures=dict(sorted(actuals.items())),
        trips=trip_instructions,
        connections=connection_instructions,
        kept_connection_ids=sorted(result.kept_connection_ids),
        unkept_connection_ids=sorted(result.unkept_connection_ids),
        review_connection_ids=sorted(result.review_connection_ids),
        overdue_trip_ids=sorted(result.overdue_trip_ids),
        total_delay_minutes=result.total_delay_minutes,
    )


def _rebook_conflict(
    detail: str,
    version: int | None = None,
    actuals: dict[str, int] | None = None,
) -> HTTPException:
    snapshot = (
        None
        if actuals is None
        else ActualSnapshot(
            digest=_digest(actuals), actual_count=len(actuals)
        )
    )
    return HTTPException(
        status_code=409,
        detail={
            "detail": detail,
            "retry": True,
            "night_version": version,
            "actual_snapshot": None if snapshot is None else snapshot.model_dump(),
        },
    )


@app.post(
    "/api/rebook",
    response_model=RebookResponse,
    tags=["改签"],
    summary="失接候车组改签救援车（整组分配，占座一起生效）",
    responses={
        404: {"description": "尚未录入当晚班次，或引用了不存在的接驳/救援车"},
        409: {"description": "已改签组信息被改动，或在途数据已变化需重试；本批不新增占座"},
    },
)
def rebook(payload: RebookIn) -> RebookResponse:
    # ---- 阶段 1：一个读事务里取一致快照，分配计算在事务外进行，
    #      期间实发上报不被阻塞。 ------------------------------------------
    with db.read_snapshot(_db_path()) as conn:
        night = db.load_night(conn)
        if night is None:
            raise HTTPException(status_code=404, detail="尚未录入当晚班次")
        rescues = db.load_rescues(conn)
        existing_rows = db.load_rebookings(conn)
        read_version = db.get_night_version(conn)
        actuals_snapshot = dict(night.actuals)

    conn_by_id = {c.connection_id: c for c in night.connections}
    rescue_by_id = {r.rescue_id: r for r in rescues}
    existing_by_group = {row.group_id: row for row in existing_rows}

    # 引用完整性（404，请求本身不合法）。
    incoming_ids = {g.group_id for g in payload.groups}
    for group in payload.groups:
        if group.connection_id not in conn_by_id:
            raise HTTPException(
                status_code=404,
                detail=f"候车组 {group.group_id}: 接驳未录入: {group.connection_id}",
            )
        unknown = [
            rid for rid in group.eligible_rescue_ids if rid not in rescue_by_id
        ]
        if unknown:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"候车组 {group.group_id}: 救援车未录入: {', '.join(unknown)}"
                ),
            )

    # ---- 阶段 2：已改签组重交通道：原样重放返回原去向；信息有改动则
    #      整批退回，且不新增任何占座。 ------------------------------------
    overlap = incoming_ids & set(existing_by_group)
    if overlap:
        for group in payload.groups:
            old = existing_by_group.get(group.group_id)
            if old is None:
                continue
            fingerprint = group_fingerprint(
                group.connection_id,
                group.headcount,
                group.eligible_rescue_ids,
            )
            changed = (
                old.connection_id != group.connection_id
                or old.headcount != group.headcount
                or old.fingerprint != fingerprint
            )
            if changed:
                raise _rebook_conflict(
                    f"候车组 {group.group_id} 已改签且本次信息有改动；"
                    "已改签组只能原样重交，本批整批退回、未新增占座",
                    version=read_version,
                    actuals=actuals_snapshot,
                )
        if len(overlap) != len(payload.groups):
            raise _rebook_conflict(
                "本批混合了已改签组与新组；已改签组请单独原样重交，"
                "新组请另起一批，本批整批退回、未新增占座",
                version=read_version,
                actuals=actuals_snapshot,
            )

        # 整批都是原样重放：不写库、不新增占座，直接回放原去向。
        # 余座以全量历史占座计算，反映最新座位情况（只用于展示，不落库）。
        used_total: dict[str, int] = {}
        for row in existing_rows:
            used_total[row.rescue_id] = (
                used_total.get(row.rescue_id, 0) + row.headcount
            )
        results: list[GroupRebookResult] = []
        for group in payload.groups:
            old = existing_by_group[group.group_id]
            facts = _facts_for(conn_by_id[group.connection_id], actuals_snapshot)
            results.append(
                GroupRebookResult(
                    group_id=group.group_id,
                    connection_id=group.connection_id,
                    headcount=group.headcount,
                    eligible_rescue_ids=list(group.eligible_rescue_ids),
                    board_minute=facts.board_minute,
                    from_actual=facts.from_actual,
                    to_actual=facts.to_actual,
                    status=STATUS_REPLAYED,
                    rescue_id=old.rescue_id,
                    reason=REASON_REPLAYED,
                )
            )
        remaining = {
            r.rescue_id: r.seats - used_total.get(r.rescue_id, 0) for r in rescues
        }
        return RebookResponse(
            current_minute=payload.current_minute,
            night_version=read_version,
            actual_snapshot=ActualSnapshot(
                digest=_digest(actuals_snapshot),
                actual_count=len(actuals_snapshot),
            ),
            applied=False,
            replayed=True,
            placed_headcount=0,
            placed_group_count=0,
            groups=results,
            rescue_remaining_seats=remaining,
            message="本批为已改签组原样重交，返回原改签，未新增占座",
        )

    # ---- 阶段 3：新批的纯函数分配（不持事务锁，实发可照常上报）。 -------
    facts_by_connection = {
        cid: _facts_for(conn, actuals_snapshot)
        for cid, conn in conn_by_id.items()
    }
    group_specs = [
        GroupSpec(
            group_id=g.group_id,
            connection_id=g.connection_id,
            headcount=g.headcount,
            eligible_rescue_ids=tuple(g.eligible_rescue_ids),
        )
        for g in payload.groups
    ]
    existing_occupancy: dict[str, int] = {}
    for row in existing_rows:
        existing_occupancy[row.rescue_id] = (
            existing_occupancy.get(row.rescue_id, 0) + row.headcount
        )

    allocation = allocate(
        groups=group_specs,
        rescues=rescues,
        facts_by_connection=facts_by_connection,
        current_minute=payload.current_minute,
        existing_occupancy=existing_occupancy,
    )

    # ---- 阶段 4：短写事务里做乐观校验；期间数据有变则整批重试、不落库。 --
    new_rows: list[db.RebookingRow] = []
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for group in payload.groups:
        outcome = allocation.outcomes[group.group_id]
        if outcome.status == STATUS_PLACED:
            assert outcome.rescue_id is not None
            new_rows.append(
                db.RebookingRow(
                    group_id=group.group_id,
                    connection_id=group.connection_id,
                    headcount=group.headcount,
                    fingerprint=group_fingerprint(
                        group.connection_id,
                        group.headcount,
                        group.eligible_rescue_ids,
                    ),
                    rescue_id=outcome.rescue_id,
                    created_at=created_at,
                )
            )

    affected_trip_ids = sorted(
        {
            trip_id
            for g in payload.groups
            for trip_id in (
                conn_by_id[g.connection_id].from_trip_id,
                conn_by_id[g.connection_id].to_trip_id,
            )
        }
    )
    affected_rescue_ids = sorted(
        {
            rid
            for g in payload.groups
            for rid in g.eligible_rescue_ids
        }
    )

    try:
        with db.write_tx(_db_path()) as conn:
            # 乐观校验只针对“本批涉及”的数据：不相关车次的实发、不相关
            # 救援车的余座、互不重叠的他批改签都不应误伤本批。
            current_version = db.get_night_version(conn)

            # 1) 重录/清空会改变班次/接驳结构；若本批引用的接驳或救援车
            #    已不存在，说明当晚被重录过，要求重试。
            current_conn = conn.execute(
                "SELECT 1 FROM connections WHERE connection_id = ?",
                (payload.groups[0].connection_id,),
            ).fetchone()
            if current_conn is None:
                raise _rebook_conflict(
                    "分配计算期间当晚被重录或清空，本批引用的接驳已不存在，"
                    "本批未新增占座，请按最新班表重试",
                    version=current_version,
                )
            for rescue_id in affected_rescue_ids:
                row = conn.execute(
                    "SELECT 1 FROM rescues WHERE rescue_id = ?", (rescue_id,)
                ).fetchone()
                if row is None:
                    raise _rebook_conflict(
                        f"分配计算期间救援车 {rescue_id} 随重录被删除，"
                        "本批未新增占座，请按最新班表重试",
                        version=current_version,
                    )

            # 2) 本批涉及车次的实发快照必须与计算时一致。
            current_actuals = db._load_actuals(conn)
            for trip_id in affected_trip_ids:
                if current_actuals.get(trip_id) != actuals_snapshot.get(trip_id):
                    raise _rebook_conflict(
                        f"分配计算期间车次 {trip_id} 的实发发生变化，"
                        "本批未新增占座，请按最新实发重试",
                        version=current_version,
                        actuals=current_actuals,
                    )

            # 3) 组号在计算期间被他批占用也拒绝（先于余座判断，给出更准确的
            #    原因；整组退回）。
            for group in payload.groups:
                row = conn.execute(
                    "SELECT 1 FROM rebookings WHERE group_id = ?",
                    (group.group_id,),
                ).fetchone()
                if row is not None:
                    raise _rebook_conflict(
                        f"候车组 {group.group_id} 在计算期间已被他批改签，"
                        "本批未新增占座，请重试",
                        version=current_version,
                    )

            # 4) 本批可乘救援车的余座必须与计算时一致。
            current_occupancy = db.rescue_occupancy(conn)
            for rescue_id in affected_rescue_ids:
                if current_occupancy.get(rescue_id, 0) != existing_occupancy.get(
                    rescue_id, 0
                ):
                    raise _rebook_conflict(
                        f"分配计算期间救援车 {rescue_id} 的余座发生变化，"
                        "本批未新增占座，请按最新余座重试",
                        version=current_version,
                    )

            if new_rows:
                db.insert_rebookings(conn, new_rows)
            db._bump_night_version(conn)
            committed_version = db.get_night_version(conn)
            final_occupancy = db.rescue_occupancy(conn)
    except HTTPException:
        raise
    except sqlite3.Error as exc:
        raise HTTPException(status_code=503, detail="database unavailable") from exc

    remaining_after = {
        r.rescue_id: r.seats - final_occupancy.get(r.rescue_id, 0) for r in rescues
    }
    group_results = [
        GroupRebookResult(
            group_id=group.group_id,
            connection_id=group.connection_id,
            headcount=group.headcount,
            eligible_rescue_ids=list(group.eligible_rescue_ids),
            board_minute=facts_by_connection[group.connection_id].board_minute,
            from_actual=facts_by_connection[group.connection_id].from_actual,
            to_actual=facts_by_connection[group.connection_id].to_actual,
            status=allocation.outcomes[group.group_id].status,
            rescue_id=allocation.outcomes[group.group_id].rescue_id,
            reason=allocation.outcomes[group.group_id].reason,
        )
        for group in payload.groups
    ]
    return RebookResponse(
        current_minute=payload.current_minute,
        night_version=committed_version,
        actual_snapshot=ActualSnapshot(
            digest=_digest(actuals_snapshot),
            actual_count=len(actuals_snapshot),
        ),
        applied=True,
        replayed=False,
        placed_headcount=allocation.placed_headcount,
        placed_group_count=allocation.placed_group_count,
        groups=group_results,
        rescue_remaining_seats=remaining_after,
        message=(
            f"改签与占座已一起生效：新安置 {allocation.placed_group_count} 组、"
            f"{allocation.placed_headcount} 人"
        ),
    )


def _facts_for(
    conn: ConnectionSpec, actuals: dict[str, int]
) -> ConnectionFacts:
    return ConnectionFacts(
        from_actual=actuals.get(conn.from_trip_id),
        to_actual=actuals.get(conn.to_trip_id),
        min_transfer_minutes=conn.min_transfer_minutes,
    )
