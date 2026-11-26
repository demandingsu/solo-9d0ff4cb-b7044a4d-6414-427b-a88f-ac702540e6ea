"""请求/响应模型与录入校验。"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

MAX_TRIPS = 10
MAX_CONNECTIONS = 12
MAX_RESCUES = 3
MAX_REBOOK_GROUPS = 8

TripId = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=64),
]
ConnectionId = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=64),
]
RescueId = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=64),
]
GroupId = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=64),
]


class TripIn(BaseModel):
    trip_id: TripId = Field(description="车次编号，当晚唯一")
    planned_departure: int = Field(
        ge=0, description="计划发车时刻（当晚起算的整数分钟）"
    )
    latest_departure: int = Field(
        ge=0, description="允许的最晚发车时刻（录入上限，整数分钟）"
    )

    @model_validator(mode="after")
    def _check_window(self) -> "TripIn":
        if self.latest_departure < self.planned_departure:
            raise ValueError(
                f"车次 {self.trip_id}: 最晚发车时刻不能早于计划时刻"
            )
        return self


class ConnectionIn(BaseModel):
    connection_id: ConnectionId = Field(description="接驳编号，当晚唯一")
    from_trip_id: TripId = Field(description="前车（乘客到达的车次）")
    to_trip_id: TripId = Field(description="后车（乘客要换乘的车次）")
    min_transfer_minutes: int = Field(
        ge=0,
        description="从前车发出到乘客能登上后车所需的最少分钟数",
    )

    @model_validator(mode="after")
    def _check_direction(self) -> "ConnectionIn":
        if self.from_trip_id == self.to_trip_id:
            raise ValueError(f"接驳 {self.connection_id}: 前后车不能相同")
        return self


class RescueIn(BaseModel):
    rescue_id: RescueId = Field(description="救援车编号，当晚唯一")
    departure_minute: int = Field(
        ge=0, description="救援车发车时刻（当晚起算的整数分钟）"
    )
    seats: int = Field(gt=0, description="救援车座位数（正整数）")


class NightIn(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "trips": [
                    {
                        "trip_id": "G1001",
                        "planned_departure": 60,
                        "latest_departure": 75,
                    },
                    {
                        "trip_id": "G2001",
                        "planned_departure": 68,
                        "latest_departure": 120,
                    },
                    {
                        "trip_id": "G3001",
                        "planned_departure": 100,
                        "latest_departure": 130,
                    },
                ],
                "connections": [
                    {
                        "connection_id": "C1",
                        "from_trip_id": "G1001",
                        "to_trip_id": "G2001",
                        "min_transfer_minutes": 10,
                    },
                    {
                        "connection_id": "C2",
                        "from_trip_id": "G2001",
                        "to_trip_id": "G3001",
                        "min_transfer_minutes": 25,
                    },
                ],
                "rescues": [
                    {"rescue_id": "R1", "departure_minute": 95, "seats": 20},
                    {"rescue_id": "R2", "departure_minute": 115, "seats": 12},
                ],
            }
        }
    )

    trips: list[TripIn] = Field(
        min_length=1, max_length=MAX_TRIPS, description="最多 10 趟车"
    )
    connections: list[ConnectionIn] = Field(
        default_factory=list,
        max_length=MAX_CONNECTIONS,
        description="最多 12 条接驳",
    )
    rescues: list[RescueIn] = Field(
        default_factory=list,
        max_length=MAX_RESCUES,
        description="最多 3 趟救援车（编号、发车分钟、座位数）",
    )

    @model_validator(mode="after")
    def _check_consistency(self) -> "NightIn":
        trip_ids = [trip.trip_id for trip in self.trips]
        if len(set(trip_ids)) != len(trip_ids):
            raise ValueError("车次编号不能重复")

        known = set(trip_ids)
        connection_ids: set[str] = set()
        pairs: set[tuple[str, str]] = set()
        for conn in self.connections:
            if conn.connection_id in connection_ids:
                raise ValueError(f"接驳编号重复: {conn.connection_id}")
            connection_ids.add(conn.connection_id)
            if conn.from_trip_id not in known or conn.to_trip_id not in known:
                raise ValueError(
                    f"接驳 {conn.connection_id}: 前后车必须是本晚已录入的车次"
                )
            pair = (conn.from_trip_id, conn.to_trip_id)
            if pair in pairs:
                raise ValueError(
                    f"接驳 {conn.connection_id}: 同一对前后车已存在接驳"
                )
            pairs.add(pair)

        rescue_ids = [rescue.rescue_id for rescue in self.rescues]
        if len(set(rescue_ids)) != len(rescue_ids):
            raise ValueError("救援车编号不能重复")
        return self


class ActualIn(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"example": {"minute": 72}}
    )
    minute: int = Field(
        ge=0, description="实发时刻（当晚起算的整数分钟），超出窗口也照实保留"
    )


class ActualReportResponse(BaseModel):
    trip_id: str
    created: bool = Field(description="true 表示这次是首次上报并已写入")
    actual_departure: int = Field(description="最终保留的实发时刻")
    first_reported_at: str
    outside_plan_window: bool = Field(
        description="实发是否落在录入的 [计划时刻, 最晚时刻] 之外（仅提示，不影响保留）"
    )
    message: str


class NightTripView(BaseModel):
    trip_id: str
    planned_departure: int
    latest_departure: int
    actual_departure: int | None = None


class ConnectionView(BaseModel):
    connection_id: str
    from_trip_id: str
    to_trip_id: str
    min_transfer_minutes: int


class ActualEntry(BaseModel):
    trip_id: str
    minute: int
    recorded_at: str
    outside_plan_window: bool


class RescueView(BaseModel):
    rescue_id: str
    departure_minute: int
    seats: int
    occupied_seats: int = Field(description="已被改签占掉的座位数")
    remaining_seats: int


class RebookingView(BaseModel):
    group_id: str
    connection_id: str
    headcount: int
    rescue_id: str
    created_at: str


class NightResponse(BaseModel):
    trips: list[NightTripView]
    connections: list[ConnectionView]
    rescues: list[RescueView] = []
    rebookings: list[RebookingView] = []
    actuals: list[ActualEntry]
    snapshot_digest: str
    night_version: int = Field(0, description="当晚数据版本号；重录/清空/实发/改签都会推进")


class ActualSnapshot(BaseModel):
    digest: str
    actual_count: int


class TripInstruction(BaseModel):
    trip_id: str
    planned_departure: int
    latest_departure: int
    status: Literal["actual", "pending", "overdue"]
    earliest_departure: int | None = Field(
        None, description="待发车窗口下界 max(当前时刻, 计划时刻)；已实发/待核为 null"
    )
    actual_departure: int | None = None
    suggested_departure: int | None = Field(
        None, description="建议发车时刻；已实发取实发，待核为 null"
    )
    delay_minutes: int | None = Field(
        None, description="待发车建议时刻相对计划时刻的晚点；其他状态为 null"
    )
    outside_plan_window: bool | None = Field(
        None, description="仅已实发车：实发是否超出录入窗口"
    )


class ConnectionInstruction(BaseModel):
    connection_id: str
    from_trip_id: str
    to_trip_id: str
    min_transfer_minutes: int
    status: Literal["kept", "unkept", "review"]
    from_departure: int | None = None
    to_departure: int | None = None
    gap_minutes: int | None = Field(
        None, description="后车发车 - 前车发车；任一端无时刻则为 null"
    )
    slack_minutes: int | None = Field(
        None, description="gap - 最少换乘分钟；负数表示没保住"
    )
    reason: str


class DispatchResponse(BaseModel):
    current_minute: int
    actual_snapshot: ActualSnapshot
    actual_departures: dict[str, int] = Field(
        description="本份答复使用的已提交实发快照"
    )
    trips: list[TripInstruction]
    connections: list[ConnectionInstruction]
    kept_connection_ids: list[str]
    unkept_connection_ids: list[str]
    review_connection_ids: list[str]
    overdue_trip_ids: list[str]
    total_delay_minutes: int = Field(
        description="待发车建议时刻相对计划时刻的总晚点"
    )


class DeleteNightResponse(BaseModel):
    deleted: bool
    actuals_discarded: int


class HealthResponse(BaseModel):
    status: str


class RebookGroupIn(BaseModel):
    group_id: GroupId = Field(description="候车组编号，本批内唯一")
    connection_id: ConnectionId = Field(description="原接驳编号（必须是当晚已录入的接驳）")
    headcount: int = Field(gt=0, description="本组人数（正整数）；整组同乘一趟救援车")
    eligible_rescue_ids: list[RescueId] = Field(
        min_length=1,
        max_length=MAX_RESCUES,
        description="能搭的救援车编号（当晚救援车的子集，自动去重）",
    )

    @model_validator(mode="after")
    def _dedupe_rescues(self) -> "RebookGroupIn":
        seen: set[str] = set()
        deduped: list[str] = []
        for rescue_id in self.eligible_rescue_ids:
            if rescue_id not in seen:
                seen.add(rescue_id)
                deduped.append(rescue_id)
        self.eligible_rescue_ids = deduped
        return self


class RebookIn(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "current_minute": 90,
                "groups": [
                    {
                        "group_id": "GRP-1",
                        "connection_id": "C1",
                        "headcount": 8,
                        "eligible_rescue_ids": ["R1", "R2"],
                    },
                    {
                        "group_id": "GRP-2",
                        "connection_id": "C2",
                        "headcount": 5,
                        "eligible_rescue_ids": ["R1"],
                    },
                ],
            }
        }
    )

    current_minute: int = Field(
        ge=0, description="当前时刻（当晚起算的整数分钟）"
    )
    groups: list[RebookGroupIn] = Field(
        min_length=1, max_length=MAX_REBOOK_GROUPS, description="最多 8 个候车组"
    )

    @model_validator(mode="after")
    def _check_unique_groups(self) -> "RebookIn":
        group_ids = [group.group_id for group in self.groups]
        if len(set(group_ids)) != len(group_ids):
            raise ValueError("本批候车组编号不能重复")
        return self


class GroupRebookResult(BaseModel):
    group_id: str
    connection_id: str
    headcount: int
    eligible_rescue_ids: list[str]
    board_minute: int | None = Field(
        None, description="可登车时刻 = 前车实发 + 换乘分钟；缺前车实发为 null"
    )
    from_actual: int | None
    to_actual: int | None
    status: Literal["placed", "unplaced", "review", "replayed"]
    rescue_id: str | None = Field(None, description="安置/原改签所上的救援车编号")
    reason: str


class RebookResponse(BaseModel):
    current_minute: int
    night_version: int = Field(description="本次生效后的数据版本号")
    actual_snapshot: ActualSnapshot
    applied: bool = Field(
        description="true=改签与占座已一起生效；false=原样重放（未新增占座）"
    )
    replayed: bool = Field(description="本批是否为已改签组的原样重交")
    placed_headcount: int = Field(description="本批新安置的人数（重放为 0）")
    placed_group_count: int
    groups: list[GroupRebookResult]
    rescue_remaining_seats: dict[str, int] = Field(
        description="本次处理后每趟救援车的剩余座位"
    )
    message: str
