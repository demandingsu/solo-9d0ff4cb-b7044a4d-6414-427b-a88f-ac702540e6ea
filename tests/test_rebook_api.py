"""改签接口的端到端测试（FastAPI TestClient + SQLite）。"""

import importlib

import pytest
from fastapi.testclient import TestClient


NIGHT = {
    "trips": [
        {"trip_id": "G1001", "planned_departure": 60, "latest_departure": 75},
        {"trip_id": "G2001", "planned_departure": 68, "latest_departure": 120},
        {"trip_id": "G3001", "planned_departure": 100, "latest_departure": 130},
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
        {"rescue_id": "R2", "departure_minute": 115, "seats": 8},
    ],
}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("LASTBUS_DB_PATH", str(tmp_path / "night.db"))
    import app.main as main

    importlib.reload(main)
    with TestClient(main.app) as test_client:
        yield test_client


def _setup_missed(client):
    """G1001 实发 60（可登车 70），G2001 实发 65 < 70 -> C1 失接。"""
    client.put("/api/night", json=NIGHT)
    client.post("/api/trips/G1001/actual", json={"minute": 60})
    client.post("/api/trips/G2001/actual", json={"minute": 65})


def test_night_accepts_and_returns_rescues(client):
    client.put("/api/night", json=NIGHT)
    body = client.get("/api/night").json()
    assert [r["rescue_id"] for r in body["rescues"]] == ["R1", "R2"]
    assert body["rescues"][0] == {
        "rescue_id": "R1",
        "departure_minute": 95,
        "seats": 20,
        "occupied_seats": 0,
        "remaining_seats": 20,
    }
    assert body["rebookings"] == []
    assert body["night_version"] >= 1


def test_rescue_limit_and_validation(client):
    night = {
        "trips": [
            {"trip_id": "T1", "planned_departure": 10, "latest_departure": 60}
        ],
        "connections": [],
        "rescues": [
            {"rescue_id": f"R{i}", "departure_minute": 30, "seats": 5}
            for i in range(4)
        ],
    }
    assert client.put("/api/night", json=night).status_code == 422

    night["rescues"] = [
        {"rescue_id": "R1", "departure_minute": 30, "seats": 5},
        {"rescue_id": "R1", "departure_minute": 40, "seats": 5},
    ]
    assert client.put("/api/night", json=night).status_code == 422

    night["rescues"] = [
        {"rescue_id": "R1", "departure_minute": -1, "seats": 5},
    ]
    assert client.put("/api/night", json=night).status_code == 422

    night["rescues"] = [
        {"rescue_id": "R1", "departure_minute": 30, "seats": 0},
    ]
    assert client.put("/api/night", json=night).status_code == 422


def test_rebook_requires_night(client):
    resp = client.post(
        "/api/rebook",
        json={
            "current_minute": 80,
            "groups": [
                {
                    "group_id": "G1",
                    "connection_id": "C1",
                    "headcount": 3,
                    "eligible_rescue_ids": ["R1"],
                }
            ],
        },
    )
    assert resp.status_code == 404


def test_rebook_unknown_connection_and_rescue_404(client):
    _setup_missed(client)
    resp = client.post(
        "/api/rebook",
        json={
            "current_minute": 80,
            "groups": [
                {
                    "group_id": "G1",
                    "connection_id": "NOPE",
                    "headcount": 3,
                    "eligible_rescue_ids": ["R1"],
                }
            ],
        },
    )
    assert resp.status_code == 404

    resp = client.post(
        "/api/rebook",
        json={
            "current_minute": 80,
            "groups": [
                {
                    "group_id": "G1",
                    "connection_id": "C1",
                    "headcount": 3,
                    "eligible_rescue_ids": ["R9"],
                }
            ],
        },
    )
    assert resp.status_code == 404


def test_rebook_places_missed_group_and_occupies_seats(client):
    _setup_missed(client)
    resp = client.post(
        "/api/rebook",
        json={
            "current_minute": 80,
            "groups": [
                {
                    "group_id": "GRP1",
                    "connection_id": "C1",
                    "headcount": 8,
                    "eligible_rescue_ids": ["R1", "R2"],
                }
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["applied"] is True
    assert body["replayed"] is False
    assert body["placed_headcount"] == 8
    assert body["placed_group_count"] == 1
    g = body["groups"][0]
    assert g["status"] == "placed"
    assert g["rescue_id"] == "R1"  # R1 95 >= 可登车 70 且 >= 当前 80
    assert g["board_minute"] == 70
    assert g["from_actual"] == 60 and g["to_actual"] == 65
    assert body["rescue_remaining_seats"] == {"R1": 12, "R2": 8}

    night = client.get("/api/night").json()
    assert night["rebookings"][0]["group_id"] == "GRP1"
    assert night["rebookings"][0]["rescue_id"] == "R1"
    r1 = next(r for r in night["rescues"] if r["rescue_id"] == "R1")
    assert r1["occupied_seats"] == 8 and r1["remaining_seats"] == 12


def test_rebook_review_when_actual_missing(client):
    client.put("/api/night", json=NIGHT)
    # 只有前车实发，后车缺实发 -> 待核
    client.post("/api/trips/G1001/actual", json={"minute": 60})
    resp = client.post(
        "/api/rebook",
        json={
            "current_minute": 80,
            "groups": [
                {
                    "group_id": "GRP1",
                    "connection_id": "C1",
                    "headcount": 8,
                    "eligible_rescue_ids": ["R1"],
                }
            ],
        },
    )
    body = resp.json()
    assert body["applied"] is True
    assert body["placed_headcount"] == 0
    g = body["groups"][0]
    assert g["status"] == "review"
    assert g["rescue_id"] is None
    assert g["to_actual"] is None
    # 待核不占座
    night = client.get("/api/night").json()
    assert night["rebookings"] == []
    assert night["rescues"][0]["occupied_seats"] == 0


def test_rebook_not_missed_group_is_unplaced(client):
    client.put("/api/night", json=NIGHT)
    # G1001=60 -> 可登车 70；G2001=80 >= 70，没失接
    client.post("/api/trips/G1001/actual", json={"minute": 60})
    client.post("/api/trips/G2001/actual", json={"minute": 80})
    resp = client.post(
        "/api/rebook",
        json={
            "current_minute": 70,
            "groups": [
                {
                    "group_id": "GRP1",
                    "connection_id": "C1",
                    "headcount": 8,
                    "eligible_rescue_ids": ["R1"],
                }
            ],
        },
    )
    body = resp.json()
    assert body["placed_headcount"] == 0
    assert body["groups"][0]["status"] == "unplaced"
    assert "未失接" in body["groups"][0]["reason"]


def test_rebook_respects_current_minute(client):
    _setup_missed(client)  # board = 70
    # 当前 100：R1(95) 早于当前，只剩 R2(115) 合规
    resp = client.post(
        "/api/rebook",
        json={
            "current_minute": 100,
            "groups": [
                {
                    "group_id": "GRP1",
                    "connection_id": "C1",
                    "headcount": 8,
                    "eligible_rescue_ids": ["R1", "R2"],
                }
            ],
        },
    )
    body = resp.json()
    assert body["groups"][0]["rescue_id"] == "R2"
    assert body["rescue_remaining_seats"]["R2"] == 0

    # 当前 120：两趟救援车都早于当前 -> 无法安置
    resp = client.post(
        "/api/rebook",
        json={
            "current_minute": 120,
            "groups": [
                {
                    "group_id": "GRP2",
                    "connection_id": "C1",
                    "headcount": 2,
                    "eligible_rescue_ids": ["R1", "R2"],
                }
            ],
        },
    )
    body = resp.json()
    assert body["groups"][0]["status"] == "unplaced"
    assert "可登车" in body["groups"][0]["reason"]


def test_replay_identical_batch_returns_original_rebooking(client):
    _setup_missed(client)
    payload = {
        "current_minute": 80,
        "groups": [
            {
                "group_id": "GRP1",
                "connection_id": "C1",
                "headcount": 8,
                "eligible_rescue_ids": ["R1", "R2"],
            }
        ],
    }
    first = client.post("/api/rebook", json=payload).json()
    assert first["applied"] is True
    seats_after_first = client.get("/api/night").json()["rescues"][0][
        "occupied_seats"
    ]

    # 原样重交（current_minute 可不同，组信息一致即可）
    replay_payload = dict(payload, current_minute=88)
    second = client.post("/api/rebook", json=replay_payload)
    assert second.status_code == 200
    body = second.json()
    assert body["applied"] is False
    assert body["replayed"] is True
    assert body["placed_headcount"] == 0
    assert body["groups"][0]["status"] == "replayed"
    assert body["groups"][0]["rescue_id"] == "R1"

    # 未新增占座
    night = client.get("/api/night").json()
    assert len(night["rebookings"]) == 1
    assert night["rescues"][0]["occupied_seats"] == seats_after_first == 8


def test_modified_group_info_rejects_whole_batch(client):
    _setup_missed(client)
    client.post(
        "/api/rebook",
        json={
            "current_minute": 80,
            "groups": [
                {
                    "group_id": "GRP1",
                    "connection_id": "C1",
                    "headcount": 8,
                    "eligible_rescue_ids": ["R1"],
                }
            ],
        },
    )
    before = client.get("/api/night").json()
    # 改人数
    resp = client.post(
        "/api/rebook",
        json={
            "current_minute": 80,
            "groups": [
                {
                    "group_id": "GRP1",
                    "connection_id": "C1",
                    "headcount": 9,
                    "eligible_rescue_ids": ["R1"],
                }
            ],
        },
    )
    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["retry"] is True
    assert "GRP1" in detail["detail"]

    # 改可乘救援车
    resp2 = client.post(
        "/api/rebook",
        json={
            "current_minute": 80,
            "groups": [
                {
                    "group_id": "GRP1",
                    "connection_id": "C1",
                    "headcount": 8,
                    "eligible_rescue_ids": ["R1", "R2"],
                }
            ],
        },
    )
    assert resp2.status_code == 409

    # 改原接驳
    resp3 = client.post(
        "/api/rebook",
        json={
            "current_minute": 80,
            "groups": [
                {
                    "group_id": "GRP1",
                    "connection_id": "C2",
                    "headcount": 8,
                    "eligible_rescue_ids": ["R1"],
                }
            ],
        },
    )
    assert resp3.status_code == 409

    # 整批退回：占座与改签维持原样
    after = client.get("/api/night").json()
    assert after["rebookings"] == before["rebookings"]
    assert after["rescues"] == before["rescues"]


def test_mixed_replayed_and_new_group_rejects_batch(client):
    _setup_missed(client)
    client.post(
        "/api/rebook",
        json={
            "current_minute": 80,
            "groups": [
                {
                    "group_id": "OLD",
                    "connection_id": "C1",
                    "headcount": 3,
                    "eligible_rescue_ids": ["R1"],
                }
            ],
        },
    )
    resp = client.post(
        "/api/rebook",
        json={
            "current_minute": 80,
            "groups": [
                {
                    "group_id": "OLD",
                    "connection_id": "C1",
                    "headcount": 3,
                    "eligible_rescue_ids": ["R1"],
                },
                {
                    "group_id": "NEW",
                    "connection_id": "C1",
                    "headcount": 2,
                    "eligible_rescue_ids": ["R1"],
                },
            ],
        },
    )
    assert resp.status_code == 409
    assert "混合" in resp.json()["detail"]["detail"]
    night = client.get("/api/night").json()
    assert [r["group_id"] for r in night["rebookings"]] == ["OLD"]


def test_whole_group_competition_across_batches(client):
    _setup_missed(client)
    # 第一批：15 人上 R1（20 座），余 5
    client.post(
        "/api/rebook",
        json={
            "current_minute": 80,
            "groups": [
                {
                    "group_id": "BIG1",
                    "connection_id": "C1",
                    "headcount": 15,
                    "eligible_rescue_ids": ["R1"],
                }
            ],
        },
    )
    # 第二批：6 人组 R1 放不下（余 5），R2(115) 有 8 座 -> 整组转 R2
    resp = client.post(
        "/api/rebook",
        json={
            "current_minute": 80,
            "groups": [
                {
                    "group_id": "BIG2",
                    "connection_id": "C1",
                    "headcount": 6,
                    "eligible_rescue_ids": ["R1", "R2"],
                }
            ],
        },
    )
    body = resp.json()
    assert body["groups"][0]["status"] == "placed"
    assert body["groups"][0]["rescue_id"] == "R2"
    night = client.get("/api/night").json()
    occupancy = {r["rescue_id"]: r["occupied_seats"] for r in night["rescues"]}
    assert occupancy == {"R1": 15, "R2": 6}

    # 第三批：10 人组两车都放不下（R1 余 5、R2 余 2）-> 不安置，不占座
    resp = client.post(
        "/api/rebook",
        json={
            "current_minute": 80,
            "groups": [
                {
                    "group_id": "BIG3",
                    "connection_id": "C1",
                    "headcount": 10,
                    "eligible_rescue_ids": ["R1", "R2"],
                }
            ],
        },
    )
    body = resp.json()
    assert body["groups"][0]["status"] == "unplaced"
    assert "余座不足" in body["groups"][0]["reason"]
    night = client.get("/api/night").json()
    occupancy = {r["rescue_id"]: r["occupied_seats"] for r in night["rescues"]}
    assert occupancy == {"R1": 15, "R2": 6}


def test_interleaved_rebookings_accumulate_and_replay_stays_stable(client):
    _setup_missed(client)
    # 交错：改签一批 -> 报一个实发（不影响 C1 快照的两端）-> 再改签
    first = client.post(
        "/api/rebook",
        json={
            "current_minute": 80,
            "groups": [
                {
                    "group_id": "G1",
                    "connection_id": "C1",
                    "headcount": 4,
                    "eligible_rescue_ids": ["R1"],
                }
            ],
        },
    ).json()
    assert first["groups"][0]["rescue_id"] == "R1"

    # G3001 实发上报：与 C1 无关，不影响在途批次
    client.post("/api/trips/G3001/actual", json={"minute": 105})

    second = client.post(
        "/api/rebook",
        json={
            "current_minute": 85,
            "groups": [
                {
                    "group_id": "G2",
                    "connection_id": "C1",
                    "headcount": 5,
                    "eligible_rescue_ids": ["R1", "R2"],
                }
            ],
        },
    ).json()
    assert second["groups"][0]["status"] == "placed"
    # R1 余 16，5 人组仍可上 R1
    assert second["groups"][0]["rescue_id"] == "R1"

    # 重放第一批：原去向不变、不新增占座
    replay = client.post(
        "/api/rebook",
        json={
            "current_minute": 90,
            "groups": [
                {
                    "group_id": "G1",
                    "connection_id": "C1",
                    "headcount": 4,
                    "eligible_rescue_ids": ["R1"],
                }
            ],
        },
    ).json()
    assert replay["replayed"] is True
    assert replay["groups"][0]["rescue_id"] == "R1"

    night = client.get("/api/night").json()
    assert sorted(r["group_id"] for r in night["rebookings"]) == ["G1", "G2"]
    r1 = next(r for r in night["rescues"] if r["rescue_id"] == "R1")
    assert r1["occupied_seats"] == 9


def test_rerecord_night_clears_rebookings_and_bumps_version(client):
    _setup_missed(client)
    client.post(
        "/api/rebook",
        json={
            "current_minute": 80,
            "groups": [
                {
                    "group_id": "G1",
                    "connection_id": "C1",
                    "headcount": 4,
                    "eligible_rescue_ids": ["R1"],
                }
            ],
        },
    )
    version_before = client.get("/api/night").json()["night_version"]

    # 有实发，普通重录被拒
    assert client.put("/api/night", json=NIGHT).status_code == 409
    # force 重录：改签、占座、实发全清
    resp = client.put("/api/night", json=NIGHT, params={"force": True})
    assert resp.status_code == 200
    body = resp.json()
    assert body["rebookings"] == []
    assert all(r["occupied_seats"] == 0 for r in body["rescues"])
    assert body["actuals"] == []
    assert body["night_version"] > version_before


def test_delete_night_clears_rebookings(client):
    _setup_missed(client)
    client.post(
        "/api/rebook",
        json={
            "current_minute": 80,
            "groups": [
                {
                    "group_id": "G1",
                    "connection_id": "C1",
                    "headcount": 4,
                    "eligible_rescue_ids": ["R1"],
                }
            ],
        },
    )
    assert client.delete("/api/night").status_code == 409
    deleted = client.delete("/api/night", params={"force": True})
    assert deleted.status_code == 200
    body = client.get("/api/night").json()
    assert body["trips"] == []
    assert body["rescues"] == []
    assert body["rebookings"] == []


def test_batch_size_and_payload_validation(client):
    _setup_missed(client)
    # 9 个组超限
    resp = client.post(
        "/api/rebook",
        json={
            "current_minute": 80,
            "groups": [
                {
                    "group_id": f"G{i}",
                    "connection_id": "C1",
                    "headcount": 1,
                    "eligible_rescue_ids": ["R1"],
                }
                for i in range(9)
            ],
        },
    )
    assert resp.status_code == 422

    # 空救援车列表
    resp = client.post(
        "/api/rebook",
        json={
            "current_minute": 80,
            "groups": [
                {
                    "group_id": "G1",
                    "connection_id": "C1",
                    "headcount": 1,
                    "eligible_rescue_ids": [],
                }
            ],
        },
    )
    assert resp.status_code == 422

    # 组号重复
    resp = client.post(
        "/api/rebook",
        json={
            "current_minute": 80,
            "groups": [
                {
                    "group_id": "DUP",
                    "connection_id": "C1",
                    "headcount": 1,
                    "eligible_rescue_ids": ["R1"],
                },
                {
                    "group_id": "DUP",
                    "connection_id": "C1",
                    "headcount": 2,
                    "eligible_rescue_ids": ["R1"],
                },
            ],
        },
    )
    assert resp.status_code == 422

    # 人数非正
    resp = client.post(
        "/api/rebook",
        json={
            "current_minute": 80,
            "groups": [
                {
                    "group_id": "G1",
                    "connection_id": "C1",
                    "headcount": 0,
                    "eligible_rescue_ids": ["R1"],
                }
            ],
        },
    )
    assert resp.status_code == 422


def test_actual_report_bumps_night_version(client):
    client.put("/api/night", json=NIGHT)
    v0 = client.get("/api/night").json()["night_version"]
    client.post("/api/trips/G1001/actual", json={"minute": 60})
    v1 = client.get("/api/night").json()["night_version"]
    assert v1 == v0 + 1
    # 重复上报不推进版本
    client.post("/api/trips/G1001/actual", json={"minute": 99})
    v2 = client.get("/api/night").json()["night_version"]
    assert v2 == v1
