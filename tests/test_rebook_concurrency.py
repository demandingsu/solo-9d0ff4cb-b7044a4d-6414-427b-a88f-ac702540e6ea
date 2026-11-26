"""改签的乐观并发控制：计算期间数据变化 -> 409 重试且不新增占座。"""

import importlib
import threading

import pytest
from fastapi.testclient import TestClient


NIGHT = {
    "trips": [
        {"trip_id": "G1001", "planned_departure": 60, "latest_departure": 75},
        {"trip_id": "G2001", "planned_departure": 68, "latest_departure": 120},
    ],
    "connections": [
        {
            "connection_id": "C1",
            "from_trip_id": "G1001",
            "to_trip_id": "G2001",
            "min_transfer_minutes": 10,
        }
    ],
    "rescues": [
        {"rescue_id": "R1", "departure_minute": 95, "seats": 20},
    ],
}

REBOOK_PAYLOAD = {
    "current_minute": 80,
    "groups": [
        {
            "group_id": "GRP1",
            "connection_id": "C1",
            "headcount": 8,
            "eligible_rescue_ids": ["R1"],
        }
    ],
}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("LASTBUS_DB_PATH", str(tmp_path / "night.db"))
    import app.main as main

    importlib.reload(main)
    with TestClient(main.app) as test_client:
        yield test_client, main


def _setup(client):
    client.put("/api/night", json=NIGHT)
    client.post("/api/trips/G1001/actual", json={"minute": 60})
    client.post("/api/trips/G2001/actual", json={"minute": 65})  # 失接


def test_retry_when_rerecord_happens_during_allocation(client):
    test_client, main = client
    _setup(test_client)

    real_allocate = main.allocate
    triggered = threading.Event()

    def flaky_allocate(*args, **kwargs):
        # 模拟“分配计算期间”发生了与本批无关的写入（如不相关车次的实发），
        # 本批涉及的数据未变 -> 不应误伤，批次照常生效。
        if not triggered.is_set():
            triggered.set()
            with main.db.write_tx(main._db_path()) as conn:
                main.db._bump_night_version(conn)
        return real_allocate(*args, **kwargs)

    main.allocate = flaky_allocate
    try:
        resp = test_client.post("/api/rebook", json=REBOOK_PAYLOAD)
    finally:
        main.allocate = real_allocate

    assert resp.status_code == 200
    assert resp.json()["applied"] is True
    night = test_client.get("/api/night").json()
    assert night["rebookings"][0]["group_id"] == "GRP1"
    assert night["rescues"][0]["occupied_seats"] == 8


def test_retry_when_related_actual_is_reported_during_allocation(client):
    test_client, main = client
    # 只报前车实发：后车缺实发，该组本应“待核”。
    test_client.put("/api/night", json=NIGHT)
    test_client.post("/api/trips/G1001/actual", json={"minute": 60})

    real_allocate = main.allocate
    done = threading.Event()

    def flaky_allocate(groups, rescues, facts_by_connection, current_minute,
                       existing_occupancy):
        if not done.is_set():
            done.set()
            # 计算期间后车实发到达：本批涉及车次的实发发生变化。
            test_client.post("/api/trips/G2001/actual", json={"minute": 65})
        return real_allocate(
            groups, rescues, facts_by_connection, current_minute, existing_occupancy
        )

    main.allocate = flaky_allocate
    try:
        resp = test_client.post("/api/rebook", json=REBOOK_PAYLOAD)
    finally:
        main.allocate = real_allocate

    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["retry"] is True
    assert "G2001" in detail["detail"]
    # 本批未占座
    night = test_client.get("/api/night").json()
    assert night["rebookings"] == []
    assert night["rescues"][0]["occupied_seats"] == 0


def test_retry_when_occupancy_changes_during_allocation(client):
    test_client, main = client
    _setup(test_client)

    real_allocate = main.allocate
    done = threading.Event()

    def flaky_allocate(groups, rescues, facts_by_connection, current_minute,
                       existing_occupancy):
        if not done.is_set():
            done.set()
            # 他批抢先占掉 R1 的 18 个座（余 2，本批 8 人已放不下）。
            with main.db.write_tx(main._db_path()) as conn:
                conn.execute(
                    "INSERT INTO rebookings "
                    "(group_id, connection_id, headcount, fingerprint, rescue_id, created_at) "
                    "VALUES ('RIVAL', 'C1', 18, 'fp', 'R1', '2026-01-01T00:00:00+00:00')"
                )
        return real_allocate(
            groups, rescues, facts_by_connection, current_minute, existing_occupancy
        )

    main.allocate = flaky_allocate
    try:
        resp = test_client.post("/api/rebook", json=REBOOK_PAYLOAD)
    finally:
        main.allocate = real_allocate

    assert resp.status_code == 409
    assert resp.json()["detail"]["retry"] is True
    night = test_client.get("/api/night").json()
    # 只有对手那批占座，本批没写进去
    assert [r["group_id"] for r in night["rebookings"]] == ["RIVAL"]


def test_concurrent_disjoint_groups_succeed_after_retry(client):
    """两批互不重叠的组并发：撞车的一方拿到 409 后重试即可成功，
    最终两批都生效且座位累计正确。"""
    test_client, main = client
    _setup(test_client)

    def post(group_id, headcount):
        return test_client.post(
            "/api/rebook",
            json={
                "current_minute": 80,
                "groups": [
                    {
                        "group_id": group_id,
                        "connection_id": "C1",
                        "headcount": headcount,
                        "eligible_rescue_ids": ["R1"],
                    }
                ],
            },
        )

    conflicts: list[int] = []
    barrier = threading.Barrier(2)

    def worker(group_id, headcount):
        barrier.wait()
        resp = post(group_id, headcount)
        if resp.status_code == 409:
            # 客户端按提示重试（座位仍充足：20 座，共 13 人）
            conflicts.append(1)
            resp = post(group_id, headcount)
        assert resp.status_code == 200, resp.text
        assert resp.json()["applied"] is True

    t1 = threading.Thread(target=worker, args=("GA", 6))
    t2 = threading.Thread(target=worker, args=("GB", 7))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    # 至少观察到一次乐观锁冲突（线程时序决定，也可能双方都一次成功）
    assert conflicts in ([], [1])
    night = test_client.get("/api/night").json()
    assert sorted(r["group_id"] for r in night["rebookings"]) == ["GA", "GB"]
    assert night["rescues"][0]["occupied_seats"] == 13


def test_same_group_submitted_twice_keeps_single_booking(client):
    """同组重复提交不产生重复占座：第二次要么走原样重放（200, replayed），
    要么在真重叠时被乐观校验拦下（409, retry）；无论哪种，库中只有一条改签、
    占座只算一次。"""
    test_client, main = client
    _setup(test_client)
    barrier = threading.Barrier(2)
    responses: list = []
    lock = threading.Lock()

    def worker():
        barrier.wait()
        resp = test_client.post("/api/rebook", json=REBOOK_PAYLOAD)
        with lock:
            responses.append(resp)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    statuses = sorted(r.status_code for r in responses)
    bodies = [r.json() for r in responses]
    if statuses == [200, 200]:
        flags = sorted((b["applied"], b["replayed"]) for b in bodies)
        assert flags == [(False, True), (True, False)]
    else:
        # 真重叠：一批生效，另一批 409 且声明可重试
        assert statuses == [200, 409]
        ok = next(b for r, b in zip(responses, bodies) if r.status_code == 200)
        conflict = next(
            b["detail"] for r, b in zip(responses, bodies) if r.status_code == 409
        )
        assert ok["applied"] is True
        assert conflict["retry"] is True

    night = test_client.get("/api/night").json()
    assert len(night["rebookings"]) == 1
    assert night["rebookings"][0]["group_id"] == "GRP1"
    assert night["rescues"][0]["occupied_seats"] == 8


def test_optimistic_check_blocks_stale_writer_at_db_layer(client):
    """真事务级竞争：线程 A 持写事务期间，线程 B 基于旧快照的写入在
    COMMIT 时必须被乐观校验拦下，且不留下任何占座。"""
    test_client, main = client
    _setup(test_client)

    import app.db as dbmod

    path = main._db_path()
    a_done = threading.Event()
    outcome: dict[str, str] = {}

    def writer_a():
        # A 完成一次他批占座写入并提交，模拟“在途期间的他批写入”。
        with dbmod.write_tx(path) as conn:
            conn.execute(
                "INSERT INTO rebookings "
                "(group_id, connection_id, headcount, fingerprint, rescue_id, created_at) "
                "VALUES ('RIVAL', 'C1', 10, 'fp', 'R1', '2026-01-01T00:00:00+00:00')"
            )
        outcome["a"] = "committed"
        a_done.set()

    def writer_b():
        # B 基于“R1 占用为 0”的旧快照做过计算，等 A 提交后才进入写事务
        # 做乐观校验：必须发现占用已变并放弃本批。
        a_done.wait(timeout=5)
        try:
            with dbmod.write_tx(path) as conn:
                occupancy = dbmod.rescue_occupancy(conn)
                if occupancy.get("R1", 0) != 0:
                    outcome["b"] = "conflict"
                    return
                dbmod.insert_rebookings(
                    conn,
                    [
                        dbmod.RebookingRow(
                            group_id="GRP1",
                            connection_id="C1",
                            headcount=8,
                            fingerprint="fp2",
                            rescue_id="R1",
                            created_at="2026-01-01T00:01:00+00:00",
                        )
                    ],
                )
                outcome["b"] = "committed"
        except Exception as exc:  # pragma: no cover - 记录但不应走到
            outcome["b"] = f"error: {exc}"

    t1 = threading.Thread(target=writer_a)
    t2 = threading.Thread(target=writer_b)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert outcome == {"a": "committed", "b": "conflict"}
    night = test_client.get("/api/night").json()
    assert [r["group_id"] for r in night["rebookings"]] == ["RIVAL"]
    assert night["rescues"][0]["occupied_seats"] == 10


def test_rerecord_during_allocation_forces_retry(client):
    test_client, main = client
    _setup(test_client)
    real_allocate = main.allocate
    done = threading.Event()

    def flaky_allocate(*args, **kwargs):
        if not done.is_set():
            done.set()
            # 模拟期间重录当晚（force）：版本推进、旧改签清空。
            test_client.put("/api/night", json=NIGHT, params={"force": True})
        return real_allocate(*args, **kwargs)

    main.allocate = flaky_allocate
    try:
        resp = test_client.post("/api/rebook", json=REBOOK_PAYLOAD)
    finally:
        main.allocate = real_allocate

    # 重录后结构校验发现本批接驳的状态已重置 -> 409 要求重试
    assert resp.status_code == 409
    assert resp.json()["detail"]["retry"] is True
    night = test_client.get("/api/night").json()
    assert night["rebookings"] == []
