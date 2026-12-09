"""API tests: FastAPI TestClient + async HTTPX client with ASGITransport."""

from collections.abc import Iterator
from datetime import date
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from hotel_booking.api import app
from hotel_booking.availability_client import Query, check_many, fetch_with_retry
from hotel_booking.config import get_settings

pytestmark = pytest.mark.integration
STAY = {"check_in": "2026-12-20", "check_out": "2026-12-23"}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'api.db').as_posix()}")
    get_settings.cache_clear()  # settings must see the test database
    with TestClient(app) as test_client:  # runs lifespan -> creates schema in the test DB
        for number, room_type, price in [
            (101, "single", 1200),
            (102, "single", 1150),
            (301, "suite", 4200),
        ]:
            test_client.post(
                "/rooms", json={"number": number, "room_type": room_type, "price": price}
            )
        test_client.post("/guests", json={"name": "Olena", "email": "olena@example.com"})
        yield test_client


def test_list_and_filter_rooms(client: TestClient) -> None:
    assert [r["number"] for r in client.get("/rooms").json()] == [101, 102, 301]
    response = client.get("/rooms", params={"room_type": "single", "max_price": 1180})
    assert response.status_code == 200 and [r["number"] for r in response.json()] == [102]


def test_create_room_validation_and_conflict(client: TestClient) -> None:
    bad = client.post("/rooms", json={"number": -1, "room_type": "villa", "price": 0})
    assert bad.status_code == 422
    assert {e["loc"][-1] for e in bad.json()["detail"]} == {"number", "room_type", "price"}
    assert (
        client.post("/rooms", json={"number": 101, "room_type": "single", "price": 1}).status_code
        == 409
    )


def test_reservation_lifecycle(client: TestClient) -> None:
    created = client.post(
        "/reservations", json={"room_number": 301, "guest_email": "olena@example.com", **STAY}
    )
    assert created.status_code == 201
    body = created.json()
    assert body["total"] == pytest.approx(12600) and body["status"] == "active"
    assert client.get(f"/reservations/{body['id']}").json()["room_number"] == 301
    available = client.get("/rooms/available", params=STAY).json()
    assert 301 not in [r["number"] for r in available]
    double = client.post(
        "/reservations", json={"room_number": 301, "guest_email": "olena@example.com", **STAY}
    )
    assert double.status_code == 409
    assert client.delete(f"/reservations/{body['id']}").status_code == 204
    assert client.delete(f"/reservations/{body['id']}").status_code == 404
    assert client.get("/reservations/999").status_code == 404


def test_cheapest_revenue_patch_and_summary(client: TestClient) -> None:
    assert client.get("/rooms/cheapest", params=STAY).json()["number"] == 102
    assert client.patch("/rooms/102", json={"price": 1300}).json()["price"] == 1300
    assert client.patch("/rooms/999", json={"price": 1300}).status_code == 404
    assert client.get("/rooms/revenue", params={"nights": 2}).json() == {
        "nights": 2,
        "potential": pytest.approx(13400),
        "actual": 0,
    }
    summary = client.get("/stats/summary").json()
    assert summary["rooms"] == 3 and summary["free_tonight"] == 3


def test_query_and_body_validation(client: TestClient) -> None:
    wrong = client.get(
        "/rooms/available", params={"check_in": "2026-12-23", "check_out": "2026-12-20"}
    )
    assert wrong.status_code == 422
    assert client.get("/rooms/revenue", params={"nights": 0}).status_code == 422
    assert client.post("/guests", json={"name": "X", "email": "not-email"}).status_code == 422
    assert (
        client.post("/guests", json={"name": "Olena", "email": "olena@example.com"}).status_code
        == 409
    )
    assert (
        client.post(
            "/reservations", json={"room_number": 999, "guest_email": "olena@example.com", **STAY}
        ).status_code
        == 404
    )


@pytest.mark.asyncio
async def test_async_client_against_asgi_app(client: TestClient) -> None:
    transport = httpx.ASGITransport(app=app)
    queries = [
        Query(101, date(2026, 12, 20), date(2026, 12, 23)),
        Query(999, date(2026, 12, 20), date(2026, 12, 23)),
    ]
    results = await check_many("http://test", queries, limit=2, transport=transport)
    assert [(r.available, r.error) for r in results] == [(True, None), (None, "room not found")]


@pytest.mark.asyncio
async def test_retry_after_transient_errors() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503)
        return httpx.Response(200, json={"available": False})

    async with httpx.AsyncClient(base_url="http://x", transport=httpx.MockTransport(handler)) as c:
        result = await fetch_with_retry(
            c, Query(1, date(2026, 1, 1), date(2026, 1, 2)), backoff=0.01
        )
    assert (result.available, result.attempts) == (False, 3)


@pytest.mark.asyncio
async def test_retry_gives_up_on_connection_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    results = await check_many(
        "http://x",
        [Query(1, date(2026, 1, 1), date(2026, 1, 2))],
        transport=httpx.MockTransport(handler),
    )
    assert results[0].error == "ConnectError" and results[0].attempts == 3
