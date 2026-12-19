"""WebSocket fan-out with per-connection log subscriptions."""

from __future__ import annotations

import json

from fastapi import WebSocket


class Hub:
    def __init__(self) -> None:
        self._clients: dict[WebSocket, dict[str, int]] = {}

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._clients[websocket] = {}

    def disconnect(self, websocket: WebSocket) -> None:
        self._clients.pop(websocket, None)

    def subscribe(self, websocket: WebSocket, job_id: str, after_seq: int = 0) -> None:
        self._clients.setdefault(websocket, {})[job_id] = max(0, after_seq)

    def unsubscribe(self, websocket: WebSocket, job_id: str) -> None:
        self._clients.get(websocket, {}).pop(job_id, None)

    def advance(self, websocket: WebSocket, job_id: str, seq: int) -> None:
        subscriptions = self._clients.get(websocket)
        if subscriptions is not None and job_id in subscriptions:
            subscriptions[job_id] = seq

    def subscriptions(self) -> list[tuple[WebSocket, dict[str, int]]]:
        return list(self._clients.items())

    @property
    def client_count(self) -> int:
        return len(self._clients)

    async def broadcast(self, payload: dict) -> None:
        message = json.dumps(payload, separators=(",", ":"), default=str)
        for websocket in list(self._clients):
            try:
                await websocket.send_text(message)
            except Exception:
                self.disconnect(websocket)

    async def send(self, websocket: WebSocket, payload: dict) -> None:
        try:
            await websocket.send_text(json.dumps(payload, separators=(",", ":"), default=str))
        except Exception:
            self.disconnect(websocket)
