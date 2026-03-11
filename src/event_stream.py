# Генерирует события изменения состояния машиномест (занято / свободно)

import time
import json
from datetime import datetime


OCCUPANCY_THRESHOLD = 0.10  # 10% площади места занято - считаем занятым


class ParkingEventStream:
    def __init__(self, spot_ids: list, output_file: str = "events.jsonl"):
        self.state = {sid: None for sid in spot_ids}  # None = не инициализировано
        self.output_file = output_file

    # Принимает новое значение occupancy для места. Возвращает dict, если состояние изменилось, иначе None
    def update(self, spot_id: int, occupancy: float) -> dict | None:
        occupied = occupancy >= OCCUPANCY_THRESHOLD
        prev = self.state.get(spot_id)

        if prev == occupied:
            return None  # состояние не изменилось

        self.state[spot_id] = occupied
        event = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "spot_id": spot_id,
            "status": "occupied" if occupied else "free",
            "occupancy": occupancy
        }
        self._write(event)
        return event

    def _write(self, event: dict):
        with open(self.output_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    # Текущее состояние всех мест
    def snapshot(self) -> dict:
        return dict(self.state)
