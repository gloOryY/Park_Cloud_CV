# ParkCloud CV — Модуль занятости парковочных мест

Пет проект: анализ занятости машиномест по видеопотоку.

## Архитектура
```
Видеопоток (камера / RTSP / файл)
        │
        ▼
[calibration.py]  ← config/parking_map.json
  Гомография → bird's eye view
        │
        ▼
[detector.py]
  YOLOv8 детекция автомобилей
  IoU с полигонами машиномест
        │
        ▼
[event_stream.py]
  Поток событий: spot_id, status, occupancy
        │
        ▼
  events.jsonl  (или webhook / Kafka)
```

## Установка
```bash
pip install -r requirements.txt
```

## Запуск
```bash
# На видеофайле
python main.py --source parking_demo.mp4 --map config/parking_map.json --show

# На RTSP-потоке
python main.py --source rtsp://192.168.1.10/stream1 --cam cam1 --show
```

## Формат событий (events.jsonl)
```json
{"timestamp": "2026-03-04T10:00:01Z", "spot_id": 3, "status": "occupied", "occupancy": 0.71}
{"timestamp": "2026-03-04T10:05:22Z", "spot_id": 3, "status": "free",     "occupancy": 0.04}
```

## Калибровка новой камеры
В `config/parking_map.json` добавьте блок `camera_anchors`:
```json
"cam2": {
  "image_points": [[px1,py1],[px2,py2],[px3,py3],[px4,py4]],
  "world_points": [[wx1,wy1],[wx2,wy2],[wx3,wy3],[wx4,wy4]]
}
```
Запустите `python main.py --source ... --cam cam2`.
