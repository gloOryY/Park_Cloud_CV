# Детекция автомобилей через YOLOv8 и вычисление занятости машиномест по IoU

import numpy as np
import cv2
from shapely.geometry import box as shapely_box, Polygon


VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def load_model(model_path: str = "yolov8m.pt"):
    # Загружает YOLOv8. При первом запуске скачивает веса 
    from ultralytics import YOLO
    return YOLO(model_path)


def detect_vehicles(model, frame: np.ndarray, conf_threshold: float = 0.3) -> list:
    # Запускает инференс и возвращает список bounding boxes транспортных средств
    results = model(frame, verbose=False)[0]
    detections = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        if cls_id not in VEHICLE_CLASSES:
            continue
        conf = float(box.conf[0])
        if conf < conf_threshold:
            continue
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        detections.append({
            "bbox": [x1, y1, x2, y2],
            "conf": round(conf, 3),
            "class": VEHICLE_CLASSES[cls_id]
        })
    return detections


def bbox_to_polygon(bbox: list) -> Polygon:
    x1, y1, x2, y2 = bbox
    return shapely_box(x1, y1, x2, y2)

    # Проецирует bounding box с оригинального кадра на bird-eye плоскость. Возвращает прямоугольный bbox в пикселях bird-eye
def project_bbox_to_birdseye(bbox: list, H: np.ndarray) -> list:
    x1, y1, x2, y2 = bbox
    # 4 угла
    pts = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    bird_pts = cv2.perspectiveTransform(pts, H)
    
    # Возвращаем ограничивающий прямоугольник
    bx1 = float(bird_pts[:, 0, 0].min())
    by1 = float(bird_pts[:, 0, 1].min())
    bx2 = float(bird_pts[:, 0, 0].max())
    by2 = float(bird_pts[:, 0, 1].max())
    return [bx1, by1, bx2, by2]


def compute_occupancy(spot_polygon: list, detections: list) -> float:
    # Координаты полигона машиноместа
    spot = Polygon(spot_polygon)
    max_coverage = 0.0
    
    # Cписок детекций с bbox в координатах bird-eye
    for det in detections:
        car = bbox_to_polygon(det["bbox"])
        if not spot.intersects(car):
            continue
        intersection = spot.intersection(car).area
        # coverage = сколько % площади места занято машиной
        coverage = intersection / spot.area if spot.area > 0 else 0.0
        max_coverage = max(max_coverage, coverage)
    
    return round(max_coverage, 3)
