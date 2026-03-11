# Обрабатывает видеофайл или поток RTSP.

import argparse
import json
import cv2
import numpy as np

from src.calibration import compute_homography, warp_to_birdseye
from src.detector import load_model, detect_vehicles, compute_occupancy
from src.event_stream import ParkingEventStream

# Переводит полигон из метров плана - пиксели bird-eye через гомографию
def world_poly_to_birdseye_px(polygon_m: list, H: np.ndarray, scale: float) -> list:
    pts = []
    for (wx, wy) in polygon_m:
        # мировые метры - нормированные координаты dst
        pts.append([wx * scale, wy * scale])
    return pts

# Рисует полигоны машиномест поверх bird-eye кадра
def draw_overlay(frame: np.ndarray, spots: list, states: dict, 
                 occupancy_values: dict = None) -> np.ndarray:
    vis = frame.copy()
    if occupancy_values is None:
        occupancy_values = {}
    
    for spot in spots:
        sid = spot["id"]
        occupied = states.get(sid, False)
        occ_value = occupancy_values.get(sid, 0.0)
        color = (0, 0, 220) if occupied else (0, 220, 50)
        pts = np.array(spot["_px_polygon"], dtype=np.int32)
        
        # Рисуем полигон с заполнением (полупрозрачный)
        overlay = vis.copy()
        cv2.fillPoly(overlay, [pts], color)
        cv2.addWeighted(overlay, 0.4, vis, 0.6, 0, vis)
        
        # Границы
        cv2.polylines(vis, [pts], True, color, 3)
        
        # Центр и текст
        cx = int(pts[:, 0].mean())
        cy = int(pts[:, 1].mean())
        status = "OCC" if occupied else "FREE"
        label = f"#{sid} {status} {occ_value:.0%}"
        
        # Фон для текста
        text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        cv2.rectangle(vis, (cx - text_size[0]//2 - 5, cy - 25),
                      (cx + text_size[0]//2 + 5, cy - 5), (0, 0, 0), -1)
        cv2.putText(vis, label, (cx - text_size[0]//2, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    
    return vis


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="Видеофайл или RTSP-поток")
    parser.add_argument("--map", default="config/parking_map.json")
    parser.add_argument("--cam", default="cam1", help="ID камеры в карте объекта")
    parser.add_argument("--output", default="events.jsonl")
    parser.add_argument("--show", action="store_true", help="Показать окно визуализации")
    args = parser.parse_args()

    # Загрузка карты
    with open(args.map, encoding="utf-8") as f:
        pmap = json.load(f)
    spots = pmap["spots"]
    cam_cfg = pmap["camera_anchors"][args.cam]

    # Гомография из конфига или вычисляем
    if "homography" in cam_cfg:
        H = np.array(cam_cfg["homography"], dtype=np.float32)
        scale = 1.0  # уже в пикселях bird-eye
    else:
        H, scale = compute_homography(
            cam_cfg["image_points"],
            cam_cfg["world_points"],
            output_size=(800, 600)
        )

    # Полигоны уже в пикселях bird-eye из конфига
    for spot in spots:
        spot["_px_polygon"] = spot["polygon"]

    model = load_model()
    stream = ParkingEventStream([s["id"] for s in spots], output_file=args.output)

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть источник: {args.source}")

    print("Запущено. Нажмите Q для выхода.")
    debug_mode = True  # Показывать рамки детекции
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Трансформация в bird-eye
        bird = warp_to_birdseye(frame, H, output_size=(800, 600))

        # Детекция автомобилей СРАЗУ на bird-eye кадре
        bird_detections = detect_vehicles(model, bird)

        # Занятость по каждому месту + события
        occupancy_values = {}
        for spot in spots:
            occ = compute_occupancy(spot["_px_polygon"], bird_detections)
            occupancy_values[spot["id"]] = occ
            event = stream.update(spot["id"], occ)
            if event:
                print(f"EVENT: {event}")

        # Отладка: выводим occupancy каждого места
        occ_str = ", ".join([f"#{sid}:{occ:.2f}" for sid, occ in occupancy_values.items()])
        print(f"Occupancy: {occ_str}")

        if args.show:
            vis = draw_overlay(bird, spots, stream.snapshot(), occupancy_values)
            
            # Рисуем рамки детекции для отладки
            if debug_mode:
                for det in bird_detections:
                    x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    label = f"{det['class']} {det['conf']:.2f}"
                    cv2.putText(vis, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
            
            cv2.imshow("ParkCloud CV", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print(f"События записаны в {args.output}")


if __name__ == "__main__":
    main()
