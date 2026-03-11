# Скрипт для калибровки камеры: разметка парковочных мест вручную. Сохраняет координаты мест напрямую в пикселях bird-eye view

import cv2
import json
import numpy as np

cap = cv2.VideoCapture("parking_demo.mp4")
ret, frame = cap.read()
cap.release()

if not ret:
    print("Не удалось прочитать видео")
    exit(1)

h, w = frame.shape[:2]
max_w = 1280
scale = min(1.0, max_w / w)
frame_display = cv2.resize(frame, (int(w * scale), int(h * scale)))

print("\n ШАГ 1: Разметка парковочной ЗОНЫ ")
print("Кликните 4 угла области, где находятся все парковочные места:")
print("  1. Левый верхний")
print("  2. Правый верхний")
print("  3. Правый нижний")
print("  4. Левый нижний")
print("Нажмите 's' когда закончите, 'q' для выхода")

zone_points = []

def zone_click(event, x, y, flags, param):
    global zone_points
    if event == cv2.EVENT_LBUTTONDOWN:
        zone_points.append([x, y])
        print(f"Точка {len(zone_points)}: [{x}, {y}]")
        img = frame_display.copy()
        for i, pt in enumerate(zone_points):
            cv2.circle(img, tuple(pt), 8, (0, 200, 200), -1)
            cv2.putText(img, str(i+1), (pt[0]+10, pt[1]), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 200), 2)
        if len(zone_points) >= 2:
            pts = np.array(zone_points, dtype=np.int32)
            cv2.polylines(img, [pts], False, (0, 200, 200), 2)
        cv2.imshow("Zone", img)

cv2.namedWindow("Zone")
cv2.setMouseCallback("Zone", zone_click)
cv2.imshow("Zone", frame_display)

while True:
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        exit(0)
    elif key == ord('s') and len(zone_points) == 4:
        break
    elif key == ord('s'):
        print(f"Нужно 4 точки, сейчас {len(zone_points)}")

cv2.destroyWindow("Zone")

# Конвертируем координаты обратно к оригинальному размеру видео
zone_points_orig = [[int(p[0] / scale), int(p[1] / scale)] for p in zone_points]

print("\n ШАГ 2: Разметка парковочных мест ")
print("Кликайте 4 угла КАЖДОГО места по часовой стрелке")
print("'s' - завершить место, 'f' - закончить разметку, 'q' - выход")

spots = []
current_spot = []

def spot_click(event, x, y, flags, param):
    global current_spot, spots
    if event == cv2.EVENT_LBUTTONDOWN:
        current_spot.append([x, y])
        print(f"Место #{len(spots)+1}, точка {len(current_spot)}: [{x}, {y}]")
        img = frame_display.copy()
        # Рисуем готовые места
        for i, spot in enumerate(spots):
            pts = np.array(spot, dtype=np.int32)
            cv2.polylines(img, [pts], True, (0, 255, 0), 2)
            cv2.putText(img, f"#{i+1}", 
                        (int(np.mean(spot, axis=0)[0]), int(np.mean(spot, axis=0)[1])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        # Рисуем текущее
        for i, pt in enumerate(current_spot):
            cv2.circle(img, tuple(pt), 6, (0, 0, 255), -1)
            cv2.putText(img, str(i+1), (pt[0]+10, pt[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 1)
        if len(current_spot) >= 2:
            cv2.polylines(img, [np.array(current_spot, dtype=np.int32)], False, (0, 0, 255), 2)
        cv2.imshow("Spots", img)

cv2.namedWindow("Spots")
cv2.setMouseCallback("Spots", spot_click)
cv2.imshow("Spots", frame_display)

while True:
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        exit(0)
    elif key == ord('f'):
        if current_spot:
            print(f"Предупреждение: незавершённое место из {len(current_spot)} точек не сохранено")
        break
    elif key == ord('s'):
        if len(current_spot) == 4:
            spots.append(current_spot)
            print(f" Место #{len(spots)} сохранено")
            current_spot = []
        else:
            print(f"Нужно 4 точки, сейчас {len(current_spot)}")

cv2.destroyAllWindows()

if not spots:
    print("Ошибка: не размечено ни одного места")
    exit(1)

# Конвертируем в оригинальные координаты видео
spots_orig = [[[int(p[0] / scale), int(p[1] / scale)] for p in spot] for spot in spots]

# Вычисляем гомографию для bird-eye view
src_pts = np.float32(zone_points_orig)
dst_pts = np.float32([
    [0, 0],           # верх-лев
    [800, 0],         # верх-прав
    [800, 600],       # низ-прав
    [0, 600]          # низ-лев
])
H = cv2.getPerspectiveTransform(src_pts, dst_pts)

# Переводим полигоны мест в координаты bird-eye 
bird_eye_spots = []
for i, spot in enumerate(spots_orig):
    bird_pts = []
    for pt in spot:
        p = np.float32([[pt]])
        transformed = cv2.perspectiveTransform(p, H)[0][0]
        bird_pts.append([float(transformed[0]), float(transformed[1])])
    bird_eye_spots.append({"id": i+1, "polygon": bird_pts})

config = {
    "description": "Карта парковки (ручная разметка)",
    "spots": bird_eye_spots,
    "camera_anchors": {
        "cam1": {
            "image_points": zone_points_orig,
            "world_points": [[0, 0], [800, 0], [800, 600], [0, 600]],
            "homography": [[float(x) for x in row] for row in H.tolist()]
        }
    }
}

with open("config/parking_map.json", "w", encoding="utf-8") as f:
    json.dump(config, f, indent=2)

print(f"\n Сохранено {len(bird_eye_spots)} мест в config/parking_map.json")
print("Запускайте: python main.py --source parking_demo.mp4 --cam cam1 --show")
