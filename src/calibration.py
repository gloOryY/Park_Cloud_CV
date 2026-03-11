# Вычисляет матрицу гомографии по 4 реперным точкам и трансформирует кадр в вид сверху

import cv2
import numpy as np


def compute_homography(image_points: list, world_points: list,
                       output_size: tuple = (800, 600)) -> tuple:
    src = np.float32(image_points)
    dst_world = np.float32(world_points)

    # Находим размеры парковки в метрах
    wx = dst_world[:, 0]
    wy = dst_world[:, 1]
    world_width = wx.max() - wx.min()
    world_height = wy.max() - wy.min()
    
    # Вычисляем масштаб чтобы вписать в output_size с сохранением пропорций
    scale = min(output_size[0] / world_width, output_size[1] / world_height)
    
    # Создаём точки в пикселях bird-eye и сдвигаем чтобы начать от (0,0)
    dst = np.float32([[
        (p[0] - wx.min()) * scale,
        (p[1] - wy.min()) * scale
    ] for p in dst_world])

    H, _ = cv2.findHomography(src, dst)
    return H, scale

# Применяет гомографию к кадру
def warp_to_birdseye(frame: np.ndarray, H: np.ndarray,
                     output_size: tuple = (800, 600)) -> np.ndarray:
    return cv2.warpPerspective(frame, H, (output_size[0], output_size[1]))

# Переводит точку плана обратно в пиксели bird-eye изображения
def world_to_image(world_pt: list, H: np.ndarray) -> tuple:
    pt = np.float32([[world_pt]])
    dst = cv2.perspectiveTransform(pt, H)
    return tuple(dst[0][0].astype(int))
