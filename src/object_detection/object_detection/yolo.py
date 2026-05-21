import os
import math
import time
from collections import Counter

import rclpy
from ament_index_python.packages import get_package_share_directory
from ultralytics import YOLO
import numpy as np


PACKAGE_NAME = "object_detection"
PACKAGE_PATH = get_package_share_directory(PACKAGE_NAME)

YOLO_MODEL_FILENAME  = "best.pt"
YOLO_CLASS_NAME_JSON = "class_name_tool.json"

YOLO_MODEL_PATH = os.path.join(PACKAGE_PATH, "resource", YOLO_MODEL_FILENAME)
YOLO_JSON_PATH  = os.path.join(PACKAGE_PATH, "resource", YOLO_CLASS_NAME_JSON)

# 신뢰도 임계값
CONFIDENCE_THRESHOLD = 0.85


def compute_grip_angle(kp_red, kp_white):
    """
    빨강(KP:0) -> 하양(KP:2) 벡터가 이미지 Y축(세로)과 이루는 각도 반환.
    이 각도만큼 J6를 회전하면 빨-노-하 선이 이미지 세로선과 평행이 됨.
    반환: angle_deg (deg), 0이면 이미 세로 정렬
    """
    if kp_red is None or kp_white is None:
        return 0.0
    if kp_red[0] <= 0 or kp_red[1] <= 0:
        return 0.0
    if kp_white[0] <= 0 or kp_white[1] <= 0:
        return 0.0

    dx = kp_white[0] - kp_red[0]
    dy = kp_white[1] - kp_red[1]

    # atan2(dx, dy): 이미지 Y축 기준 시계방향 양수
    angle_rad = math.atan2(dx, dy)
    angle_deg = math.degrees(angle_rad)
    return angle_deg


class YoloModel:
    def __init__(self):
        self.model = YOLO(YOLO_MODEL_PATH)
        self.reversed_class_dict = {v: k for k, v in self.model.names.items()}
        print(f"[YoloModel] class map: {self.model.names}")

    def capture_best_frame(self, img_node, target, timeout=10.0):
        """
        confidence >= 0.85인 프레임이 나올 때까지 기다렸다가
        조건을 만족하는 순간 즉시 그 프레임의 detection 결과를 반환합니다.

        반환: (box, score, kp0, kp1, kp2, angle_deg) 또는 전부 None
          box       : [x1,y1,x2,y2]
          score     : confidence
          kp0       : 빨강 픽셀 [x,y]
          kp1       : 노랑 픽셀 [x,y]  (그립 포인트)
          kp2       : 하양 픽셀 [x,y]
          angle_deg : 빨강->하양 벡터와 이미지 Y축의 각도 (J6 회전량)
        """
        label_id  = self.reversed_class_dict[target]
        end_time  = time.time() + timeout

        while time.time() < end_time:
            rclpy.spin_once(img_node, timeout_sec=0.05)
            frame = img_node.get_color_frame()
            if frame is None:
                continue

            results = self.model([frame], verbose=False)
            res     = results[0]
            has_kp  = res.keypoints is not None

            best_score = -1
            best_det   = None

            for i, (box, score, label) in enumerate(zip(
                res.boxes.xyxy.tolist(),
                res.boxes.conf.tolist(),
                res.boxes.cls.tolist(),
            )):
                if int(label) != label_id:
                    continue
                if score < CONFIDENCE_THRESHOLD:
                    continue
                if score > best_score:
                    best_score = score

                    kp0 = kp1 = kp2 = None
                    if has_kp:
                        kpts = res.keypoints.xy[i].tolist()
                        if len(kpts) > 0 and kpts[0][0] > 0:
                            kp0 = kpts[0]
                        if len(kpts) > 1 and kpts[1][0] > 0:
                            kp1 = kpts[1]
                        if len(kpts) > 2 and kpts[2][0] > 0:
                            kp2 = kpts[2]

                    angle_deg = compute_grip_angle(kp0, kp2)
                    best_det  = (box, score, kp0, kp1, kp2, angle_deg)

            if best_det is not None:
                box, score, kp0, kp1, kp2, angle_deg = best_det
                print(
                    f"[YoloModel] '{target}' captured! "
                    f"score={score:.3f}, "
                    f"kp0={kp0}, kp1={kp1}, kp2={kp2}, "
                    f"angle={angle_deg:.2f}deg"
                )
                return best_det

            time.sleep(0.05)

        print(f"[YoloModel] '{target}' not detected within {timeout}s")
        return None, None, None, None, None, 0.0