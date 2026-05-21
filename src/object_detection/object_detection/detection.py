import json
import numpy as np
import rclpy
from rclpy.node import Node
import cv2
from cv_bridge import CvBridge

from ament_index_python.packages import get_package_share_directory
from od_msg.srv import SrvDepthPosition
from sensor_msgs.msg import Image
from object_detection.realsense import ImgNode
from object_detection.yolo import YoloModel, YOLO_JSON_PATH, CONFIDENCE_THRESHOLD


PACKAGE_NAME = 'object_detection'
PACKAGE_PATH = get_package_share_directory(PACKAGE_NAME)

KP_COLORS = [(0, 0, 255), (0, 255, 255), (255, 255, 255)]  # R, Y, W
KP_LABELS = ['KP:0', 'KP:1', 'KP:2']


class ObjectDetectionNode(Node):
    def __init__(self, model_name='yolo'):
        super().__init__('object_detection_node')
        self.img_node   = ImgNode()
        self.model      = self._load_model(model_name)
        self.intrinsics = self._wait_for_valid_data(
            self.img_node.get_camera_intrinsic, "camera intrinsics"
        )
        self.create_service(
            SrvDepthPosition, 'get_3d_position', self.handle_get_depth
        )

        self.bridge = CvBridge()

        # 라이브 detection 화면 (/detection_image)
        self.detection_pub = self.create_publisher(Image, '/detection_image', 10)

        # 0.85 이상 캡처된 순간 프레임 (/captured_frame)
        self.captured_pub  = self.create_publisher(Image, '/captured_frame', 10)

        with open(YOLO_JSON_PATH, 'r', encoding='utf-8') as f:
            self.class_dict = json.load(f)

        self.current_target = None
        self.last_pixel_x   = None
        self.last_pixel_y   = None

        self.create_timer(0.1, self._publish_detection_image)
        self.get_logger().info("ObjectDetectionNode initialized.")

    # ------------------------------------------------------------------ #
    #  라이브 시각화 publisher (/detection_image)
    # ------------------------------------------------------------------ #
    def _publish_detection_image(self):
        rclpy.spin_once(self.img_node, timeout_sec=0.0)
        frame = self.img_node.get_color_frame()
        if frame is None:
            return
        frame = frame.copy()
        h, w  = frame.shape[:2]
        cx_img, cy_img = w // 2, h // 2

        cv2.drawMarker(frame, (cx_img, cy_img), (0, 255, 0),
                       cv2.MARKER_CROSS, 40, 2)

        results = self.model.model([frame], verbose=False)
        res     = results[0]
        has_kp  = res.keypoints is not None
        current_kp1 = None

        for i, (box, score, label) in enumerate(zip(
            res.boxes.xyxy.tolist(),
            res.boxes.conf.tolist(),
            res.boxes.cls.tolist(),
        )):
            if score < 0.5:
                continue
            x1, y1, x2, y2 = map(int, box)
            name      = res.names[int(label)]
            is_target = (self.current_target is not None and
                         name == self.current_target)
            box_color = (0, 255, 0) if is_target else (100, 100, 100)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color,
                          3 if is_target else 1)
            conf_color = (0, 255, 0) if score >= CONFIDENCE_THRESHOLD else (0, 100, 255)
            cv2.putText(frame, f"{name} {score:.2f}", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, conf_color, 2)

            if has_kp:
                kpts = res.keypoints.xy[i].tolist()
                for idx, (kx, ky) in enumerate(kpts):
                    if kx <= 0 or ky <= 0:
                        continue
                    c   = KP_COLORS[idx] if idx < len(KP_COLORS) else (128, 128, 128)
                    lbl = KP_LABELS[idx] if idx < len(KP_LABELS) else str(idx)
                    r   = 8 if is_target else 5
                    cv2.circle(frame, (int(kx), int(ky)), r, c, -1)
                    cv2.circle(frame, (int(kx), int(ky)), r + 4, (255, 255, 255), 1)
                    cv2.putText(frame, lbl, (int(kx) + 10, int(ky)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)

                if len(kpts) >= 3:
                    kp0, kp2 = kpts[0], kpts[2]
                    if kp0[0] > 0 and kp2[0] > 0:
                        cv2.line(frame,
                                 (int(kp0[0]), int(kp0[1])),
                                 (int(kp2[0]), int(kp2[1])),
                                 (180, 180, 180), 2)

                if is_target and len(kpts) > 1:
                    kp1 = kpts[1]
                    if kp1[0] > 0 and kp1[1] > 0:
                        current_kp1 = kp1
                        cv2.arrowedLine(frame,
                                        (int(kp1[0]), int(kp1[1])),
                                        (cx_img, cy_img),
                                        (0, 200, 255), 2, tipLength=0.15)

        self._draw_hud(frame, cx_img, cy_img, current_kp1, w, h)
        self.detection_pub.publish(
            self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        )

    def _draw_hud(self, frame, cx_img, cy_img, kp1, w, h):
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.rectangle(frame, (0, 0), (w, 70), (30, 30, 30), -1)
        if self.current_target is None:
            t_str, t_col = "Target: (waiting...)", (150, 150, 150)
        else:
            t_str, t_col = f"Target: {self.current_target.upper()}", (0, 220, 255)
        cv2.putText(frame, t_str, (10, 25), font, 0.8, t_col, 2)

        if kp1 is not None:
            dx   = kp1[0] - cx_img
            dy   = kp1[1] - cy_img
            dist = (dx**2 + dy**2) ** 0.5
            ok   = dist < 15
            o_str = (f"KP:1 dx={dx:+.1f}px dy={dy:+.1f}px "
                     f"dist={dist:.1f}px "
                     f"{'[ALIGNED]' if ok else '[MOVING]'}")
            o_col = (0, 255, 100) if ok else (0, 100, 255)
        else:
            o_str = ("KP:1  -- NOT detected --"
                     if self.current_target else "KP:1  -- idle --")
            o_col = (150, 150, 150)
        cv2.putText(frame, o_str, (10, 55), font, 0.65, o_col, 2)

    # ------------------------------------------------------------------ #
    #  캡처 프레임 시각화 (/captured_frame)
    # ------------------------------------------------------------------ #
    def _publish_captured_frame(self, frame, box, score, kp0, kp1, kp2, angle_deg, target):
        """
        0.85 이상으로 캡처된 단일 프레임에
        bbox + KP 3개 + 정보 텍스트를 그려서 /captured_frame 으로 publish.
        """
        vis = frame.copy()
        h, w = vis.shape[:2]
        cx, cy = w // 2, h // 2

        # 이미지 중앙 크로스헤어
        cv2.drawMarker(vis, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 40, 2)

        # bbox
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(vis, f"{target} {score:.3f}",
                    (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # 각 키포인트
        for idx, kp in enumerate([kp0, kp1, kp2]):
            if kp is None or kp[0] <= 0:
                continue
            c   = KP_COLORS[idx]
            lbl = KP_LABELS[idx]
            cv2.circle(vis, (int(kp[0]), int(kp[1])), 10, c, -1)
            cv2.circle(vis, (int(kp[0]), int(kp[1])), 14, (255, 255, 255), 2)
            cv2.putText(vis, lbl, (int(kp[0]) + 12, int(kp[1])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)

        # 빨강-하양 축 선
        if kp0 is not None and kp2 is not None and kp0[0] > 0 and kp2[0] > 0:
            cv2.line(vis,
                     (int(kp0[0]), int(kp0[1])),
                     (int(kp2[0]), int(kp2[1])),
                     (200, 200, 200), 2)

        # KP:1 -> 중앙 화살표
        if kp1 is not None and kp1[0] > 0:
            cv2.arrowedLine(vis,
                            (int(kp1[0]), int(kp1[1])),
                            (cx, cy),
                            (0, 200, 255), 2, tipLength=0.15)

        # 상단 정보 박스
        cv2.rectangle(vis, (0, 0), (w, 80), (20, 20, 20), -1)
        cv2.putText(vis,
                    f"[CAPTURED] Target: {target.upper()}  conf={score:.3f}",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        kp1_str = (f"KP:1=({kp1[0]:.0f},{kp1[1]:.0f})"
                   if kp1 is not None else "KP:1=None")
        cv2.putText(vis,
                    f"angle={angle_deg:.2f}deg  {kp1_str}",
                    (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)

        self.captured_pub.publish(
            self.bridge.cv2_to_imgmsg(vis, encoding='bgr8')
        )
        self.get_logger().info(
            f"[captured_frame] published for '{target}' (conf={score:.3f})"
        )

    # ------------------------------------------------------------------ #
    #  Service handler
    # ------------------------------------------------------------------ #
    def _load_model(self, name):
        if name.lower() == 'yolo':
            return YoloModel()
        raise ValueError(f"Unsupported model: {name}")

    def handle_get_depth(self, request, response):
        self.current_target = request.target
        self.get_logger().info(f"Request: target='{request.target}'")

        coords, angle, px, py, img_w, img_h = self._compute_position(request.target)
        response.depth_position = [float(x) for x in coords]
        response.angle          = float(angle)
        response.pixel_x        = float(px)
        response.pixel_y        = float(py)
        response.image_width    = float(img_w)
        response.image_height   = float(img_h)

        self.last_pixel_x = px
        self.last_pixel_y = py

        self.get_logger().info(
            f"Response: pos={response.depth_position}, "
            f"angle={angle:.2f}deg, "
            f"pixel=({px:.1f},{py:.1f}), "
            f"offset=({px - img_w/2:.1f},{py - img_h/2:.1f})px"
        )
        return response

    def _compute_position(self, target):
        rclpy.spin_once(self.img_node)
        frame  = self.img_node.get_color_frame()
        img_h, img_w = (frame.shape[:2] if frame is not None else (720, 1280))

        # 0.85 이상 단일 프레임 캡처
        box, score, kp0, kp1, kp2, angle_deg = self.model.capture_best_frame(
            self.img_node, target
        )

        if box is None:
            self.get_logger().warn("No detection (confidence < 0.85).")
            return (0.0, 0.0, 0.0), 0.0, 0.0, 0.0, img_w, img_h

        self.get_logger().info(
            f"Captured: score={score:.3f}, "
            f"kp0={kp0}, kp1={kp1}, kp2={kp2}, "
            f"angle={angle_deg:.2f}deg"
        )

        # 캡처 순간 프레임 시각화 후 /captured_frame publish
        rclpy.spin_once(self.img_node, timeout_sec=0.0)
        captured_frame = self.img_node.get_color_frame()
        if captured_frame is not None:
            self._publish_captured_frame(
                captured_frame, box, score, kp0, kp1, kp2, angle_deg, target
            )

        # 그립 포인트: KP:1 우선, 없으면 bbox 중심
        if kp1 is not None:
            cx_px, cy_px = int(kp1[0]), int(kp1[1])
            self.get_logger().info(f"Grip KP:1 (yellow): ({cx_px},{cy_px})")
        else:
            cx_px, cy_px = map(int, [(box[0]+box[2])/2, (box[1]+box[3])/2])
            self.get_logger().info(f"Grip bbox center: ({cx_px},{cy_px})")

        cz = self._get_depth(cx_px, cy_px)
        if cz is None:
            self.get_logger().warn("Depth out of range.")
            return (0.0, 0.0, 0.0), 0.0, float(cx_px), float(cy_px), img_w, img_h

        coords = self._pixel_to_camera_coords(cx_px, cy_px, cz)
        return coords, angle_deg, float(cx_px), float(cy_px), float(img_w), float(img_h)

    def _get_depth(self, x, y):
        frame = self._wait_for_valid_data(self.img_node.get_depth_frame, "depth frame")
        try:
            return frame[y, x]
        except IndexError:
            self.get_logger().warn(f"Coordinates ({x},{y}) out of range.")
            return None

    def _wait_for_valid_data(self, getter, description):
        data = getter()
        while data is None or (isinstance(data, np.ndarray) and not data.any()):
            rclpy.spin_once(self.img_node)
            self.get_logger().info(f"Retry getting {description}.")
            data = getter()
        return data

    def _pixel_to_camera_coords(self, x, y, z):
        fx  = self.intrinsics['fx']
        fy  = self.intrinsics['fy']
        ppx = self.intrinsics['ppx']
        ppy = self.intrinsics['ppy']
        return (
            (x - ppx) * z / fx,
            (y - ppy) * z / fy,
            z
        )


def main(args=None):
    rclpy.init(args=args)
    node = ObjectDetectionNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()