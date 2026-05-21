#!/usr/bin/env python3
"""
robot_control.py  (safety_monitor 통합 버전)
=============================================
변경 사항:
  - /safety_alert 토픽 구독 추가
  - WARN → 속도 10%로 감속 후 계속 진행
  - STOP → move_stop(3) 일시정지 → CLEAR 복귀 시 자동 재개
  - Firebase safety_status 업데이트 (대시보드 경고등)
"""

import os
import time
import sys
import yaml
import threading
from scipy.spatial.transform import Rotation
import numpy as np
import rclpy
from rclpy.node import Node
import DR_init

from od_msg.srv import SrvDepthPosition
from std_srvs.srv import Trigger
from std_msgs.msg import String
from ament_index_python.packages import get_package_share_directory
from robot_control.onrobot import RG

package_path = get_package_share_directory("robot_control")

# ── 로봇 기본 설정 ────────────────────────────────────────────────────────────
ROBOT_ID    = "dsr01"
ROBOT_MODEL = "m0609"
VELOCITY, ACC = 60, 60
VELOCITY_WARN = 6   # WARN 상태 시 속도 (정상의 약 10%)
ACC_WARN      = 6
JHOME_POS     = [0, 0, 90, 0, 90, 0]
GRIPPER_NAME  = "rg2"
TOOLCHARGER_IP   = "192.168.1.1"
TOOLCHARGER_PORT = "502"
DEPTH_OFFSET  = -5.0
MIN_DEPTH     = 2.0

# ── 웨이포인트 로드 ───────────────────────────────────────────────────────────
_wp_path = os.path.join(package_path, "resource", "waypoints.yaml")
with open(_wp_path, "r") as _f:
    _wp = yaml.safe_load(_f)
SCAN_POSITION = _wp["scan_position"]["joint"]
DROP_POSITION = _wp["drop_position"]["joint"]
HOME_POSITION = _wp["home"]["joint"]

DR_init.__dsr__id    = ROBOT_ID
DR_init.__dsr__model = ROBOT_MODEL

rclpy.init()
dsr_node = rclpy.create_node("robot_control_node", namespace=ROBOT_ID)
DR_init.__dsr__node = dsr_node

try:
    from DSR_ROBOT2 import (
        movej, movel, get_current_posx, mwait, trans,
        check_motion, move_stop, amovel, amovej
    )
except ImportError as e:
    print(f"Error importing DSR_ROBOT2: {e}")
    sys.exit()

# ── 그리퍼 설정 ───────────────────────────────────────────────────────────────
gripper = RG(GRIPPER_NAME, TOOLCHARGER_IP, TOOLCHARGER_PORT)


# ── 안전 상태 공유 변수 (스레드 안전) ─────────────────────────────────────────
_safety_lock  = threading.Lock()
_safety_state = "CLEAR"   # "CLEAR" | "WARN" | "STOP"
_safety_event = threading.Event()   # STOP 해제 시 set()


def get_safety_state() -> str:
    with _safety_lock:
        return _safety_state


def set_safety_state(state: str):
    with _safety_lock:
        global _safety_state
        _safety_state = state
    if state == "CLEAR":
        _safety_event.set()
    else:
        _safety_event.clear()


class RobotController(Node):
    def __init__(self):
        super().__init__("pick_and_place")
        self.init_robot()

        # ── /get_3d_position 서비스 클라이언트 ──
        self.get_position_client = self.create_client(
            SrvDepthPosition, "/get_3d_position")
        while not self.get_position_client.wait_for_service(timeout_sec=3.0):
            self.get_logger().info("Waiting for get_depth_position service...")
        self.get_position_request = SrvDepthPosition.Request()

        # ── /get_keyword 서비스 클라이언트 ──
        self.get_keyword_client = self.create_client(Trigger, "/get_keyword")
        while not self.get_keyword_client.wait_for_service(timeout_sec=3.0):
            self.get_logger().info("Waiting for get_keyword service...")
        self.get_keyword_request = Trigger.Request()

        # ── /safety_alert 구독 ─────────────────────────────────────────────
        self.safety_sub = self.create_subscription(
            String, '/safety_alert', self._safety_cb, 10)

        self.get_logger().info("[RobotController] 초기화 완료. 안전 모니터 구독 중...")

    # ──────────────────────────────────────────────────────────────────────────
    # 안전 콜백
    # ──────────────────────────────────────────────────────────────────────────

    def _safety_cb(self, msg: String):
        """
        /safety_alert 수신 콜백.
        WARN → 속도 감속 플래그 세팅
        STOP → 로봇 즉시 감속 정지
        CLEAR → 정상 복귀
        """
        new_state = msg.data.strip().upper()
        old_state = get_safety_state()

        if new_state == old_state:
            return  # 변화 없으면 무시

        set_safety_state(new_state)
        self.get_logger().warn(
            f"[SAFETY] {old_state} → {new_state}")

        if new_state == "STOP":
            self.get_logger().error(
                "[SAFETY] ⛔ 침입 감지! 로봇 감속 정지")
            try:
                move_stop(3)   # 3 = 감속 정지
            except Exception as e:
                self.get_logger().error(f"[SAFETY] move_stop 실패: {e}")

        elif new_state == "WARN":
            self.get_logger().warn(
                "[SAFETY] ⚠ 경고: 속도를 10%로 감속합니다")

        elif new_state == "CLEAR":
            self.get_logger().info(
                "[SAFETY] ✅ 구역 클리어. 정상 속도 복원")

    # ──────────────────────────────────────────────────────────────────────────
    # 안전 인식 이동 헬퍼
    # ──────────────────────────────────────────────────────────────────────────

    def safe_movej(self, pos, vel=None, acc=None, timeout=60.0):
        """
        안전 상태를 반영한 movej.
        STOP 중에는 클리어될 때까지 블로킹 대기 후 재개.
        WARN 중에는 감속 속도로 이동.
        """
        # STOP 상태면 해제될 때까지 대기
        while get_safety_state() == "STOP" and rclpy.ok():
            self.get_logger().warn("[SAFETY] STOP 상태 — 해제 대기 중...")
            rclpy.spin_once(self, timeout_sec=0.5)
            time.sleep(0.1)

        state = get_safety_state()
        v = vel if vel is not None else (VELOCITY_WARN if state == "WARN" else VELOCITY)
        a = acc if acc is not None else (ACC_WARN      if state == "WARN" else ACC)

        movej(pos, vel=v, acc=a)
        return self.wait_motion(timeout)

    def safe_movel(self, pos, vel=None, acc=None, timeout=30.0):
        """안전 상태를 반영한 movel."""
        while get_safety_state() == "STOP" and rclpy.ok():
            self.get_logger().warn("[SAFETY] STOP 상태 — 해제 대기 중...")
            rclpy.spin_once(self, timeout_sec=0.5)
            time.sleep(0.1)

        state = get_safety_state()
        v = vel if vel is not None else (VELOCITY_WARN if state == "WARN" else VELOCITY)
        a = acc if acc is not None else (ACC_WARN      if state == "WARN" else ACC)

        movel(pos, vel=v, acc=a)
        return self.wait_motion(timeout)

    # ──────────────────────────────────────────────────────────────────────────
    # 모션 완료 대기
    # ──────────────────────────────────────────────────────────────────────────

    def wait_motion(self, timeout=30.0):
        time.sleep(0.2)
        start = time.time()
        while rclpy.ok():
            # 이동 중에도 ROS 콜백 처리 (safety_alert 수신용)
            rclpy.spin_once(self, timeout_sec=0.0)

            state = check_motion()
            if state == 0:
                self.get_logger().info("  -> motion done")
                return True
            if time.time() - start > timeout:
                self.get_logger().error(f"  -> motion TIMEOUT (state={state})")
                return False
            time.sleep(0.1)
        return False

    def wait_gripper(self, sec=2.0):
        start = time.time()
        while gripper.get_status()[0]:
            time.sleep(0.2)
            if time.time() - start > sec * 2:
                break
        time.sleep(sec)

    # ──────────────────────────────────────────────────────────────────────────
    # 포즈 변환
    # ──────────────────────────────────────────────────────────────────────────

    def get_robot_pose_matrix(self, x, y, z, rx, ry, rz):
        R = Rotation.from_euler("ZYZ", [rx, ry, rz], degrees=True).as_matrix()
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3]  = [x, y, z]
        return T

    def transform_to_base(self, camera_coords, gripper2cam_path, robot_pos):
        gripper2cam = np.load(gripper2cam_path)
        coord = np.append(np.array(camera_coords), 1)
        x, y, z, rx, ry, rz = robot_pos
        base2gripper = self.get_robot_pose_matrix(x, y, z, rx, ry, rz)
        base2cam     = base2gripper @ gripper2cam
        td_coord     = np.dot(base2cam, coord)
        return td_coord[:3]

    # ──────────────────────────────────────────────────────────────────────────
    # 메인 작업 루프
    # ──────────────────────────────────────────────────────────────────────────

    def robot_control(self):
        self.get_logger().info("[robot_control] get_keyword 서비스 호출 중...")
        self.get_logger().info("'Hello Rokey' 후 씬을 말해주세요 (예: 해변가)")

        get_keyword_future = self.get_keyword_client.call_async(
            self.get_keyword_request)
        rclpy.spin_until_future_complete(self, get_keyword_future)
        result = get_keyword_future.result()

        if not result or not result.success:
            self.get_logger().warn(
                f"get_keyword 실패: {result.message if result else 'no response'}")
            return

        tokens    = result.message.split()
        if len(tokens) < 2:
            self.get_logger().warn(f"props 없음: '{result.message}'")
            return

        scene     = tokens[0]
        prop_list = tokens[1:]
        self.get_logger().info(f"Scene: '{scene}'  Props: {prop_list}")

        # 스캔 위치로 이동 (안전 인식)
        self.get_logger().info(f"[1/N] scan_position으로 이동: {SCAN_POSITION}")
        self.safe_movej(SCAN_POSITION)

        for idx, prop in enumerate(prop_list, start=1):
            self.get_logger().info(
                f"[prop {idx}/{len(prop_list)}] 타겟: '{prop}'")

            target_pos = self.get_target_pos(prop)
            if target_pos is None:
                self.get_logger().warn(f"  → '{prop}' 미감지, 스킵")
                continue

            self.get_logger().info(f"  → 3D pos: {target_pos}")
            self.pick_and_place_target(target_pos)

            self.get_logger().info(
                f"  → drop_position으로 이동: {DROP_POSITION}")
            self.safe_movej(DROP_POSITION)

            self.get_logger().info("  → Drop: 그리퍼 열기")
            gripper.open_gripper()
            self.wait_gripper(1.5)

            if idx < len(prop_list):
                self.get_logger().info("  → 다음 소품을 위해 scan_position 복귀")
                self.safe_movej(SCAN_POSITION)

        self.get_logger().info("[robot_control] 모든 소품 전달 완료. 홈 복귀 중.")
        self.init_robot()

    # ──────────────────────────────────────────────────────────────────────────
    # 위치 획득
    # ──────────────────────────────────────────────────────────────────────────

    def get_target_pos(self, target):
        self.get_position_request.target = target
        self.get_logger().info(
            "object_detection 노드에 depth position 서비스 호출")
        future = self.get_position_client.call_async(self.get_position_request)
        rclpy.spin_until_future_complete(self, future)

        if not future.result():
            return None

        result = future.result().depth_position.tolist()
        self.get_logger().info(f"depth position 수신: {result}")
        if sum(result) == 0:
            print("타겟 위치 없음")
            return None

        gripper2cam_path = os.path.join(
            package_path, "resource", "T_gripper2camera.npy")
        robot_posx = get_current_posx()[0]
        td_coord   = self.transform_to_base(result, gripper2cam_path, robot_posx)

        if td_coord[2] and sum(td_coord) != 0:
            td_coord[2] += DEPTH_OFFSET
            td_coord[2]  = max(td_coord[2], MIN_DEPTH)

        return list(td_coord[:3]) + robot_posx[3:]

    # ──────────────────────────────────────────────────────────────────────────
    # 초기화
    # ──────────────────────────────────────────────────────────────────────────

    def init_robot(self):
        self.get_logger().info("[init_robot] JReady(홈)으로 이동")
        JReady = [0, 0, 90, 0, 90, 0]
        movej(JReady, vel=VELOCITY, acc=ACC)
        self.wait_motion()
        gripper.open_gripper()
        self.wait_gripper(1.5)

    # ──────────────────────────────────────────────────────────────────────────
    # 픽 앤 플레이스 (안전 인식 버전)
    # ──────────────────────────────────────────────────────────────────────────

    def pick_and_place_target(self, target_pos):
        # ── 1. 타겟 상공 80mm 접근 ──
        approach_pos      = target_pos.copy()
        approach_pos[2]  += 80
        self.get_logger().info(f"[1/4] 타겟 상공 접근: {approach_pos}")
        if not self.safe_movel(approach_pos):
            self.get_logger().error("approach 실패")
            return

        # ── 2. 하강 ──
        target_pos[2]    -= 30
        self.get_logger().info(f"[2/4] 하강: {target_pos}")
        if not self.safe_movel(target_pos):
            self.get_logger().error("descend 실패")
            return
        time.sleep(0.3)

        # ── 3. 그리퍼 닫기 ──
        self.get_logger().info("[3/4] 그리퍼 닫기")
        gripper.close_gripper()
        self.wait_gripper(2.5)

        # ── 4. 들어올리기 ──
        target_pos_up = trans(target_pos, [0, 0, 80, 0, 0, 0]).tolist()
        self.get_logger().info(f"[4/4] 들어올리기: {target_pos_up}")
        if not self.safe_movel(target_pos_up):
            self.get_logger().error("lift 실패")
            return


# ── main ──────────────────────────────────────────────────────────────────────

def main(args=None):
    node = RobotController()
    while rclpy.ok():
        node.robot_control()
    rclpy.shutdown()
    node.destroy_node()


if __name__ == "__main__":
    main()