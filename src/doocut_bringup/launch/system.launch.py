from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    """
    system.launch.py  (safety_monitor 통합 버전)
    =============================================
    실행 순서:
      1. safety_monitor_node   → 웹캠 감시 + /safety_alert 퍼블리시
      2. safety_stream_server  → Flask MJPEG 스트림 (대시보드 연동)
      3. get_keyword_node      → /get_keyword 서비스
      4. object_detection_node → /get_3d_position 서비스
      5. robot_control_node    → 두 서비스 순서대로 요청 + 안전 구독

    사용법:
      ros2 launch doocut_bringup system.launch.py

    안전구역 설정:
      1. 대시보드(doocut_dashboard_safety.html) 열기
      2. Safety Monitor 패널 → "구역 그리기" 클릭
      3. 카메라 피드에서 로봇 테이블 영역을 클릭으로 꼭짓점 지정
      4. "구역 확정" 클릭 → Firebase + safety_monitor 노드에 전달
    """
    bringup_dir = get_package_share_directory('doocut_bringup')

    voice_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(bringup_dir, 'launch', 'voice.launch.py')
        )
    )

    vision_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(bringup_dir, 'launch', 'vision.launch.py')
        )
    )

    # ── 안전 모니터 노드 ──────────────────────────────────────────────────────
    safety_monitor_node = Node(
        package='safety_monitor',
        executable='safety_monitor',
        name='safety_monitor_node',
        output='screen',
        parameters=[{
            'camera_index':  0,        # USB 웹캠 인덱스 (확인: v4l2-ctl --list-devices)
            'warn_area_px':  3000,     # 이 픽셀 이상 → WARN (속도 10%)
            'stop_area_px':  8000,     # 이 픽셀 이상 → STOP (정지)
            'fps':           15,       # 처리 FPS
            'zone_file':     '/home/rokey/doocut_ws/src/safety_zone.json',
        }],
    )

    # ── Flask 스트림 서버 (대시보드 MJPEG) ───────────────────────────────────
    safety_stream_node = Node(
        package='safety_monitor',
        executable='safety_stream_server',
        name='safety_stream_server',
        output='screen',
    )

    # ── 로봇 컨트롤 노드 ──────────────────────────────────────────────────────
    robot_node = Node(
        package='robot_control',
        executable='robot_control',
        name='robot_control_node',
        output='screen',
    )

    return LaunchDescription([
        safety_monitor_node,   # 먼저 시작 (로봇 움직이기 전 감시 시작)
        safety_stream_node,    # 스트림 서버
        voice_launch,
        vision_launch,
        robot_node,
    ])