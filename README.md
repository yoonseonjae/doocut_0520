# Doocut Workspace (doocut_0520)

본 저장소는 로봇(Doosan Robotics), RealSense 카메라, YOLO 객체 탐지, 음성 인식(STT/Wakeup) 모듈 및 안전 모니터링 모듈이 모두 포함된 통합 ROS 2 워크스페이스입니다.

---

## 1. 깃허브 클론 후 초기 세팅 가이드 (비밀 키 및 모델 가중치 복구)

저장소 용량 및 보안(Push Protection) 정책으로 인해 크기가 큰 딥러닝 모델 가중치 파일과 보안 키(JSON, .env)가 제외(`.gitignore`)되어 있습니다. 
다른 PC에서 이 저장소를 처음 다운로드(Clone) 받은 직후에는 반쪽짜리 워크스페이스이므로, 다음 과정을 통해 파일들을 복구해야 정상 작동합니다.

1. 제외된 파일들이 백업된 `doocut_secrets_backup` 폴더 전체를 새로 클론 받은 워크스페이스(`doocut_ws`) 폴더 안으로 복사해옵니다. (USB 등으로 전달)
2. 터미널을 열고 워크스페이스로 이동한 뒤, 제공된 복구 스크립트를 실행합니다.

```bash
cd ~/doocut_ws
chmod +x doocut_secrets_backup/setup_secrets.sh
./doocut_secrets_backup/setup_secrets.sh
```

> **성공시 출력:** `✅ 모든 파일 복원이 완료되었습니다!` 라는 메시지와 함께 `src/` 하위 폴더 곳곳으로 파일이 복사된 것을 볼 수 있습니다.

3. 그 다음, 워크스페이스를 다시 빌드하고 소싱합니다.
```bash
colcon build --symlink-install
source install/setup.bash
```

---

## 2. 터미널 실행 가이드 및 정상 작동 확인

시스템을 가동하기 위해 총 6개의 터미널이 필요합니다. 각 터미널에 아래 명령어를 순서대로 실행해 주세요.

### [T1] 로봇 드라이버 + RViz (Alias: `roboton`)
- **명령어**: `roboton`
  - *(실제 명령어: `ros2 launch dsr_bringup2 dsr_bringup2_rviz.launch.py mode:=real host:=192.168.1.100 port:=12345 model:=m0609`)*
- **역할**: 두산 로봇 암 구동 및 RViz 시각화 도구 실행
- **정상 상태**: `RViz` 창이 열리며 3D 로봇 모델이 보이고, 터미널에는 로봇 컨트롤러에 연결되었다는 메시지(Connected to robot)가 주기적으로 표시되어야 합니다.

### [T2] RealSense 카메라 (Alias: `realsense`)
- **명령어**: `realsense`
  - *(실제 명령어: `ros2 launch realsense2_camera rs_align_depth_launch.py depth_module.depth_profile:=848x480x30 rgb_camera.color_profile:=1280x720x30 initial_reset:=true align_depth.enable:=true enable_rgbd:=true pointcloud.enable:=true`)*
- **역할**: 848x480 해상도의 Depth 이미지와 1280x720 해상도의 RGB 이미지를 발행
- **정상 상태**: `RealSense Node Is Up!`이라는 메시지가 표시되고 오류 없이 카메라 스트림 발행 루프가 유지되어야 합니다.

### [T3] YOLO 물체 감지 (Alias 없음)
- **명령어**: `ros2 run object_detection detection`
- **역할**: RealSense RGB 이미지를 구독하여 YOLO(best.pt)를 통해 대상 물체를 인식
- **정상 상태**: "Loaded YOLO model" 로그가 뜨고 객체를 찾을 때마다 Bounding Box와 클래스 이름이 콘솔에 표시되거나 관련 Topic 데이터가 발행됩니다.

### [T4] 로봇 제어 (Alias 없음)
- **명령어**: `ros2 run robot_control robot_control`
- **역할**: 물체 감지 좌표와 음성 명령 등을 기반으로 로봇의 Waypoint를 계산하고 움직임 제어 및 그리퍼 제어 수행
- **정상 상태**: 로봇의 상태 및 `Action Server` 대기 메시지가 뜨며, 명령이 들어올 경우 "Moving to target..." 등 행동 로그가 출력됩니다.

### [T5] 음성 키워드 인식 (Alias 없음)
- **명령어**: `ros2 run voice_processing get_keyword`
- **역할**: 사용자의 음성을 수집해 `.tflite` 모델과 `.env` API를 활용하여 텍스트로 변환하고 특정 키워드를 추출
- **정상 상태**: "Microphone listening..." 메시지가 표시되며, 사용자가 말을 할 경우 해당 문장이 콘솔에 출력되고 인식된 키워드를 발행해야 합니다.

### [T6] 안전 모니터링 (Alias 없음)
- **명령어**: `ros2 run safety_monitor safety_monitor --ros-args -p camera_index:=2`
- **역할**: YOLO 모델을 사용하여 카메라 뷰 내의 로봇과 사람 거리를 계산하고, 근접 시 경고(WARN)/정지(STOP) 신호 발행
- **정상 상태**: OpenCV 기반의 팝업 창이 열리며, 로봇(robot)과 사람(human)에 바운딩 박스가 쳐지고 거리 상태가 `CLEAR` (또는 `WARN`, `STOP`)로 표시됩니다.
