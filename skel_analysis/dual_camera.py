"""
dual_camera.py - OAK-D 듀얼 카메라 동시 관리 모듈
===================================================

[전체 시스템에서의 역할]
이 모듈은 골격 감지 시스템(pro1)에서 OAK-D 카메라 2대를 동시에 초기화하고,
프레임을 공급하는 하드웨어 추상화 계층(Hardware Abstraction Layer)을 담당합니다.
상위 계층(분석 모듈, 메인 루프)은 이 클래스를 통해 카메라 종류나 연결 수에
관계없이 일관된 인터페이스로 프레임을 수신할 수 있습니다.

[모듈 구성]
    - _create_pipeline_for_device(device) : 단일 OAK-D 디바이스에 대한 파이프라인 생성 헬퍼 함수
    - DualCameraManager                   : 1~2대 OAK-D 카메라를 관리하는 핵심 클래스

[입력]
    - USB로 연결된 OAK-D 시리즈 카메라 (OAK-D-LITE, OAK-D 등)
    - config.py 에서 해상도(OAKD_RESOLUTION_W, OAKD_RESOLUTION_H) 및 FPS(OAKD_FPS) 설정 값

[출력]
    - get_frames() 호출 시 각 카메라에서 BGR 포맷의 NumPy 배열(프레임) 반환
    - 카메라가 준비되지 않은 경우 해당 슬롯은 None 반환

[주요 설계 원칙]
    - test_two_cameras.py의 검증된 패턴을 기반으로 클래스화
    - 2대 연결 실패 시 자동으로 단일 카메라 모드로 graceful degradation
    - tryGet() 기반 비차단(non-blocking) 프레임 획득으로 메인 루프 블로킹 방지

사용 예시:
    cam = DualCameraManager()
    cam.start()
    while running:
        frames = cam.get_frames()  # [frame1, frame2] 또는 [frame1]
    cam.stop()
"""

import depthai as dai
import cv2
import numpy as np
from typing import List, Optional, Tuple

# config.py에서 카메라 해상도 및 FPS 설정 값을 가져옴
# 이 값들은 모든 카메라에 동일하게 적용되어 출력 프레임 크기를 통일함
from config import OAKD_RESOLUTION_W, OAKD_RESOLUTION_H, OAKD_FPS


def _create_pipeline_for_device(device):
    """
    특정 OAK-D 디바이스에 연결된 depthai 파이프라인을 생성하고 시작하는 헬퍼 함수.

    depthai 3.x API 기준으로 작성되었으며, Camera 노드를 생성하고
    설정된 해상도·포맷으로 출력 큐를 구성합니다.
    DualCameraManager.start() 내부에서 각 디바이스마다 호출됩니다.

    Parameters
    ----------
    device : dai.Device
        이미 연결(open)된 OAK-D 디바이스 인스턴스.
        dai.Device(info) 로 생성된 객체를 전달해야 합니다.

    Returns
    -------
    Tuple[dai.Pipeline, OutputQueue]
        - dai.Pipeline  : 이미 start()된 파이프라인 객체 (생명주기 관리용)
        - OutputQueue   : 프레임을 꺼낼 수 있는 출력 큐 (tryGet/get 메서드 제공)

    처리 흐름
    ---------
    1. 디바이스에 바인딩된 새 Pipeline 객체 생성
    2. Camera 노드를 파이프라인에 추가하고 build()로 센서 초기화
    3. requestOutput()으로 원하는 해상도·색상 포맷 설정
       - 해상도: config.py의 OAKD_RESOLUTION_W × OAKD_RESOLUTION_H
       - 포맷: BGR888p (OpenCV 기본 BGR 3채널)
    4. createOutputQueue()로 메인 스레드에서 프레임을 읽을 수 있는 큐 생성
    5. 파이프라인 시작(pipeline.start()) 후 파이프라인과 큐를 반환
    """
    # defaultDevice 파라미터로 이 파이프라인이 특정 디바이스에 바인딩되도록 지정
    # → 멀티 카메라 환경에서 파이프라인이 엉뚱한 디바이스에 할당되는 것을 방지
    pipeline = dai.Pipeline(defaultDevice=device)

    # Camera 노드를 파이프라인에 추가 (OAK-D의 RGB/컬러 센서를 제어하는 노드)
    cam = pipeline.create(dai.node.Camera)

    # 카메라 센서를 초기화하고 기본 설정을 적용 (해상도 변경 전 반드시 호출)
    cam.build()

    # 출력 스트림을 요청: 해상도와 색상 포맷을 지정
    # BGR888p는 OpenCV와 동일한 BGR 3채널 포맷이므로 getCvFrame()으로 바로 사용 가능
    out = cam.requestOutput(
        (OAKD_RESOLUTION_W, OAKD_RESOLUTION_H),
        dai.ImgFrame.Type.BGR888p,
    )

    # 메인 스레드(파이썬)에서 프레임을 꺼낼 수 있는 큐 생성
    # 내부적으로 링 버퍼 방식으로 최신 프레임을 유지함
    q = out.createOutputQueue()

    # 파이프라인 실행 시작 → 이 시점부터 카메라가 프레임을 생성하기 시작함
    pipeline.start()
    return pipeline, q


class DualCameraManager:
    """
    OAK-D 듀얼 카메라 매니저.

    2대의 OAK-D 카메라를 동시에 관리하며, 프레임을 동기적으로 제공합니다.
    1대만 연결된 경우 자동으로 단일 카메라 모드로 전환됩니다.

    [설계 의도]
    상위 계층(골격 분석, 메인 루프 등)이 카메라 수나 모델에 무관하게
    동일한 인터페이스로 프레임을 수신할 수 있도록 추상화합니다.
    내부적으로 각 카메라마다 독립적인 파이프라인과 큐를 관리합니다.

    Attributes
    ----------
    num_cameras : int
        현재 활성화된 카메라 수 (1 또는 2). start() 호출 후 유효.
    is_dual : bool
        듀얼 카메라 모드 여부. 2대가 정상 연결된 경우에만 True.
    _force_single : bool
        강제 단일 카메라 모드 플래그 (디버깅 목적).
    _devices : List[dai.Device]
        연결된 OAK-D 디바이스 인스턴스 목록.
    _pipelines : List[dai.Pipeline]
        각 디바이스에 대응하는 실행 중인 파이프라인 목록.
    _queues : list
        각 파이프라인에서 프레임을 꺼내는 출력 큐 목록.
    _device_names : List[str]
        디스플레이용 카메라 이름 목록 (예: 'Cam1(OAK-D-LITE)').
    _running : bool
        카메라 스트리밍 활성 상태 플래그.
    _frame_index : int
        get_frames() 호출 누적 횟수 (0부터 시작). 프레임 타임스탬프 대용으로 사용 가능.

    사용 예시
    ---------
    >>> manager = DualCameraManager()
    >>> n = manager.start()          # 카메라 연결 (n=1 또는 2)
    >>> frames, idx = manager.get_frames()  # 프레임 획득
    >>> manager.stop()               # 자원 해제
    """

    def __init__(self, force_single=False):
        """
        DualCameraManager 초기화. 실제 카메라 연결은 start()에서 수행됩니다.

        Parameters
        ----------
        force_single : bool, optional
            True이면 2대가 연결되어 있어도 1대만 사용합니다 (기본값: False).
            단일 카메라 동작 테스트나 USB 대역폭 절약이 필요할 때 유용합니다.
        """
        # 강제 단일 모드 여부 저장 (start()에서 참조)
        self._force_single = force_single

        # 연결된 dai.Device 인스턴스 목록 (최대 2개)
        self._devices: List[dai.Device] = []

        # 각 디바이스에 대응하는 dai.Pipeline 목록
        self._pipelines: List[dai.Pipeline] = []

        # 각 파이프라인의 프레임 출력 큐 목록
        self._queues = []

        # UI·로그 출력용 카메라 이름 목록
        self._device_names: List[str] = []

        # 현재 스트리밍 중인지 여부
        self._running = False

        # get_frames() 누적 호출 횟수 → 간단한 타임스탬프 또는 동기화 기준으로 활용 가능
        self._frame_index: int = 0  # 전체 누적 프레임 인덱스

    @property
    def num_cameras(self) -> int:
        """활성화된 카메라 수. start() 성공 후 1 또는 2를 반환합니다."""
        return len(self._devices)

    @property
    def is_dual(self) -> bool:
        """듀얼 카메라 모드 여부. 정확히 2대가 연결된 경우에만 True를 반환합니다."""
        return len(self._devices) == 2

    def start(self) -> int:
        """
        카메라 연결 및 스트리밍 시작.

        연결된 OAK-D 디바이스를 모두 탐색하고, 최대 2대까지 파이프라인을
        생성하여 연결합니다. 1대만 발견되면 단일 모드로 자동 전환합니다.

        Returns
        -------
        int
            연결된 카메라 수 (0이면 실패). 호출측에서 반환값을 확인해
            단일/듀얼 모드를 구분할 수 있습니다.

        Raises
        ------
        RuntimeError
            OAK-D 카메라가 하나도 감지되지 않은 경우.
            USB 연결 상태 또는 드라이버를 확인하세요.
        RuntimeError
            카메라가 감지되었으나 모든 연결 시도가 실패한 경우.

        처리 흐름
        ---------
        1. getAllAvailableDevices()로 시스템에 연결된 OAK-D 목록 조회
        2. 감지 결과가 0개이면 RuntimeError 발생
        3. force_single 플래그와 감지 수를 고려하여 최대 연결 대수(max_cameras) 결정
        4. 각 디바이스에 대해 dai.Device() 연결 → 파이프라인 생성 → 큐 등록
        5. 연결 성공한 디바이스가 0개이면 RuntimeError 발생
        6. 최종 모드(단일/듀얼) 출력 후 _running = True 설정
        """
        # 현재 USB에 연결된 OAK-D 계열 디바이스 전체 목록을 조회
        device_infos = dai.Device.getAllAvailableDevices()
        print(f"[DualCamera] 감지된 OAK-D 카메라: {len(device_infos)}대")

        # 감지된 카메라가 없으면 이후 진행 불가 → 즉시 예외 발생
        if len(device_infos) == 0:
            raise RuntimeError("OAK-D 카메라가 감지되지 않았습니다. USB 연결을 확인하세요.")

        # force_single=True이면 감지 대수와 무관하게 최대 1대만 연결
        # 그 외에는 감지 대수와 최대 지원 대수(2) 중 작은 값으로 제한
        max_cameras = 1 if self._force_single else min(len(device_infos), 2)

        for i in range(max_cameras):
            info = device_infos[i]
            try:
                print(f"  카메라 {i + 1} 연결 중... (deviceId: {info.deviceId})")

                # 디바이스 정보를 이용해 실제 USB 연결 수립
                device = dai.Device(info)

                # USB 연결 속도 조회 (USB2: ~400MB/s, USB3: ~2GB/s)
                # 해상도가 높을수록 USB3 이상을 권장
                usb_speed = device.getUsbSpeed().name

                # 디바이스 모델명 조회 (예: "OAK-D-LITE", "OAK-D" 등)
                dev_name = device.getDeviceName()

                # 헬퍼 함수를 통해 파이프라인 생성 및 스트리밍 시작
                pipeline, queue = _create_pipeline_for_device(device)
                print(f"  카메라 {i + 1} 연결 완료 - USB: {usb_speed}, 모델: {dev_name}")

                # 연결 성공한 리소스들을 내부 목록에 추가
                self._devices.append(device)
                self._pipelines.append(pipeline)
                self._queues.append(queue)

                # 표시용 이름: 인덱스 + 모델명 조합 (예: "Cam1(OAK-D-LITE)")
                self._device_names.append(f"Cam{i + 1}({dev_name})")

            except Exception as e:
                # 개별 카메라 연결 실패는 경고로 처리 → 나머지 카메라 연결 계속 시도
                print(f"  [WARN] 카메라 {i + 1} 연결 실패: {e}")

        # 모든 연결 시도 후에도 성공한 디바이스가 없으면 시스템 동작 불가
        if len(self._devices) == 0:
            raise RuntimeError("카메라 연결에 실패했습니다.")

        # 최종 동작 모드를 결정하여 로그 출력
        mode = "듀얼" if self.is_dual else "단일"
        print(f"\n[DualCamera] {mode} 카메라 모드 ({self.num_cameras}대 활성)")
        self._running = True
        return self.num_cameras

    def get_frames(self) -> Tuple[List[Optional[np.ndarray]], int]:
        """
        모든 카메라에서 최신 프레임을 비차단(non-blocking) 방식으로 획득.

        tryGet()을 사용하므로 프레임이 아직 준비되지 않으면 None을 반환합니다.
        호출측에서 None 체크를 해야 합니다.

        [비차단 방식을 선택한 이유]
        get()을 사용하면 새 프레임이 올 때까지 블로킹되어 메인 루프 속도가
        카메라 FPS에 종속됩니다. tryGet()을 사용하면 프레임이 없을 때 즉시
        None을 반환하므로 메인 루프가 다른 작업(예: 골격 분석)을 수행하는 동안
        블로킹되지 않습니다.

        Returns
        -------
        Tuple[List[Optional[np.ndarray]], int]
            - List[Optional[np.ndarray]] : 각 카메라의 BGR 프레임(H×W×3 배열) 또는 None.
              인덱스 0 = 카메라 1, 인덱스 1 = 카메라 2 (듀얼 모드 시).
            - int : 이 메서드의 누적 호출 횟수 (1부터 시작, 매 호출마다 +1).
              예: ([frame1_or_None, frame2_or_None], 42)

        처리 흐름
        ---------
        1. 각 큐에 대해 tryGet() 호출 → 프레임 패킷 획득 시도
        2. 패킷이 있으면 getCvFrame()으로 NumPy BGR 배열로 변환하여 추가
        3. 패킷이 없으면 None을 해당 슬롯에 추가
        4. _frame_index 증가 후 프레임 목록과 인덱스 반환
        """
        frames = []
        for queue in self._queues:
            # tryGet(): 새 프레임이 없으면 블로킹하지 않고 None 즉시 반환
            # get() 대신 tryGet()을 사용하여 메인 루프 블로킹을 방지
            packet = queue.tryGet()
            if packet is not None:
                # getCvFrame(): depthai ImgFrame을 OpenCV 호환 NumPy BGR 배열로 변환
                frames.append(packet.getCvFrame())
            else:
                # 해당 카메라에서 아직 새 프레임이 준비되지 않은 경우
                # 호출측에서 None 여부를 확인 후 이전 프레임을 재사용하거나 스킵 처리
                frames.append(None)

        # 매 호출마다 인덱스 증가 → 상위 계층에서 프레임 번호 기반 로직(예: N번째마다 처리)에 활용 가능
        self._frame_index += 1
        return frames, self._frame_index

    def get_camera_info(self) -> List[str]:
        """
        연결된 카메라의 이름 목록을 반환하는 조회 메서드.

        UI 레이블, 로그 출력, 디버그 목적으로 사용됩니다.
        start() 호출 전에는 빈 리스트를 반환합니다.

        Returns
        -------
        List[str]
            카메라 이름 리스트 (예: ['Cam1(OAK-D-LITE)', 'Cam2(OAK-D)']).
            단일 모드에서는 원소가 1개인 리스트 반환.
        """
        # 내부 목록의 복사본을 반환하여 외부에서 원본 수정되는 것을 방지
        return list(self._device_names)

    def stop(self):
        """
        모든 카메라 연결을 안전하게 종료합니다.

        각 파이프라인에 stop()을 호출하여 카메라 스트리밍과 내부 처리 스레드를
        중지하고, 관련 리소스를 해제합니다.
        개별 파이프라인 종료 중 예외가 발생해도 나머지 파이프라인의 종료를
        계속 진행합니다 (best-effort cleanup).

        처리 흐름
        ---------
        1. 모든 파이프라인에 대해 stop() 순차 호출
        2. 각 단계에서 예외 발생 시 경고 출력 후 다음 항목으로 진행
        3. 내부 리스트(devices, pipelines, queues, names) 전체 초기화
        4. _running 플래그를 False로 설정
        """
        print("[DualCamera] 카메라 종료 중...")
        for i, pipeline in enumerate(self._pipelines):
            try:
                # 파이프라인 중지: 카메라 센서 스트리밍 및 내부 처리 스레드 종료
                pipeline.stop()
                print(f"  카메라 {i + 1} 종료 완료")
            except Exception as e:
                # 일부 카메라 종료 실패 시 경고만 출력하고 나머지 카메라 종료 계속 진행
                print(f"  [WARN] 카메라 {i + 1} 종료 중 오류: {e}")

        # 내부 상태 초기화 → stop() 후 start()를 재호출하면 재연결이 가능하도록 설계
        self._devices.clear()
        self._pipelines.clear()
        self._queues.clear()
        self._device_names.clear()
        self._running = False
        print("[DualCamera] 모든 카메라 종료 완료")
