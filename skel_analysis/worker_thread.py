"""
worker_thread.py - 분석 파이프라인 QThread 워커
================================================

[전체 시스템에서의 역할]
이 모듈은 GUI(PyQt6) 이벤트 루프와 실시간 골격 분석 파이프라인(main.main()) 사이의
브리지(bridge) 역할을 담당합니다. Qt의 메인 스레드가 UI 렌더링에 집중할 수 있도록,
무거운 분석 작업을 별도의 QThread에서 실행하고, 결과를 Qt 시그널/슬롯 메커니즘으로
GUI에 안전하게 전달합니다.

[아키텍처 설명]
  ┌─────────────────────────────────┐
  │  GUI 메인 스레드 (PyQt6 이벤트 루프)  │
  │  - drain() 타이머로 주기적 호출       │
  │  - frame_ready / data_ready 수신    │
  └──────────────┬──────────────────┘
                 │  Qt 시그널 (스레드 안전)
  ┌──────────────▼──────────────────┐
  │  AnalysisWorker (QThread)        │
  │  - main.main() 실행              │
  │  - _frame_q / _data_q 를 드레인  │
  │  - 제어 이벤트(stop/record/snap) │
  └──────────────────────────────────┘

[주요 클래스/함수]
  - AnalysisWorker  : main.main()을 백그라운드에서 실행하는 QThread 워커 클래스
  - test_cameras()  : OAK-D 카메라 연결 여부를 확인하는 유틸리티 함수

[입력]
  - cli_args       : argparse.Namespace 또는 유사 객체 (카메라 ID, 해상도, 모드 등)
  - 외부 제어 메서드 호출 (request_stop / request_record_toggle / request_snapshot)

[출력]
  - frame_ready 시그널  : 렌더링 완료된 HUD 프레임 (numpy ndarray, BGR 컬러 포맷)
  - data_ready 시그널   : 분석 결과 딕셔너리 (관절 좌표, 자세 점수 등)
  - error_occurred 시그널: 파이프라인 실행 중 발생한 예외 메시지 문자열
  - finished_ok 시그널  : 파이프라인이 정상 종료되었음을 GUI에 알리는 신호
"""

import queue
import threading

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal


class AnalysisWorker(QThread):
    """
    main.main() 을 백그라운드 스레드에서 실행하는 Qt 워커.

    [클래스 역할]
    PyQt6의 QThread를 상속하여 골격 분석 파이프라인(main.main())을 GUI 스레드와
    분리된 별도 스레드에서 실행합니다. 파이프라인이 생성한 프레임과 분석 데이터를
    내부 큐(Queue)에 쌓고, GUI 타이머에 의해 주기적으로 호출되는 drain() 메서드가
    이를 꺼내어 Qt 시그널로 GUI에 전달합니다.

    Signals
    -------
    frame_ready(np.ndarray)   : 렌더링된 HUD 캔버스 (BGR 컬러 포맷의 numpy 배열)
    data_ready(dict)          : 분석 데이터 딕셔너리 (관절 위치, 자세 분류 등 포함)
    error_occurred(str)       : 파이프라인 실행 중 발생한 예외의 문자열 메시지
    finished_ok()             : 파이프라인이 예외 없이 정상 종료되었을 때 발행

    Attributes
    ----------
    cli_args : argparse.Namespace
        파이프라인 실행에 필요한 CLI 인자 모음 (카메라 설정, 모드, 경로 등)
    _frame_q : queue.Queue
        파이프라인 → GUI 방향의 프레임 전달용 내부 큐 (최대 3개 버퍼)
    _data_q : queue.Queue
        파이프라인 → GUI 방향의 분석 데이터 전달용 내부 큐 (최대 3개 버퍼)
    _stop_ev : threading.Event
        파이프라인에 종료를 요청하는 이벤트 플래그
    _record_ev : threading.Event
        파이프라인에 녹화 시작/중지 토글을 요청하는 이벤트 플래그
    _snapshot_ev : threading.Event
        파이프라인에 스냅샷 저장을 요청하는 이벤트 플래그

    사용 예시
    ---------
    >>> worker = AnalysisWorker(cli_args=args)
    >>> worker.frame_ready.connect(display_widget.update_frame)
    >>> worker.data_ready.connect(dashboard.update_data)
    >>> worker.start()                 # QThread.start() → run() 호출
    >>> # 나중에 종료할 때:
    >>> worker.request_stop()
    >>> worker.wait()                  # 스레드 종료 대기
    """

    # Qt 시그널 정의: 각 시그널은 스레드 경계를 넘어 안전하게 데이터를 전달함
    frame_ready    = pyqtSignal(object)   # np.ndarray (HUD가 그려진 BGR 프레임)
    data_ready     = pyqtSignal(dict)     # 분석 결과 딕셔너리
    error_occurred = pyqtSignal(str)      # 예외 발생 시 오류 메시지 문자열
    finished_ok    = pyqtSignal()         # 정상 종료 알림 (인자 없음)

    def __init__(self, cli_args, parent=None):
        """
        AnalysisWorker 초기화.

        Parameters
        ----------
        cli_args : argparse.Namespace 또는 유사 객체
            파이프라인(main.main())에 전달할 CLI 인자.
            카메라 인덱스, 해상도, 실행 모드, 저장 경로 등을 포함합니다.
        parent : QObject, optional
            Qt 부모 객체. None이면 최상위 객체로 생성됩니다.

        처리 흐름
        ---------
        1. QThread 부모 클래스 초기화
        2. CLI 인자를 인스턴스 속성으로 저장
        3. 프레임/데이터 전달용 큐 생성 (maxsize=3: 최신 3프레임만 버퍼링)
        4. 파이프라인 제어용 threading.Event 3개 생성
        """
        super().__init__(parent)
        self.cli_args = cli_args

        # maxsize=3: 큐가 가득 차면 오래된 프레임이 자동으로 제거되어
        # GUI가 처리 속도를 따라가지 못할 때 메모리 무한 증가를 방지함
        self._frame_q    = queue.Queue(maxsize=3)
        self._data_q     = queue.Queue(maxsize=3)

        # 스레드 간 신호 전달용 이벤트: set()으로 신호를 보내고, 파이프라인 내부에서
        # is_set() / wait()으로 확인 후 clear()로 초기화하는 패턴으로 사용됨
        self._stop_ev    = threading.Event()    # 파이프라인 종료 요청
        self._record_ev  = threading.Event()    # 녹화 토글 요청
        self._snapshot_ev = threading.Event()   # 스냅샷 저장 요청

    # ------------------------------------------------------------------ #
    # QThread.run
    # ------------------------------------------------------------------ #
    def run(self):
        """
        QThread의 진입점: 분석 파이프라인을 실행합니다.

        QThread.start()가 호출될 때 Qt 런타임에 의해 별도 스레드에서 자동으로
        실행되는 메서드입니다. main.main()을 headless 모드로 실행하여 GUI 없이
        카메라 캡처 및 골격 분석을 수행하도록 합니다.

        Parameters
        ----------
        없음 (인스턴스 속성 self.cli_args 및 내부 큐/이벤트 사용)

        Returns
        -------
        없음 (결과는 Qt 시그널로 발행)

        처리 흐름
        ---------
        1. main 모듈을 런타임에 동적으로 임포트 (순환 임포트 방지)
        2. main.main()을 headless=True로 호출하여 파이프라인 시작
           - frame_queue, data_queue: 결과물 전달 통로
           - stop_event, record_event, snapshot_event: 외부 제어 통로
        3. 예외 발생 시 error_occurred 시그널로 GUI에 오류 메시지 전달
        4. 정상/비정상 여부와 무관하게 finished_ok 시그널 발행 (finally 블록)
        """
        try:
            # main 모듈을 런타임에 임포트: 파일 최상단에서 임포트하면
            # 순환 참조(circular import) 문제가 발생할 수 있으므로 지연 임포트(lazy import) 사용
            import main as _main
            _main.main(
                frame_queue    = self._frame_q,     # 프레임 전달 큐
                data_queue     = self._data_q,      # 데이터 전달 큐
                stop_event     = self._stop_ev,     # 종료 요청 이벤트
                record_event   = self._record_ev,   # 녹화 토글 이벤트
                snapshot_event = self._snapshot_ev, # 스냅샷 이벤트
                cli_args       = self.cli_args,     # 실행 옵션 인자
                headless       = True,              # GUI 없이 실행 (Qt가 화면 담당)
            )
        except Exception as exc:
            # 파이프라인 실행 중 발생한 모든 예외를 문자열로 변환하여 GUI에 전달
            # GUI 스레드에서 오류 대화상자 등으로 사용자에게 알릴 수 있음
            self.error_occurred.emit(str(exc))
        finally:
            # 정상 종료든 오류 종료든 항상 finished_ok를 발행하여
            # GUI가 워커 종료 후 필요한 정리 작업(버튼 활성화 등)을 수행할 수 있게 함
            self.finished_ok.emit()

    # ------------------------------------------------------------------ #
    # 외부 제어
    # ------------------------------------------------------------------ #
    def request_stop(self):
        """
        분석 파이프라인에 종료를 요청합니다.

        threading.Event를 set 상태로 전환하여 파이프라인 루프가 다음
        이벤트 확인 시점에 종료 조건을 감지하도록 합니다.

        Parameters
        ----------
        없음

        Returns
        -------
        없음

        처리 흐름
        ---------
        1. _stop_ev.set() 호출 → 이벤트 플래그를 True로 설정
        2. 파이프라인 내부 루프가 _stop_ev.is_set()을 확인하여 루프 탈출
        """
        self._stop_ev.set()

    def request_record_toggle(self):
        """
        분석 파이프라인에 녹화 시작/중지 토글을 요청합니다.

        이벤트를 set 상태로 전환하면 파이프라인이 이를 감지하고
        현재 녹화 상태를 반전(시작 중이면 중지, 중지 중이면 시작)합니다.

        Parameters
        ----------
        없음

        Returns
        -------
        없음

        처리 흐름
        ---------
        1. _record_ev.set() 호출 → 녹화 토글 신호 전송
        2. 파이프라인이 신호를 처리한 후 _record_ev.clear()로 초기화
        """
        self._record_ev.set()

    def request_snapshot(self):
        """
        분석 파이프라인에 현재 프레임의 스냅샷 저장을 요청합니다.

        이벤트를 set 상태로 전환하면 파이프라인이 다음 프레임 처리 시
        현재 프레임을 이미지 파일로 디스크에 저장합니다.

        Parameters
        ----------
        없음

        Returns
        -------
        없음

        처리 흐름
        ---------
        1. _snapshot_ev.set() 호출 → 스냅샷 저장 신호 전송
        2. 파이프라인이 신호를 처리하고 이미지를 저장한 후 _snapshot_ev.clear()
        """
        self._snapshot_ev.set()

    # ------------------------------------------------------------------ #
    # 큐 드레인 (GUI 타이머에서 호출)
    # ------------------------------------------------------------------ #
    def drain(self):
        """
        내부 큐를 모두 비우고 각 항목에 대해 Qt 시그널을 발행합니다.

        GUI 메인 스레드의 QTimer에 의해 주기적으로 호출됩니다 (예: 30ms 간격).
        non-blocking 방식(get_nowait)으로 큐를 소진하여 GUI 스레드를 블로킹하지 않습니다.

        Parameters
        ----------
        없음

        Returns
        -------
        없음 (결과는 frame_ready / data_ready 시그널로 발행)

        처리 흐름
        ---------
        1. _frame_q가 빌 때까지 반복:
           a. get_nowait()으로 프레임 꺼내기 (큐가 비면 Empty 예외 → 루프 탈출)
           b. frame_ready 시그널로 프레임 발행 → GUI 위젯이 화면에 렌더링
        2. _data_q가 빌 때까지 반복:
           a. get_nowait()으로 데이터 딕셔너리 꺼내기 (큐가 비면 Empty 예외 → 루프 탈출)
           b. data_ready 시그널로 데이터 발행 → 대시보드 위젯이 수치 업데이트
        """
        # 프레임 큐 드레인: get_nowait()은 큐가 비어 있으면 즉시 queue.Empty를 발생시켜
        # 블로킹 없이 루프를 종료하므로 GUI 스레드가 멈추지 않음
        while True:
            try:
                frame = self._frame_q.get_nowait()
                self.frame_ready.emit(frame)
            except queue.Empty:
                break
        # 데이터 큐 드레인: 프레임과 동일한 패턴으로 분석 데이터를 GUI로 전달
        while True:
            try:
                data = self._data_q.get_nowait()
                self.data_ready.emit(data)
            except queue.Empty:
                break


def test_cameras() -> tuple[int, list[str]]:
    """
    OAK-D 카메라의 연결 상태를 확인합니다.

    애플리케이션 시작 시 OAK-D 디바이스가 시스템에 연결되어 있는지,
    그리고 몇 대가 연결되어 있는지를 확인하기 위해 사용됩니다.
    depthai 라이브러리가 설치되어 있지 않거나 카메라 검색 중 오류가 발생하면
    count=-1을 반환하여 호출자가 적절히 처리할 수 있도록 합니다.

    Parameters
    ----------
    없음

    Returns
    -------
    tuple[int, list[str]]
        (count, device_ids) 형태의 튜플:
        - count  : 발견된 OAK-D 디바이스 수. count < 0 이면 depthai 임포트 실패.
        - device_ids : 각 디바이스의 고유 ID 문자열 목록.
                       임포트 실패 시 오류 메시지 문자열 하나를 담은 리스트.

    처리 흐름
    ---------
    1. depthai 모듈을 동적으로 임포트
    2. dai.Device.getAllAvailableDevices()로 연결된 모든 OAK-D 장치 검색
    3. 각 장치의 deviceId를 리스트로 수집
    4. (장치 수, ID 목록) 튜플 반환
    5. 예외 발생 시 (-1, [오류 메시지]) 반환

    사용 예시
    ---------
    >>> count, ids = test_cameras()
    >>> if count < 0:
    ...     print(f"depthai 오류: {ids[0]}")
    >>> elif count == 0:
    ...     print("연결된 OAK-D 카메라가 없습니다.")
    >>> else:
    ...     print(f"{count}대의 카메라 발견: {ids}")
    """
    try:
        # depthai는 선택적 의존성이므로 함수 호출 시점에 임포트하여
        # 설치되지 않은 환경에서도 모듈 자체는 로드될 수 있게 함
        import depthai as dai
        devices = dai.Device.getAllAvailableDevices()
        # 각 디바이스 객체에서 고유 식별자(deviceId)만 추출하여 리스트 생성
        ids = [d.deviceId for d in devices]
        return len(ids), ids
    except Exception as exc:
        # depthai 미설치, 드라이버 오류, USB 권한 문제 등 모든 예외를
        # count=-1과 오류 메시지로 통합하여 반환
        return -1, [str(exc)]
