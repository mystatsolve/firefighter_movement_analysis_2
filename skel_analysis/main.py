"""
main.py - 듀얼 카메라 소방관 포즈 분석 시스템 진입점
=====================================================

[파일 역할]
    이 파일은 전체 소방관 포즈 분석 시스템의 진입점(entry point)입니다.
    OAK-D 카메라 2대(또는 단일 카메라)를 통해 실시간으로 소방관의 자세를
    추적하고, 생체역학적 부하와 부상 위험도를 계산하여 HUD 화면에 표시합니다.
    또한 분석 데이터를 CSV 파일 및 영상으로 녹화·저장합니다.

[주요 클래스 / 모듈 목록]
    - DualCameraManager  : OAK-D 카메라 2대 연결·프레임 획득 관리
    - PoseAnalyzer       : MediaPipe 기반 단일 카메라 포즈(랜드마크·각도) 추출
    - AngleFusionEngine  : 듀얼 카메라 신뢰도 가중 퓨전 + 이동 평균 스무딩
    - BiomechEngine      : 생체역학 시뮬레이션 (백그라운드 스레드 처리)
    - InjuryPredictor    : 위험도 분류 및 경고 메시지 생성
    - RealtimeDisplay    : OpenCV HUD 렌더링 및 키 이벤트 처리
    - DataExporter       : CSV·영상 내보내기, 스냅샷 저장
    - TimeSeriesLogger   : 프레임별·분석별 시계열 데이터 기록

[시스템 파이프라인]
    카메라1, 카메라2 프레임 획득
    → MediaPipe 양측 포즈 감지 (카메라별 독립)
    → 듀얼 카메라 신뢰도 가중 퓨전
    → 이동 평균 스무딩
    → 생체역학 시뮬레이션 (백그라운드)
    → 위험도 분류 + HUD 표시

[입력]
    - OAK-D USB 카메라 2대 (혹은 1대: --single 플래그)
    - CLI 인자: --load (하중 kg), --task (작업 유형), --body-mass (체중 kg),
                --single (단일 카메라), --record (즉시 녹화 시작)
    - 외부 제어 이벤트(headless 모드): stop_event, record_event, snapshot_event

[출력]
    - OpenCV HUD 실시간 화면 (혹은 headless frame_queue / data_queue)
    - output/ 디렉터리: recording_*.mp4 (HUD 영상), joint_angles_*.csv,
                         analysis_*.csv, recording_joints_*.csv,
                         full_timeseries_*.csv, muscle_*.csv, report_*.txt

실행 방법:
    python main.py                          # 기본 실행 (듀얼 카메라)
    python main.py --single                 # 단일 카메라 모드
    python main.py --load 20 --task lift    # 20kg 들기 작업
    python main.py --body-mass 80           # 체중 80kg
    python main.py --record                 # 시작 시 바로 녹화

키 조작:
    q / ESC : 종료
    r       : 녹화 시작/중지 (CSV + 차트 자동 저장)
    s       : 스냅샷 (현재 분석 보고서 저장)
    SPACE   : 일시정지/재개
"""

import argparse
import os
import queue as _queue_mod
import signal
import sys
import time
import cv2
from datetime import datetime

# 전역 설정값 임포트 — 하드코딩 대신 config.py 집중 관리
from config import (
    DEFAULT_BODY_MASS_KG, DEFAULT_LOAD_KG, DEFAULT_TASK_TYPE,
    ANALYSIS_INTERVAL, OAKD_FPS,
)
# 시스템 주요 모듈 임포트
from dual_camera import DualCameraManager
from pose_analyzer import PoseAnalyzer
from angle_fusion import AngleFusionEngine
from biomech_engine import BiomechEngine
from injury_predictor import InjuryPredictor
from realtime_display import RealtimeDisplay
from data_export import DataExporter, TimeSeriesLogger


def _start_video_writer(display, output_dir='output'):
    """
    HUD 캔버스 녹화용 VideoWriter를 생성하고 (writer, path) 튜플을 반환합니다.

    녹화 파일명은 시작 시각(타임스탬프)을 포함하여 자동 생성되며,
    컨테이너 포맷은 MP4(mp4v 코덱)를 사용합니다.
    VideoWriter 초기화에 실패하면 (None, None)을 반환하여
    호출부에서 안전하게 처리할 수 있도록 합니다.

    Parameters
    ----------
    display : RealtimeDisplay
        canvas_size(너비, 높이) 정보를 제공하는 디스플레이 객체.
    output_dir : str, optional
        녹화 파일을 저장할 디렉터리 (기본값: 'output').

    Returns
    -------
    writer : cv2.VideoWriter | None
        성공 시 VideoWriter 인스턴스, 실패 시 None.
    path : str | None
        성공 시 저장 경로 문자열, 실패 시 None.

    처리 흐름
    ---------
    1. output_dir 디렉터리가 없으면 자동 생성 (exist_ok=True).
    2. 현재 시각 기반 타임스탬프로 파일명 생성 (충돌 방지).
    3. display.canvas_size로 HUD 해상도(w, h) 조회.
    4. mp4v 코덱 + OAKD_FPS + (w, h) 로 VideoWriter 초기화.
    5. isOpened() 확인 → 실패 시 경고 출력 후 (None, None) 반환.
    6. 성공 시 (writer, path) 반환 및 로그 출력.
    """
    # output 디렉터리가 없으면 자동으로 만들어 저장 경로 보장
    os.makedirs(output_dir, exist_ok=True)
    # 파일명 충돌 방지를 위해 초(second) 단위 타임스탬프 사용
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = os.path.join(output_dir, f'recording_{ts}.mp4')
    # HUD 캔버스 크기를 그대로 영상 해상도로 사용 (픽셀 손실 없음)
    w, h = display.canvas_size
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(path, fourcc, float(OAKD_FPS), (w, h))
    # VideoWriter.isOpened()로 코덱·경로 오류를 사전에 감지
    if not writer.isOpened():
        print(f"[Video] VideoWriter 초기화 실패: {path}")
        return None, None
    print(f"[Video] 영상 녹화 시작: {path} ({w}x{h} @ {OAKD_FPS}fps)")
    return writer, path


def _sigterm_handler(signum, frame):
    """
    SIGTERM 시그널을 KeyboardInterrupt 예외로 변환합니다.

    컨테이너(Docker 등) 또는 OS가 프로세스를 종료할 때 보내는
    SIGTERM을 KeyboardInterrupt로 바꾸어, main()의 finally 블록이
    반드시 실행되도록(리소스 정리 보장) 합니다.

    Parameters
    ----------
    signum : int
        수신한 시그널 번호 (signal.SIGTERM == 15).
    frame : frame object
        시그널 수신 시점의 스택 프레임 (미사용).

    처리 흐름
    ---------
    1. SIGTERM 수신 → 이 핸들러 호출.
    2. KeyboardInterrupt를 발생시켜 main() except 블록으로 분기.
    3. finally 블록에서 카메라·엔진·디스플레이 자원 해제.
    """
    # SIGTERM을 KeyboardInterrupt로 변환하여 finally 정리 루틴을 통일
    raise KeyboardInterrupt


def parse_args():
    """
    커맨드라인 인자를 파싱하여 Namespace 객체를 반환합니다.

    argparse를 통해 체중, 하중, 작업 유형, 카메라 모드, 녹화 시작 여부 등
    시스템 동작에 필요한 모든 파라미터를 CLI에서 주입받을 수 있도록 합니다.

    Returns
    -------
    argparse.Namespace
        파싱된 인자 객체. 주요 속성:
        - load      (float) : 외부 하중 (kg)
        - task      (str)   : 작업 유형 ('none'|'lift'|'pull'|'carry'|'push')
        - body_mass (float) : 체중 (kg)
        - single    (bool)  : 단일 카메라 강제 여부
        - record    (bool)  : 시작 즉시 녹화 여부

    처리 흐름
    ---------
    1. ArgumentParser 생성 (RawDescriptionHelpFormatter로 epilog 그대로 출력).
    2. 각 인자 추가 (기본값은 config.py 상수 참조).
    3. parse_args()로 CLI 입력 파싱 후 반환.
    """
    parser = argparse.ArgumentParser(
        description='듀얼 카메라 소방관 포즈 분석 시스템',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
예시:
  python main.py                          기본 실행 (듀얼 카메라)
  python main.py --single                 단일 카메라 모드
  python main.py --load 20 --task lift    20kg 들기 작업
  python main.py --record                 시작과 동시에 녹화

키 조작:
  q/ESC  종료  |  r 녹화  |  s 스냅샷  |  SPACE 일시정지
        """,
    )
    # 외부 하중: 소방관이 들고 있는 장비 무게 (생체역학 계산에 반영)
    parser.add_argument('--load', type=float, default=DEFAULT_LOAD_KG,
                        help=f'외부 하중 (kg, 기본: {DEFAULT_LOAD_KG})')
    # 작업 유형: lift/pull/carry/push 각각 다른 근육·관절 부하 모델 적용
    parser.add_argument('--task', type=str, default=DEFAULT_TASK_TYPE,
                        choices=['none', 'lift', 'pull', 'carry', 'push'],
                        help=f'작업 유형 (기본: {DEFAULT_TASK_TYPE})')
    # 체중: 관절 압축력·모멘트 계산 시 체절(segment) 질량 추정에 사용
    parser.add_argument('--body-mass', type=float, default=DEFAULT_BODY_MASS_KG,
                        help=f'체중 (kg, 기본: {DEFAULT_BODY_MASS_KG})')
    # 단일 카메라 모드: 카메라 1대만 사용 (퓨전 없이 단독 분석)
    parser.add_argument('--single', action='store_true',
                        help='단일 카메라 모드 강제')
    # 자동 녹화: 프로그램 시작과 동시에 CSV + 영상 녹화 시작
    parser.add_argument('--record', action='store_true',
                        help='시작과 동시에 녹화 시작')
    return parser.parse_args()


def main(frame_queue=None, data_queue=None, stop_event=None,
         record_event=None, snapshot_event=None,
         cli_args=None, headless=False):
    """
    소방관 포즈 분석 시스템의 메인 루프를 실행합니다.

    일반(GUI) 모드와 headless 모드를 모두 지원합니다.
    - GUI 모드    : cv2.imshow로 HUD를 화면에 출력하고 키보드 입력을 처리합니다.
    - Headless 모드: frame_queue/data_queue로 프레임·데이터를 외부에 전달하고,
                     stop_event/record_event/snapshot_event로 제어를 받습니다.
                     (PyQt GUI 워커 스레드 등에서 사용)

    Parameters
    ----------
    frame_queue : queue.Queue | None
        headless 모드에서 렌더링된 HUD 캔버스(numpy 배열)를 전달할 큐.
        None이면 큐 전송을 건너뜁니다.
    data_queue : queue.Queue | None
        headless 모드에서 분석 데이터(dict)를 전달할 큐.
        None이면 큐 전송을 건너뜁니다.
    stop_event : threading.Event | None
        set()되면 메인 루프를 종료합니다.
    record_event : threading.Event | None
        set()되면 녹화 토글을 트리거합니다 (set 후 자동 clear).
    snapshot_event : threading.Event | None
        set()되면 스냅샷 저장을 트리거합니다 (set 후 자동 clear).
    cli_args : argparse.Namespace | None
        None이면 sys.argv를 파싱합니다. GUI 런처에서 직접 인자를 주입할 때 사용.
    headless : bool
        True이면 cv2.imshow를 건너뛰고 큐로 데이터를 내보냅니다.

    처리 흐름
    ---------
    1. SIGTERM 핸들러 등록 (메인 스레드 전용).
    2. CLI 인자 파싱 및 시스템 파라미터 출력.
    3. 카메라·포즈 분석기·퓨전·생체역학·예측기·디스플레이·로거 순서로 초기화.
    4. --record 플래그 시 즉시 녹화 시작.
    5. 메인 루프:
       a. 일시정지 상태 → 마지막 프레임 재표시 후 키 대기.
       b. 카메라에서 프레임 획득 → 카메라별 포즈 분석.
       c. 듀얼 카메라 퓨전 → 시계열 로거 기록.
       d. 녹화 중이면 3D 랜드마크 기록 및 듀얼 가중평균 퓨전 좌표 저장.
       e. ANALYSIS_INTERVAL 프레임마다 생체역학 분석 비동기 제출.
       f. 최신 분석 결과 폴링 → 새 결과면 로거에 기록.
       g. HUD 렌더링 → 녹화 중이면 VideoWriter에 기록.
       h. GUI/headless 분기 후 키 입력 처리.
    6. 루프 종료 후 finally 블록에서 모든 리소스 해제 및 데이터 저장.
    """
    # SIGTERM 핸들러는 메인 스레드에서만 등록 가능
    # (GUI 워커 스레드에서 호출 시 등록하지 않음)
    import threading as _threading
    if _threading.current_thread() is _threading.main_thread():
        signal.signal(signal.SIGTERM, _sigterm_handler)

    # cli_args가 없으면 sys.argv를 직접 파싱 (일반 CLI 실행)
    args = cli_args if cli_args is not None else parse_args()

    print("=" * 60)
    print("  듀얼 카메라 소방관 포즈 분석 시스템")
    print("  Dual-Camera Firefighter Pose Analysis System")
    print("=" * 60)
    print(f"  체중: {args.body_mass}kg | 하중: {args.load}kg | 작업: {args.task}")
    print(f"  모드: {'단일' if args.single else '듀얼'} 카메라")
    print("=" * 60)

    # ================================================================
    # 모듈 초기화
    # 각 변수를 None으로 선언하여 finally 블록에서 None 체크로 안전하게 해제
    # ================================================================
    camera = None
    analyzers = []
    fusion = None
    engine = None
    predictor = None
    display = None
    exporter = None
    logger = None
    video_writer = None
    video_path = None

    try:
        # 1. 카메라 연결
        print("\n[1/6] 카메라 연결 중...")
        camera = DualCameraManager(force_single=args.single)
        # start()는 실제로 연결된 카메라 수를 반환 (1 또는 2)
        num_cameras = camera.start()

        # 2. 포즈 분석기 (카메라별 독립 인스턴스)
        # 각 카메라가 독립적인 MediaPipe 컨텍스트를 가져야 간섭 없이 병렬 처리 가능
        print("[2/6] MediaPipe 포즈 분석기 초기화...")
        for i in range(num_cameras):
            analyzer = PoseAnalyzer()
            analyzers.append(analyzer)
            print(f"  포즈 분석기 {i + 1} 준비 완료")

        # 3. 퓨전 엔진
        # 두 카메라의 visibility 기반 가중치로 관절 각도를 융합하고 이동 평균 적용
        print("[3/6] 각도 퓨전 엔진 초기화...")
        fusion = AngleFusionEngine()

        # 4. 생체역학 엔진
        # 백그라운드 스레드에서 척추 압축력·REBA 점수 등 무거운 연산 수행
        print("[4/6] 생체역학 엔진 초기화...")
        engine = BiomechEngine(
            load_kg=args.load,
            body_mass_kg=args.body_mass,
            task_type=args.task,
        )

        # 5. 부상 예측기
        # 생체역학 분석 결과를 바탕으로 위험 등급·경고 메시지 생성
        print("[5/6] 부상 예측기 초기화...")
        predictor = InjuryPredictor()

        # 6. 디스플레이 + 내보내기 + 시계열 로거
        # is_dual 플래그에 따라 HUD 레이아웃(카메라 패널 수) 결정
        print("[6/7] 디스플레이 초기화...")
        display = RealtimeDisplay(is_dual=camera.is_dual)
        exporter = DataExporter()

        # 7. 시계열 로거 (모든 데이터를 프레임별/분석별로 CSV 저장)
        print("[7/7] 시계열 로거 초기화...")
        logger = TimeSeriesLogger()

        print("\n" + "=" * 60)
        print("  시스템 준비 완료! 실시간 분석을 시작합니다.")
        print("  q/ESC=종료 | r=녹화 | s=스냅샷 | SPACE=일시정지")
        print("=" * 60 + "\n")

        # ================================================================
        # 메인 루프 진입 전 상태 변수 초기화
        # ================================================================
        paused = False
        frame_counter = 0
        # 감지 성공 횟수: 디텍션 성공률(%) 계산에 사용
        detection_counts = [0] * num_cameras
        # 총 처리 프레임 수: 디텍션 성공률 분모
        total_frames = [0] * num_cameras
        # 첫 imshow 이후에만 마우스 콜백을 등록 — OpenCV 창이 없으면 오류 발생
        mouse_callback_setup = False  # 첫 imshow 후 마우스 콜백 등록 플래그

        # 실제 녹화 FPS 추적 (CSV ↔ 영상 동기화용)
        # 반드시 루프 변수 선언 전에 초기화 — --record 값이 덮어쓰이지 않도록
        rec_frame_count = 0   # 현재 녹화 세션에서 실제로 기록된 프레임 수
        rec_start_mono = None # 녹화 시작 시각 (time.monotonic() 기준)

        # 녹화 자동 시작 (--record 플래그) — 루프 변수 선언 이후에 위치해야 값 보존
        if args.record:
            rec_start_mono = time.monotonic()
            rec_frame_count = 0
            fusion.start_recording()
            logger.start_recording()
            video_writer, video_path = _start_video_writer(display)
            print("[시스템] 녹화 자동 시작 (--record 플래그)")

        # 최신 유효 프레임 캐시 (프레임 드롭 대응)
        # 카메라에서 None이 반환될 때 이전 프레임을 재사용하여 HUD 공백 방지
        last_frames = [None] * num_cameras
        last_annotated = [None] * num_cameras

        while True:
            # ── 일시정지 상태 처리 ──
            # 마지막 렌더 결과를 고정 표시하고 SPACE / q / ESC 만 처리
            if paused:
                key = display.show(
                    display.render(
                        last_frames, last_annotated,
                        *fusion.get_latest(),
                        engine.get_latest_result(),
                        num_cameras=num_cameras,
                        detection_rates=[dc / max(tf, 1) for dc, tf in zip(detection_counts, total_frames)],
                        is_recording=fusion.is_recording,
                        analysis_count=engine.analysis_count,
                    )
                )
                if key == ord(' '):
                    paused = False
                    print("[시스템] 재개")
                elif key == 27 or key == ord('q'):
                    break
                continue

            # ── 프레임 획득 (frame_index 함께 반환) ──
            # frame_index는 시계열 CSV에서 프레임 번호 컬럼으로 활용
            frames, frame_index = camera.get_frames()

            # ── 카메라별 포즈 분석 ──
            # 각 카메라가 독립 PoseAnalyzer 인스턴스를 사용하므로 상태 간섭 없음
            angles_list = [None] * num_cameras
            vis_list = [None] * num_cameras

            # 3D 랜드마크 캐시 (카메라별)
            # 카메라별 원시 좌표와 visibility 점수를 보관하여 나중에 퓨전·저장에 재사용
            landmarks_list = [None] * num_cameras
            lm_vis_list    = [None] * num_cameras

            for i in range(num_cameras):
                frame = frames[i] if i < len(frames) else None
                if frame is None:
                    continue

                # 유효 프레임을 캐시에 갱신 (다음 루프 드롭 대비)
                last_frames[i] = frame
                total_frames[i] += 1

                result = analyzers[i].process_frame(frame)
                if result is not None:
                    # 5-튜플: angles, visibility, annotated, coords, vis_scores
                    # 구조분해로 각 값을 해당 리스트에 저장
                    angles_list[i], vis_list[i], last_annotated[i], \
                        landmarks_list[i], lm_vis_list[i] = result
                    detection_counts[i] += 1
                else:
                    # 감지 실패 시 원본 프레임을 그대로 annotated로 사용 (빈 화면 방지)
                    last_annotated[i] = frame.copy()

            # ── 듀얼 카메라 퓨전 ──
            # 카메라 1개일 때는 두 번째 인자를 None으로 전달 → 단일 모드 퓨전
            fused = fusion.fuse(
                angles_list[0], vis_list[0],
                angles_list[1] if num_cameras > 1 else None,
                vis_list[1] if num_cameras > 1 else None,
            )

            # ── 시계열 로거에 프레임 데이터 기록 ──
            # fused_angles: 스무딩 적용된 최종 관절 각도 dict
            # confidence  : 퓨전 신뢰도 (0~1)
            fused_angles, confidence = fusion.get_latest()
            logger.log_frame(
                fused_angles, confidence,
                angles_list[0], vis_list[0],
                angles_list[1] if num_cameras > 1 else None,
                vis_list[1] if num_cameras > 1 else None,
                frame_id=frame_index,
                is_recording=fusion.is_recording,
            )

            # ── 3D 랜드마크 기록 (녹화 중인 경우에만) ──
            # 녹화 외 구간은 저장하지 않아 파일 크기 절감
            if fusion.is_recording:
                # 카메라별 원시 좌표 저장
                for i in range(num_cameras):
                    if landmarks_list[i] is not None and lm_vis_list[i] is not None:
                        logger.log_landmarks(
                            cam_id=i,
                            coords=landmarks_list[i],
                            vis_scores=lm_vis_list[i],
                            frame_id=frame_index,
                            is_recording=True,
                        )

                # 듀얼 카메라일 때 visibility 가중평균 퓨전 좌표 추가
                # 두 카메라의 3D 좌표를 visibility 기반 가중치로 합산하여
                # 단일 카메라 사각지대(occlusion) 문제를 완화
                if (num_cameras >= 2
                        and landmarks_list[0] is not None
                        and landmarks_list[1] is not None):
                    import numpy as _np
                    _eps = 1e-6  # 분모가 0이 되는 것을 막는 작은 값 (zero-division 방지)
                    fused_coords = {}
                    fused_vis    = {}
                    # 두 카메라에 존재하는 모든 랜드마크 이름의 합집합
                    all_lm_names = set(landmarks_list[0]) | set(landmarks_list[1])
                    for lm_name in all_lm_names:
                        xyz0 = landmarks_list[0].get(lm_name)
                        xyz1 = landmarks_list[1].get(lm_name)
                        # 랜드마크가 없으면 visibility 0으로 처리 (가중치 0)
                        v0 = lm_vis_list[0].get(lm_name, 0.0) if xyz0 is not None else 0.0
                        v1 = lm_vis_list[1].get(lm_name, 0.0) if xyz1 is not None else 0.0

                        if xyz0 is not None and xyz1 is not None:
                            # w0 = v0 / (v0 + v1 + eps) → 신뢰도 비례 가중치 (카메라0)
                            # w1 = v1 / (v0 + v1 + eps) → 신뢰도 비례 가중치 (카메라1)
                            # 두 가중치의 합은 항상 1에 가까움 → 볼록 결합(convex combination)
                            w0 = v0 / (v0 + v1 + _eps)
                            w1 = v1 / (v0 + v1 + _eps)
                            # 퓨전 좌표: 신뢰도 높은 카메라 쪽으로 편향된 가중평균
                            fused_coords[lm_name] = w0 * _np.asarray(xyz0) + w1 * _np.asarray(xyz1)
                            # 퓨전 visibility: 두 카메라 평균 (공동 신뢰도 추정)
                            fused_vis[lm_name]    = (v0 + v1) / 2.0
                        elif xyz0 is not None:
                            # 카메라1만 유효 → 카메라0 좌표 그대로 사용
                            fused_coords[lm_name] = _np.asarray(xyz0)
                            fused_vis[lm_name]    = v0
                        else:
                            # 카메라0만 유효 → 카메라1 좌표 그대로 사용
                            fused_coords[lm_name] = _np.asarray(xyz1)
                            fused_vis[lm_name]    = v1

                    # 퓨전된 3D 랜드마크를 cam_id='fused'로 별도 로깅
                    logger.log_landmarks(
                        cam_id='fused',
                        coords=fused_coords,
                        vis_scores=fused_vis,
                        frame_id=frame_index,
                        is_recording=True,
                    )

            # ── 생체역학 분석 제출 (ANALYSIS_INTERVAL 프레임마다) ──
            # 매 프레임 분석하면 CPU 과부하 → ANALYSIS_INTERVAL마다 백그라운드 제출
            frame_counter += 1
            if frame_counter % ANALYSIS_INTERVAL == 0:
                # 스무딩된 윈도우 데이터를 가져와 비동기 분석 큐에 제출
                window = fusion.get_window_data()
                if window is not None:
                    engine.submit_analysis(window)

            # ── 분석 결과 폴링 ──
            # 백그라운드 스레드가 완료한 가장 최신 결과를 비차단(non-blocking) 방식으로 조회
            analysis_result = engine.get_latest_result()

            # 새 분석 결과가 도착하면 시계열 로거에 기록
            # engine.analysis_count > logger.analysis_count 조건으로 중복 저장 방지
            if analysis_result and engine.analysis_count > logger.analysis_count:
                logger.log_analysis(analysis_result)

            # ── 경고 출력 ──
            # predictor가 위험 수준의 자세를 감지하면 warnings 리스트 반환
            # HUD에서 이미 표시하므로 콘솔 스팸 없이 pass 처리
            if analysis_result:
                warnings = predictor.get_warnings(analysis_result)
                for w in warnings:
                    pass  # HUD에서 표시, 콘솔 스팸 방지

            # ── 디스플레이 렌더링 ──
            # HUD 캔버스(numpy 배열)를 생성 — 녹화·화면 표시에 모두 사용
            canvas = display.render(
                last_frames, last_annotated,
                fused_angles, confidence,
                analysis_result,
                num_cameras=num_cameras,
                detection_rates=[dc / max(tf, 1) for dc, tf in zip(detection_counts, total_frames)],
                is_recording=fusion.is_recording,
                analysis_count=engine.analysis_count,
            )

            # ── 영상 녹화: 렌더링된 HUD 캔버스를 VideoWriter에 기록 ──
            # 분석 오버레이가 포함된 최종 화면을 그대로 녹화 (후처리 필요 없음)
            if fusion.is_recording and video_writer is not None:
                video_writer.write(canvas)
                rec_frame_count += 1

            # ── GUI 모드 / Headless 모드 분기 ──
            if headless:
                # Headless: 렌더링된 프레임을 GUI 큐에 전송 (put_nowait → 큐 가득 차면 드롭)
                if frame_queue is not None:
                    try:
                        frame_queue.put_nowait(canvas.copy())
                    except _queue_mod.Full:
                        pass
                # Headless: 분석 데이터를 GUI 큐에 전송
                if data_queue is not None:
                    try:
                        data_queue.put_nowait({
                            'fused_angles':    fused_angles,
                            'confidence':      confidence,
                            'analysis_result': analysis_result,
                            'is_recording':    fusion.is_recording,
                            'detection_rates': [dc / max(tf, 1)
                                                for dc, tf in zip(detection_counts, total_frames)],
                            'analysis_count':  engine.analysis_count,
                            'fps':             display._current_fps,
                            'num_cameras':     num_cameras,
                        })
                    except _queue_mod.Full:
                        pass
                # 외부 stop 이벤트 감지 → 루프 탈출
                if stop_event is not None and stop_event.is_set():
                    break
                # 외부 녹화/스냅샷 이벤트를 키 입력으로 변환하여 아래 공통 처리 블록에서 처리
                if record_event is not None and record_event.is_set():
                    record_event.clear()
                    key = ord('r')
                elif snapshot_event is not None and snapshot_event.is_set():
                    snapshot_event.clear()
                    key = ord('s')
                else:
                    key = -1
                    time.sleep(0.001)   # CPU 스핀 방지 (busy-wait 최소화)
            else:
                # GUI 모드: 화면에 표시하고 waitKey로 키 입력 수집
                key = display.show(canvas)
                # 첫 렌더 후 마우스 콜백 등록 (OpenCV 창이 생성된 이후여야 함)
                if not mouse_callback_setup:
                    display.setup_mouse_callback()
                    mouse_callback_setup = True

            # ============================================================
            # 키 입력 처리 (headless 모드에서는 이벤트로 key가 설정됨)
            # ============================================================
            if key == 27 or key == ord('q'):
                # ESC 또는 q → 루프 탈출 후 finally에서 정리
                break

            elif key == ord('r') or display.pop_btn_click():
                # 녹화 토글 (r 키 또는 START/STOP 버튼 클릭)
                if fusion.is_recording:
                    # ── STOP: 녹화 중지 및 모든 데이터 즉시 저장 ──
                    # rec_elapsed를 구해 실제 FPS를 계산 (명목 FPS와 다를 수 있음)
                    rec_elapsed = time.monotonic() - rec_start_mono if rec_start_mono else 1.0
                    # actual_fps = 실제 기록된 프레임 수 / 경과 시간
                    # → 이 값을 VideoWriter 헤더가 아닌 메타데이터에 별도 기록
                    actual_fps  = rec_frame_count / rec_elapsed if rec_elapsed > 0 else OAKD_FPS
                    record_data = fusion.stop_recording()

                    # 영상 파일 닫기 + 프레임 이미지 추출
                    if video_writer is not None:
                        video_writer.release()
                        video_writer = None
                        print(f"[Video] 영상 저장 완료: {video_path} "
                              f"({rec_frame_count}frames, 실제 {actual_fps:.1f}fps)")
                        # step = 초당 프레임 수 → 1초 간격으로 대표 프레임 이미지 추출
                        step = max(1, int(actual_fps))
                        exporter.extract_frames(
                            video_path,
                            frame_ids=list(range(0, rec_frame_count, step)),
                        )

                    # 실제 FPS를 메타데이터에 반영 (CSV timestamp_sec 계산에 사용)
                    logger._actual_fps = actual_fps
                    analysis = engine.get_latest_result()

                    # ── 모든 CSV를 즉시 저장 (프로그램 종료와 무관하게) ──
                    # joint_angles_*.csv + analysis_*.csv (rec_frame_id/timestamp_sec 포함)
                    exporter.export_all(
                        record_data, analysis,
                        rec_frame_id=rec_frame_count,
                        rec_elapsed=rec_elapsed,
                    )
                    # recording_joints_*.csv + full_timeseries_*.csv + muscle_*.csv 등
                    if logger.frame_count > 0:
                        logger.export_all()
                else:
                    # ── START: 녹화 시작 ──
                    rec_start_mono = time.monotonic()
                    rec_frame_count = 0
                    fusion.start_recording()
                    logger.start_recording()
                    video_writer, video_path = _start_video_writer(display)
                    print("[시스템] 녹화 시작")

            elif key == ord('s'):
                # 스냅샷 (현재 분석 보고서 저장)
                # 분석 결과가 있을 때만 저장 — 없으면 사용자에게 안내
                if analysis_result:
                    report = predictor.generate_report(analysis_result)
                    print(report)
                    predictor.save_report(
                        analysis_result,
                        exporter._generate_filename('report', 'txt')
                    )
                    # 분석 CSV도 저장 (스냅샷 시점의 수치를 별도 파일로 보존)
                    exporter.export_analysis_csv(analysis_result)
                else:
                    print("[스냅샷] 아직 분석 결과가 없습니다.")

            elif key == ord(' '):
                # SPACE → 일시정지 (루프 상단 paused 분기로 이동)
                paused = True
                print("[시스템] 일시정지 (SPACE로 재개)")

    except KeyboardInterrupt:
        # Ctrl+C 또는 SIGTERM(_sigterm_handler 변환) 수신 시 정상 종료 분기
        print("\n[시스템] Ctrl+C 감지. 종료합니다...")

    except Exception as e:
        # 예상치 못한 예외는 스택 트레이스와 함께 출력 후 finally에서 정리
        print(f"\n[오류] {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # ================================================================
        # 정리 (cleanup) — 각 단계를 독립 try/except로 보호
        # 하나의 정리 단계에서 오류가 발생해도 나머지 단계가 실행되도록 분리
        # ================================================================
        print("\n[시스템] 종료 중...")

        # 1. 영상 파일 먼저 닫기 (moov atom 기록 보장) + 프레임 추출
        # MP4 파일은 release() 호출 시 컨테이너 헤더(moov atom)를 마지막에 기록
        # → 먼저 닫지 않으면 재생 불가 파일이 생성될 수 있음
        try:
            if video_writer is not None:
                video_writer.release()
                print(f"[Video] 영상 저장 완료: {video_path}")
                # 1초 간격 프레임 이미지 추출 (녹화된 데이터가 있을 때만)
                if video_path and rec_frame_count > 0 and exporter:
                    # rec_start_mono가 없으면 명목 FPS로 elapsed 추정
                    _elapsed = (time.monotonic() - rec_start_mono
                                if rec_start_mono else rec_frame_count / OAKD_FPS)
                    _fps = rec_frame_count / _elapsed if _elapsed > 0 else OAKD_FPS
                    step = max(1, int(_fps))
                    exporter.extract_frames(
                        video_path,
                        frame_ids=list(range(0, rec_frame_count, step)),
                    )
        except BaseException as e:
            # BaseException으로 SystemExit까지 포착해 release 실패 메시지를 남김
            print(f"[Video] release 오류: {e}")

        # 2. 각도 퓨전 녹화 데이터 저장
        # 정상 종료(r 키) 없이 강제 종료 시에도 녹화된 각도 데이터를 CSV로 보존
        try:
            if fusion and fusion.is_recording:
                record_data = fusion.stop_recording()
                if exporter and record_data:
                    analysis = engine.get_latest_result() if engine else None
                    exporter.export_all(record_data, analysis)
        except BaseException as e:
            print(f"[시스템] 녹화 데이터 저장 오류: {e}")

        # 3. 시계열 로거 내보내기 (항상 저장)
        # 녹화 여부와 무관하게 수집된 프레임 데이터가 있으면 CSV로 저장
        try:
            if logger and logger.frame_count > 0:
                logger.export_all()
        except BaseException as e:
            print(f"[시스템] 로거 내보내기 오류: {e}")

        # 4. 리소스 해제
        # 생체역학 엔진 → MediaPipe 분석기 → 카메라 → 디스플레이 순으로 해제
        # (의존 관계: 엔진이 스레드를 먼저 종료해야 안전)
        try:
            if engine:
                engine.shutdown()
        except Exception:
            pass
        for analyzer in analyzers:
            try:
                analyzer.close()
            except Exception:
                pass
        try:
            if camera:
                camera.stop()
        except Exception:
            pass
        try:
            if display:
                display.destroy()
        except Exception:
            pass

        print("[시스템] 종료 완료")


if __name__ == '__main__':
    # 스크립트로 직접 실행 시 CLI 인자를 파싱하여 메인 루프 진입
    main()
