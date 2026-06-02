"""
data_export.py - CSV 내보내기 + Matplotlib 차트 + 시계열 로깅 모듈
===================================================================

[시스템 내 역할]
이 파일은 전체 골격 분석 파이프라인에서 **데이터 영속화(persistence) 계층**을 담당합니다.
카메라로부터 실시간 수집된 관절 각도 데이터와 생체역학 분석 결과를 디스크에 저장하여,
사후 분석(오프라인 검토, 임상 연구, 재활 추적 등)이 가능하도록 합니다.

[주요 클래스]
    1. TimeSeriesLogger
       - 역할: 매 프레임(관절 각도/confidence/카메라별 원시값)과
               분석 완료 이벤트(근육 스트레스/인대 변형률/부위 위험도)를
               메모리에 누적하고, 녹화 종료 시 여러 CSV 파일로 한 번에 내보냄.
       - 주요 메서드: start_recording(), log_frame(), log_landmarks(),
                     log_analysis(), export_all()
    2. DataExporter
       - 역할: 기존 호환성 유지용. AngleFusionEngine의 녹화 데이터와
               BiomechEngine의 분석 결과를 CSV 파일 및 Matplotlib 차트로 변환.
       - 주요 메서드: export_csv(), export_analysis_csv(), plot_angles(),
                     plot_muscle_stress(), plot_body_risks(), extract_frames(), export_all()

[입력]
    - fused_angles  : AngleFusionEngine이 두 카메라 데이터를 가중 평균 퓨전한 관절 각도 딕셔너리
    - confidence    : 관절별 신뢰도 (두 카메라 visibility의 정규화 합산값)
    - cam1_angles, cam2_angles : 각 카메라의 원시 관절 각도 (퓨전 전 값)
    - analysis_result : BiomechEngine.get_latest_result()의 반환 딕셔너리
                        (근육 스트레스, 인대 변형률, 부위 위험도 포함)

[출력 파일]
    - full_timeseries_*.csv          : 프레임별 통합 시계열 (각도 + 분석 forward-fill)
    - muscle_timeseries_*.csv        : 분석 이벤트별 근육 스트레스 시계열
    - ligament_timeseries_*.csv      : 분석 이벤트별 인대 변형률 시계열
    - region_risk_timeseries_*.csv   : 분석 이벤트별 부위 위험도 시계열
    - recording_joints_*.csv         : 녹화 구간 long-format 관절 시계열
    - landmarks_*.csv                : 3D 랜드마크 좌표 시계열
    - session_metadata_*.txt         : 세션/녹화 메타데이터 (JSON)
    - joint_angles_*.csv             : (DataExporter) 녹화 관절 각도 요약
    - analysis_*.csv                 : (DataExporter) 분석 결과 요약
    - *.png 차트들                   : (DataExporter) 시각화 이미지

[사용 예시]
    logger = TimeSeriesLogger()
    # 매 프레임마다
    logger.log_frame(fused, conf, angles_cam1, vis1, angles_cam2, vis2)
    # 분석 결과 도착 시
    logger.log_analysis(analysis_result)
    # 종료 시 전체 내보내기
    logger.export_all()
"""

import os
import csv
import json
import time
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from config import (
    JOINT_LABELS, RISK_LEVELS,
    MUSCLE_PARAMS, LIGAMENT_PARAMS, REGION_MAP,
)


# =============================================================================
# 관절/근육/인대 이름 상수 (CSV 헤더 생성용)
# =============================================================================
# config.py에 정의된 파라미터 딕셔너리의 키를 리스트로 추출하여
# CSV 헤더 순서를 일관되게 유지하기 위해 모듈 최상단에서 한 번만 계산함
_JOINT_NAMES = list(JOINT_LABELS.keys())  # ['Knee_Angle', 'Hip_Angle', ...]
_MUSCLE_NAMES = list(MUSCLE_PARAMS.keys())  # ['Quadriceps', 'Hamstrings', ...]
_LIGAMENT_NAMES = list(LIGAMENT_PARAMS.keys())  # ['ACL', 'PCL', ...]
# REGION_MAP 값의 고유 집합을 정렬하여 부위 목록 생성 (재현 가능한 순서 보장)
_REGION_NAMES = sorted(set(REGION_MAP.values()))


class TimeSeriesLogger:
    """
    모든 데이터를 시계열로 누적 저장하는 로거.

    매 프레임마다 관절 각도/confidence/카메라별 원시 데이터를 기록하고,
    생체역학 분석 결과가 도착할 때마다 근육/인대/부위 위험도를 기록합니다.

    내보내기 시 다음 CSV 파일을 생성합니다:
        1. full_timeseries.csv    - 프레임별 통합 데이터 (각도 + 최신 분석 forward-fill)
        2. muscle_timeseries.csv  - 분석별 8개 근육 스트레스 시계열
        3. ligament_timeseries.csv - 분석별 6개 인대 변형률 시계열
        4. region_risk_timeseries.csv - 분석별 부위 위험도 시계열

    Attributes
    ----------
    _output_dir : str
        CSV/JSON 파일 출력 디렉토리 경로
    _start_time : float
        세션 시작 시각 (time.time() 기준, 절대 wallclock)
    _frame_count : int
        세션 시작 이후 누적 프레임 수 (녹화 여부 무관)
    _frame_rows : List[Dict]
        녹화 구간의 프레임별 통합 데이터 행 목록
    _muscle_rows : List[Dict]
        분석 이벤트별 근육 스트레스 데이터 행 목록
    _ligament_rows : List[Dict]
        분석 이벤트별 인대 변형률 데이터 행 목록
    _region_rows : List[Dict]
        분석 이벤트별 부위 위험도 데이터 행 목록
    _latest_analysis_flat : Dict
        프레임 CSV에 분석 컬럼을 forward-fill하기 위한 최신 분석 결과 캐시
    _recording_start_mono : Optional[float]
        녹화 시작 시각 (time.monotonic() 기준, 단조 증가하여 시스템 시각 조정 영향 없음)
    _recording_start_wall : Optional[float]
        녹화 시작 시각 (time.time() 기준, 메타데이터에 실제 날짜/시각 기록용)
    _recording_frame_count : int
        녹화 시작 이후 프레임 수 (비디오 프레임 번호와 1:1 대응)
    _recording_rows : List[Dict]
        녹화 구간 관절 각도 long-format 행 목록
    _landmark_rows : List[Dict]
        녹화 구간 3D 랜드마크 좌표 long-format 행 목록
    _session_ts : str
        파일명에 사용할 세션 타임스탬프 문자열 (예: '20240601_143022')

    사용 예시:
        logger = TimeSeriesLogger(output_dir='output')
        # 메인 루프에서
        logger.log_frame(fused, conf, cam1_angles, cam1_vis, cam2_angles, cam2_vis)
        if new_analysis:
            logger.log_analysis(analysis_result)
        # 종료 시
        logger.export_all()
    """

    def __init__(self, output_dir: str = 'output'):
        """
        TimeSeriesLogger를 초기화합니다.

        Parameters
        ----------
        output_dir : str
            출력 파일 저장 디렉토리. 없으면 자동 생성.
        """
        self._output_dir = output_dir
        # 출력 디렉토리가 없으면 중첩 경로를 포함하여 자동 생성 (exist_ok=True로 이미 존재해도 오류 없음)
        os.makedirs(output_dir, exist_ok=True)

        # 세션 시작 시각을 wallclock으로 기록 (메타데이터의 start_time 필드에 사용)
        self._start_time = time.time()
        # 세션 기준 누적 프레임 카운터 (녹화 여부와 무관하게 모든 프레임을 셈)
        self._frame_count = 0

        # === 프레임 레벨 데이터 (매 프레임 1행) ===
        # 녹화 중(is_recording=True)인 경우에만 행이 추가됨
        self._frame_rows: List[Dict] = []

        # === 분석 레벨 데이터 (분석 완료 시 1행) ===
        # BiomechEngine이 분석 결과를 반환할 때마다 각 리스트에 1행씩 추가됨
        self._muscle_rows: List[Dict] = []      # 근육 스트레스 시계열
        self._ligament_rows: List[Dict] = []     # 인대 변형률 시계열
        self._region_rows: List[Dict] = []       # 부위 위험도 시계열

        # === 최신 분석 결과 캐시 (forward-fill용) ===
        # 분석 주기(예: 10프레임 마다)와 프레임 주기가 달라서 생기는 간격을
        # 직전 분석 값으로 채우는(forward-fill) 용도로 사용
        self._latest_analysis_flat: Dict = {}

        # === 녹화 구간 데이터 (START 버튼 기준) ===
        # monotonic: 단조 증가 타이머 → 시스템 시각 변경에 영향받지 않아 경과 시간 측정에 정확함
        self._recording_start_mono: Optional[float] = None   # time.monotonic() 기준
        self._recording_start_wall: Optional[float] = None   # time.time() 기준 (메타데이터용)
        self._recording_frame_count: int = 0                 # 녹화 시작 후 프레임 수
        self._recording_rows: List[Dict] = []                # 관절 각도 long-format 행
        self._landmark_rows: List[Dict] = []                 # 3D 랜드마크 long-format 행

        # 세션 타임스탬프 (파일명용): 녹화 시작 시 갱신되어 파일명 충돌 방지
        self._session_ts = datetime.now().strftime('%Y%m%d_%H%M%S')

    def _elapsed(self) -> float:
        """
        세션 시작부터 현재까지 경과 시간을 반환합니다 (초 단위).

        Returns
        -------
        float
            세션 시작(time.time() 기준) 이후 경과 초
        """
        return time.time() - self._start_time

    def start_recording(self) -> float:
        """
        녹화 구간을 시작합니다. monotonic 기준 timestamp_0을 설정하고,
        이전 녹화에서 쌓인 모든 누적 데이터를 초기화합니다.
        파일명 타임스탬프도 현재 시각으로 갱신하여 이전 파일과 이름이 겹치지 않도록 합니다.

        처리 흐름:
            1. 녹화 시작 시각을 monotonic/wallclock 두 가지로 기록
            2. 프레임 카운터 및 모든 누적 데이터 리스트 초기화
            3. 파일명 타임스탬프 갱신 (매 녹화마다 별도 파일 생성)

        Returns
        -------
        float
            기준 시각 (time.monotonic()). 호출자가 timestamp 동기화에 사용 가능.
        """
        self._recording_start_mono = time.monotonic()
        self._recording_start_wall = time.time()
        self._recording_frame_count = 0

        # 이전 녹화 데이터 초기화 (매 녹화마다 새 파일 생성)
        # 초기화하지 않으면 이전 녹화 데이터가 새 파일에 섞여 저장될 수 있음
        self._recording_rows = []
        self._landmark_rows = []
        self._frame_rows = []
        self._muscle_rows = []
        self._ligament_rows = []
        self._region_rows = []
        self._latest_analysis_flat = {}
        self._frame_count = 0

        # 파일명 타임스탬프를 녹화 시작 시각으로 갱신
        # → 파일명이 "녹화 시작 시각"을 반영하여 사용자가 파일을 쉽게 식별 가능
        self._session_ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        return self._recording_start_mono

    def _elapsed_recording(self) -> float:
        """
        녹화 시작부터 현재까지 경과 시간을 반환합니다 (초 단위, monotonic 기반).

        monotonic 타이머를 사용하므로 시스템 시각 변경, NTP 동기화 등에 영향받지 않습니다.
        녹화 미시작 상태(_recording_start_mono가 None)이면 세션 경과 시간으로 대체합니다.

        Returns
        -------
        float
            녹화 시작(또는 세션 시작) 이후 경과 초
        """
        if self._recording_start_mono is not None:
            return time.monotonic() - self._recording_start_mono
        # 녹화가 아직 시작되지 않은 경우 세션 경과 시간을 fallback으로 반환
        return self._elapsed()

    def log_frame(self,
                  fused_angles: Optional[Dict[str, float]],
                  confidence: Optional[Dict[str, float]],
                  cam1_angles: Optional[Dict[str, float]] = None,
                  cam1_vis: Optional[Dict[str, float]] = None,
                  cam2_angles: Optional[Dict[str, float]] = None,
                  cam2_vis: Optional[Dict[str, float]] = None,
                  frame_id: Optional[int] = None,
                  is_recording: bool = False):
        """
        매 프레임의 관절 각도 및 신뢰도 데이터를 기록합니다.

        녹화 중(is_recording=True)일 때만 실제 행을 누적하며,
        비녹화 상태에서는 전체 프레임 카운터만 증가시킵니다.
        분석 결과는 forward-fill 방식으로 프레임 행에 함께 기록됩니다.

        Parameters
        ----------
        fused_angles : Dict[str, float]
            두 카메라의 데이터를 visibility 기반으로 가중 평균한 퓨전 관절 각도.
            키: 관절명 (예: 'Knee_Angle'), 값: 각도 (도 단위).
        confidence : Dict[str, float]
            퓨전 각도의 관절별 신뢰도. 0(불신)~1(완전 신뢰).
            보통 두 카메라의 visibility 합산을 정규화한 값.
        cam1_angles : Dict[str, float], optional
            카메라1의 원시 관절 각도. 검출 실패 시 None.
        cam1_vis : Dict[str, float], optional
            카메라1의 관절별 MediaPipe visibility. 검출 실패 시 None.
        cam2_angles : Dict[str, float], optional
            카메라2의 원시 관절 각도. 검출 실패 시 None.
        cam2_vis : Dict[str, float], optional
            카메라2의 관절별 MediaPipe visibility. 검출 실패 시 None.
        frame_id : int, optional
            DualCameraManager가 제공하는 카메라 누적 절대 프레임 인덱스.
            비디오 파일의 프레임 번호와 동기화에 사용.
        is_recording : bool
            START 버튼이 눌린 녹화 구간 여부. False이면 데이터를 누적하지 않음.

        처리 흐름:
            1. _frame_count 증가 (녹화 여부와 무관)
            2. is_recording=False이면 즉시 반환 (데이터 누적 없음)
            3. 경과 시간/프레임 번호로 기본 행 생성
            4. 퓨전 각도 및 confidence 추가
            5. 카메라1/2 원시 각도 및 visibility 추가
            6. forward-fill 캐시(_latest_analysis_flat)로 분석 컬럼 추가
            7. _frame_rows에 행 추가
            8. long-format 관절 데이터를 카메라별로 _recording_rows에 추가
            9. _recording_frame_count 증가
        """
        # full_timeseries 행은 녹화 중일 때만 누적
        # (is_recording=False 이면 frame_count는 올리되 행은 저장하지 않음)
        self._frame_count += 1
        if not is_recording:
            return

        row = {
            'timestamp_sec': round(self._elapsed_recording(), 4),
            'frame_id':      self._recording_frame_count,  # 녹화 기준 0-indexed
            'time':          round(self._elapsed(), 4),
            'frame':         self._frame_count - 1,
        }

        # 퓨전된 각도: 두 카메라의 visibility 비례 가중평균 결과
        # fused_angles가 None이면 빈 문자열('')로 채워 CSV에서 구분 가능하게 함
        for jn in _JOINT_NAMES:
            row[jn] = round(fused_angles.get(jn, 0.0), 2) if fused_angles else ''
            row[f'{jn}_conf'] = round(confidence.get(jn, 0.0), 4) if confidence else ''

        # 카메라1 원시 각도 + visibility: 퓨전 전 값으로 개별 카메라 품질 검증에 활용
        for jn in _JOINT_NAMES:
            row[f'cam1_{jn}'] = round(cam1_angles.get(jn, 0.0), 2) if cam1_angles else ''
            row[f'cam1_{jn}_vis'] = round(cam1_vis.get(jn, 0.0), 4) if cam1_vis else ''

        # 카메라2 원시 각도 + visibility
        for jn in _JOINT_NAMES:
            row[f'cam2_{jn}'] = round(cam2_angles.get(jn, 0.0), 2) if cam2_angles else ''
            row[f'cam2_{jn}_vis'] = round(cam2_vis.get(jn, 0.0), 4) if cam2_vis else ''

        # 최신 분석 결과 forward-fill (분석이 아직 없으면 빈 값)
        # 분석 주기가 프레임 주기보다 느리므로 가장 최근 분석 결과를 현재 프레임 행에 복사함
        row.update(self._latest_analysis_flat)

        self._frame_rows.append(row)

        # ── 녹화 구간 long-format 로깅 ──
        # START 버튼이 눌린 상태일 때만 per-joint 행 추가
        # wide-format(행 = 프레임, 열 = 관절)이 아닌 long-format(행 = 프레임×카메라×관절)으로
        # 저장하는 이유: 카메라 수나 관절 수가 바뀌어도 스키마 변경 없이 수용 가능
        if is_recording and self._recording_start_mono is not None:
            elapsed = time.monotonic() - self._recording_start_mono
            # rec_frame_id: 녹화 시작부터 0-indexed → 비디오 프레임 번호와 1:1 대응
            rec_frame_id = self._recording_frame_count

            # 카메라별(0, 1, 'fused') 데이터 소스 정의
            # 'fused'를 포함시켜 퓨전 결과도 동일 long-format으로 조회 가능하게 함
            cam_sources = [
                (0, cam1_angles, cam1_vis),
                (1, cam2_angles, cam2_vis),
                ('fused', fused_angles, confidence),
            ]
            for cam_id, angles_dict, vis_dict in cam_sources:
                # angles_dict가 None이면 해당 카메라 데이터가 없으므로 스킵
                if angles_dict is None:
                    continue
                for jn in _JOINT_NAMES:
                    self._recording_rows.append({
                        'timestamp_sec': round(elapsed, 4),
                        'frame_id':      rec_frame_id,   # 비디오 프레임 번호와 동일
                        'abs_frame_id':  frame_id if frame_id is not None else -1,
                        'camera_id':     cam_id,
                        'joint_name':    jn,
                        'angle_deg':     round(angles_dict.get(jn, 0.0), 2),
                        'confidence':    round(vis_dict.get(jn, 0.0) if vis_dict else 0.0, 4),
                    })
            # 녹화 기준 프레임 번호 증가 (이 시점 이후 호출되는 log_landmarks와 동일 번호를 공유)
            self._recording_frame_count += 1

    def log_landmarks(self,
                      cam_id,   # int (0,1,...) 또는 'fused'
                      coords: Dict,
                      vis_scores: Dict,
                      frame_id: Optional[int] = None,
                      is_recording: bool = False):
        """
        MediaPipe 3D 랜드마크 좌표를 기록합니다.

        관절 각도는 계산된 스칼라값이지만, 랜드마크는 원래의 3D 좌표를 보존합니다.
        이 데이터는 각도 계산 재현, 체형 추정, 3D 시각화 등에 활용할 수 있습니다.

        Parameters
        ----------
        cam_id : int 또는 'fused'
            카메라 번호 (0 또는 1). 퓨전 랜드마크의 경우 'fused'.
        coords : Dict[str, np.ndarray]
            {'left_knee': array([x, y, z]), ...}
            x, y: 정규화 이미지 좌표 (0~1)
            z:    깊이 (엉덩이 중점 기준, 단위 없음)
        vis_scores : Dict[str, float]
            랜드마크별 visibility (0~1). MediaPipe 출력값.
        frame_id : int, optional
            카메라 절대 인덱스 (DualCameraManager 제공).
        is_recording : bool
            녹화 구간 여부. False이면 기록하지 않음.

        처리 흐름:
            1. 녹화 미시작 또는 좌표 없으면 즉시 반환
            2. 경과 시간/프레임 번호 계산
            3. 랜드마크별로 long-format 행을 _landmark_rows에 추가
        """
        # 녹화 중이 아니거나 녹화 시작 시각이 없으면 랜드마크 저장 불필요
        if not is_recording or self._recording_start_mono is None:
            return
        # coords가 비어있으면 MediaPipe 검출 실패로 간주하고 스킵
        if not coords:
            return

        elapsed      = time.monotonic() - self._recording_start_mono
        # rec_frame_id: log_frame()에서 이미 증가된 후이므로 현재값이 동일 프레임 번호
        rec_frame_id = self._recording_frame_count  # log_frame()과 동일 프레임 번호

        for landmark_name, xyz in coords.items():
            # xyz가 최소 3개 요소를 가진 배열인지 확인 (x, y, z 좌표)
            if hasattr(xyz, '__len__') and len(xyz) >= 3:
                self._landmark_rows.append({
                    'timestamp_sec':  round(elapsed, 4),
                    'rec_frame_id':   rec_frame_id,
                    'abs_frame_id':   frame_id if frame_id is not None else -1,
                    'camera_id':      cam_id,
                    'landmark_name':  landmark_name,
                    'x':              round(float(xyz[0]), 6),
                    'y':              round(float(xyz[1]), 6),
                    'z':              round(float(xyz[2]), 6),
                    # visibility는 MediaPipe가 0~1 범위로 제공하는 랜드마크 검출 신뢰도
                    'visibility':     round(float(vis_scores.get(landmark_name, 0.0)), 4),
                })

    def log_analysis(self, analysis_result: Dict):
        """
        생체역학 분석 결과를 기록합니다.

        BiomechEngine.get_latest_result()가 새 결과를 반환할 때마다 호출합니다.
        내부적으로 3가지 시계열(근육/인대/부위)에 각각 1행씩 추가하고,
        프레임 레벨 forward-fill용 캐시를 갱신합니다.

        Parameters
        ----------
        analysis_result : Dict
            BiomechEngine.get_latest_result()의 반환값.
            다음 키를 포함해야 합니다:
                - 'overall_risk' : str - 전체 위험 등급 (예: 'High')
                - 'overall_score': int - 전체 위험 점수 (0~4)
                - 'muscle_risks' : List[Dict] - 근육별 스트레스 정보
                - 'ligament_risks': List[Dict] - 인대별 변형률 정보
                - 'body_risks'   : Dict - 부위별 위험도 정보

        처리 흐름:
            1. 빈 결과면 즉시 반환
            2. 공통 컬럼(타임스탬프, 프레임번호, 전체 위험도) 딕셔너리 생성
            3. 근육 시계열 행: 근육별 peak/mean 스트레스, 위험 등급, 피로 지수 추가
            4. 인대 시계열 행: 인대별 peak 변형률, 하중, 위험 등급 추가
            5. 부위 시계열 행: 부위별 위험 등급, 점수 추가
            6. forward-fill 캐시 갱신: 다음 프레임들의 분석 컬럼에 반영
        """
        if not analysis_result:
            return

        # timestamp_sec: 녹화 시작 기준 (recording_joints.csv, full_timeseries.csv와 동일 기준)
        # recording 기준으로 통일해야 CSV 간 frame_id/timestamp_sec으로 JOIN 가능
        ts   = round(self._elapsed_recording(), 4)
        rfid = self._recording_frame_count       # 현재 녹화 기준 프레임 인덱스
        t    = round(self._elapsed(), 4)          # 세션 기준 (하위 호환용)
        frame = self._frame_count

        # 근육/인대/부위 모든 시계열 행에 공통으로 들어가는 컬럼 묶음
        _common = {
            'timestamp_sec':  ts,
            'rec_frame_id':   rfid,
            'overall_risk':   analysis_result.get('overall_risk', ''),
            'overall_score':  analysis_result.get('overall_score', 0),
            'time':           t,
            'frame':          frame,
        }

        # ── 근육 시계열 1행 ──
        # 각 근육의 peak_stress_kPa(최대 스트레스), mean_stress_kPa(평균 스트레스),
        # risk_level(위험 등급), fatigue_index(피로 지수)를 별도 컬럼으로 저장
        muscle_row = dict(_common)
        for mr in analysis_result.get('muscle_risks', []):
            name = mr['muscle_name']
            muscle_row[f'{name}_peak_kPa'] = round(mr['peak_stress_kPa'], 2)
            muscle_row[f'{name}_mean_kPa'] = round(mr['mean_stress_kPa'], 2)
            muscle_row[f'{name}_risk'] = mr['risk_level']
            # fatigue_index: 근육 피로도 지표 (0에 가까울수록 피로 없음, 1에 가까울수록 극도 피로)
            muscle_row[f'{name}_fatigue'] = round(mr.get('fatigue_index', 0), 4)
        self._muscle_rows.append(muscle_row)

        # ── 인대 시계열 1행 ──
        # 각 인대의 peak_strain_pct(최대 변형률 %), peak_force_N(최대 하중 N),
        # strain_risk(변형률 기반 위험 등급)를 별도 컬럼으로 저장
        lig_row = dict(_common)
        for lr in analysis_result.get('ligament_risks', []):
            name = lr['ligament_name']
            lig_row[f'{name}_strain_pct'] = round(lr['peak_strain_pct'], 3)
            lig_row[f'{name}_force_N'] = round(lr['peak_force_N'], 2)
            lig_row[f'{name}_risk'] = lr['strain_risk']
        self._ligament_rows.append(lig_row)

        # ── 부위 위험도 시계열 1행 ──
        # region 이름에 '/'가 포함될 수 있으므로 '_'로 치환하여 CSV 컬럼명을 안전하게 만듦
        region_row = dict(_common)
        for region, info in analysis_result.get('body_risks', {}).items():
            safe_name = region.replace('/', '_')
            region_row[f'{safe_name}_risk'] = info['risk_level']
            region_row[f'{safe_name}_score'] = info['risk_score']
        self._region_rows.append(region_row)

        # ── forward-fill 캐시 갱신 ──
        # 프레임 레벨 CSV에 분석 컬럼을 포함시키기 위해 최신 값을 캐시
        # 분석은 N 프레임마다 1번 실행되므로, 다음 분석까지의 모든 프레임 행에
        # 이 캐시 값이 복사됨 → 분석이 없는 구간도 "직전 상태" 정보를 유지
        flat = {
            'overall_risk': analysis_result.get('overall_risk', ''),
            'overall_score': analysis_result.get('overall_score', 0),
        }
        for mr in analysis_result.get('muscle_risks', []):
            name = mr['muscle_name']
            # forward-fill 캐시에는 peak 값만 저장 (mean, fatigue는 별도 시계열에서 조회)
            flat[f'{name}_stress_kPa'] = round(mr['peak_stress_kPa'], 2)
            flat[f'{name}_risk'] = mr['risk_level']
        for lr in analysis_result.get('ligament_risks', []):
            name = lr['ligament_name']
            flat[f'{name}_strain_pct'] = round(lr['peak_strain_pct'], 3)
            # 인대 위험도는 다른 컬럼명과 충돌 방지를 위해 '_lig_risk' 접미사 사용
            flat[f'{name}_lig_risk'] = lr['strain_risk']
        for region, info in analysis_result.get('body_risks', {}).items():
            safe_name = region.replace('/', '_')
            flat[f'{safe_name}_region_risk'] = info['risk_level']
        self._latest_analysis_flat = flat

    def _write_csv(self, rows: List[Dict], filepath: str) -> str:
        """
        딕셔너리 리스트를 CSV 파일로 저장합니다.

        모든 행에 걸쳐 나타나는 키의 합집합을 헤더로 사용하므로,
        행마다 키 수가 달라도 안전하게 저장됩니다 (누락된 값은 빈 문자열).

        Parameters
        ----------
        rows : List[Dict]
            저장할 데이터 행 목록
        filepath : str
            저장할 CSV 파일 경로

        Returns
        -------
        str
            저장된 파일 경로. rows가 비어있으면 빈 문자열 반환.

        처리 흐름:
            1. rows가 비어있으면 빈 문자열 반환
            2. 모든 행의 키 합집합을 순서 보존하며 추출
            3. DictWriter로 CSV 작성 (extrasaction='ignore': 불필요 키 무시)
            4. 누락 키는 빈 문자열로 채움
        """
        if not rows:
            return ""
        # 모든 행의 키 합집합 (순서 유지)
        # 파이썬 3.7+ 딕셔너리는 삽입 순서를 보장하므로 첫 번째 행의 키 순서가 헤더 순서가 됨
        # 이후 행에서 새 키가 나타나면 뒤에 추가됨
        all_keys = []
        seen = set()
        for row in rows:
            for k in row.keys():
                if k not in seen:
                    all_keys.append(k)
                    seen.add(k)

        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            # extrasaction='ignore': 행에 헤더 외 키가 있어도 오류 없이 무시
            writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction='ignore')
            writer.writeheader()
            for row in rows:
                # 헤더에는 있지만 이 행에는 없는 키는 빈 문자열로 채워 null 방지
                writer.writerow({k: row.get(k, '') for k in all_keys})
        return filepath

    def export_all(self) -> Dict[str, str]:
        """
        누적된 모든 시계열 데이터를 CSV 파일로 내보냅니다.

        녹화 중 쌓인 _frame_rows, _muscle_rows, _ligament_rows, _region_rows,
        _landmark_rows, _recording_rows 각각을 별도 CSV로 저장하고,
        세션 메타데이터도 JSON 형식의 .txt 파일로 저장합니다.

        생성 파일:
            - full_timeseries_*.csv          프레임별 통합 (각도+conf+카메라별+분석 forward-fill)
            - muscle_timeseries_*.csv        분석별 근육 스트레스 시계열
            - ligament_timeseries_*.csv      분석별 인대 변형률 시계열
            - region_risk_timeseries_*.csv   분석별 부위 위험도 시계열
            - landmarks_*.csv               3D 랜드마크 좌표 시계열
            - recording_joints_*.csv        녹화 관절 각도 long-format 시계열
            - session_metadata_*.txt        세션/녹화 메타데이터 (JSON)

        Returns
        -------
        Dict[str, str]
            {파일종류: 저장경로} 딕셔너리.
            데이터가 없어서 생성되지 않은 파일은 포함되지 않음.

        처리 흐름:
            1. 각 데이터 리스트가 비어있지 않으면 해당 CSV 저장
            2. 3D 랜드마크 CSV 저장 (프레임 수, 카메라 수 통계 출력)
            3. 녹화 구간 관절 CSV 저장
            4. 세션 메타데이터 JSON 저장
            5. 총 저장 파일 수 출력
        """
        results = {}
        ts = self._session_ts

        if self._frame_rows:
            path = os.path.join(self._output_dir, f'full_timeseries_{ts}.csv')
            self._write_csv(self._frame_rows, path)
            results['full_timeseries'] = path
            print(f"[TimeSeriesLogger] 통합 시계열 CSV: {path} ({len(self._frame_rows)} 프레임)")

        if self._muscle_rows:
            path = os.path.join(self._output_dir, f'muscle_timeseries_{ts}.csv')
            self._write_csv(self._muscle_rows, path)
            results['muscle_timeseries'] = path
            print(f"[TimeSeriesLogger] 근육 스트레스 CSV: {path} ({len(self._muscle_rows)} 분석)")

        if self._ligament_rows:
            path = os.path.join(self._output_dir, f'ligament_timeseries_{ts}.csv')
            self._write_csv(self._ligament_rows, path)
            results['ligament_timeseries'] = path
            print(f"[TimeSeriesLogger] 인대 변형률 CSV: {path} ({len(self._ligament_rows)} 분석)")

        if self._region_rows:
            path = os.path.join(self._output_dir, f'region_risk_timeseries_{ts}.csv')
            self._write_csv(self._region_rows, path)
            results['region_risk_timeseries'] = path
            print(f"[TimeSeriesLogger] 부위 위험도 CSV: {path} ({len(self._region_rows)} 분석)")

        # ── 3D 랜드마크 CSV ──
        if self._landmark_rows:
            path = os.path.join(self._output_dir, f'landmarks_{ts}.csv')
            self._write_csv(self._landmark_rows, path)
            results['landmarks'] = path
            # 유니크한 rec_frame_id 수 = 저장된 비디오 프레임 수
            n_frames = len({r['rec_frame_id'] for r in self._landmark_rows})
            # 유니크한 camera_id 수 = 데이터가 있는 카메라 수
            n_cams   = len({r['camera_id']    for r in self._landmark_rows})
            print(f"[TimeSeriesLogger] 3D 랜드마크 CSV: {path} "
                  f"({len(self._landmark_rows)} 행, {n_frames} 프레임, {n_cams} 카메라)")

        # ── 녹화 구간 관절 CSV (timestamp_sec/frame_id/camera_id/joint_name/angle_deg/confidence) ──
        if self._recording_rows:
            path = os.path.join(self._output_dir, f'recording_joints_{ts}.csv')
            self._write_csv(self._recording_rows, path)
            results['recording_joints'] = path
            print(f"[TimeSeriesLogger] 녹화 관절 CSV: {path} ({len(self._recording_rows)} 행, "
                  f"{self._recording_frame_count} 프레임)")

        # ── 세션 메타데이터 ──
        # FPS, 녹화 시작 시각 등 CSV 파일 해석에 필요한 부가 정보를 별도 파일로 저장
        meta_path = self._export_metadata(ts)
        results['metadata'] = meta_path

        # 실제로 파일이 생성된 항목(값이 있는 항목)만 카운트
        total = sum(1 for v in results.values() if v)
        print(f"\n[TimeSeriesLogger] 총 {total}개 파일 내보내기 완료")
        return results

    def _export_metadata(self, ts: str, fps: float = 30.0) -> str:
        """
        세션/녹화 메타데이터를 JSON 형식의 .txt 파일로 저장합니다.

        Parameters
        ----------
        ts : str
            파일명에 포함할 타임스탬프 문자열 (예: '20240601_143022')
        fps : float
            VideoWriter에 설정한 명목 FPS (기본 30.0). 실제 측정 FPS는
            main.py가 _actual_fps 속성을 주입하여 덮어쓸 수 있음.

        Returns
        -------
        str
            저장된 메타데이터 파일 경로

        처리 흐름:
            1. _actual_fps 속성 유무에 따라 실제 FPS 결정
            2. 세션 시작 시각, 명목/실제 FPS, CSV-비디오 동기화 안내, 프레임 정보 기록
            3. JSON 형식으로 파일 저장
        """
        # main.py가 실제 측정 FPS를 _actual_fps 속성으로 주입할 수 있음
        # 주입이 없으면 기본값(fps=30.0)을 사용
        actual_fps = getattr(self, '_actual_fps', fps)
        path = os.path.join(self._output_dir, f'session_metadata_{ts}.txt')
        meta = {
            'start_time': datetime.fromtimestamp(self._start_time).isoformat(),
            'video_fps_nominal': fps,        # VideoWriter에 설정한 FPS (mp4 헤더)
            'video_fps_actual':  round(actual_fps, 3),  # 실제 측정 FPS
            # CSV의 frame_id와 비디오 프레임 번호의 매핑 방법을 사용자에게 안내
            'sync_note': (
                'frame_id in CSV == video frame number (0-indexed). '
                'Use video_fps_actual for timestamp-to-frame conversion: '
                'video_frame = round(timestamp_sec * video_fps_actual)'
            ),
            'frame_info': {
                'total_frames': self._frame_count,
                'recording_start_wall': (
                    datetime.fromtimestamp(self._recording_start_wall).isoformat()
                    if self._recording_start_wall else None
                ),
                'recording_frames': self._recording_frame_count,
            },
        }
        with open(path, 'w', encoding='utf-8') as f:
            # ensure_ascii=False: 한글 등 비ASCII 문자가 \uXXXX 이스케이프 없이 저장됨
            json.dump(meta, f, indent=2, ensure_ascii=False)
        print(f"[TimeSeriesLogger] 메타데이터: {path}")
        return path

    @property
    def frame_count(self) -> int:
        """세션 시작 이후 누적 프레임 수 (녹화 여부 무관)."""
        return self._frame_count

    @property
    def analysis_count(self) -> int:
        """누적된 분석 이벤트 수 (muscle_rows 길이와 동일)."""
        return len(self._muscle_rows)


class DataExporter:
    """
    데이터 내보내기 및 차트 생성기.

    AngleFusionEngine의 녹화 데이터와 BiomechEngine의 분석 결과를
    CSV 파일과 Matplotlib 차트로 변환합니다.

    TimeSeriesLogger와의 차이점:
        - DataExporter: 녹화 종료 후 전체 데이터를 한 번에 받아 처리 (배치 방식)
        - TimeSeriesLogger: 실시간으로 프레임/분석 이벤트마다 누적 (스트리밍 방식)

    Attributes
    ----------
    _output_dir : str
        출력 파일 저장 디렉토리 경로

    사용 예시:
        exporter = DataExporter(output_dir='output')
        exporter.export_all(record_data, analysis_result)
    """

    def __init__(self, output_dir: str = 'output'):
        """
        DataExporter를 초기화합니다.

        Parameters
        ----------
        output_dir : str
            출력 파일 저장 디렉토리. 없으면 자동 생성.
        """
        self._output_dir = output_dir
        # 출력 디렉토리 자동 생성 (중첩 경로 포함, 이미 존재해도 오류 없음)
        os.makedirs(output_dir, exist_ok=True)

    def _generate_filename(self, prefix: str, extension: str) -> str:
        """
        타임스탬프 기반 파일명을 생성합니다.

        Parameters
        ----------
        prefix : str
            파일명 접두사 (예: 'joint_angles', 'analysis')
        extension : str
            파일 확장자 (예: 'csv', 'png')

        Returns
        -------
        str
            전체 파일 경로 (예: 'output/joint_angles_20240601_143022.csv')
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        return os.path.join(self._output_dir, f'{prefix}_{timestamp}.{extension}')

    def export_csv(self, record_data: List[Dict], filepath: str = None) -> str:
        """
        녹화 데이터를 CSV 파일로 내보냅니다.

        CSV 컬럼: time, frame, Knee_Angle, Hip_Angle, ..., Knee_Angle_conf, ...

        Parameters
        ----------
        record_data : List[Dict]
            AngleFusionEngine.stop_recording()의 반환값.
            각 행은 하나의 프레임에 해당하며 관절 각도/신뢰도 컬럼을 포함.
        filepath : str, optional
            저장 경로. None이면 타임스탬프 기반 파일명으로 자동 생성.

        Returns
        -------
        str
            저장된 파일 경로. 데이터가 없으면 빈 문자열 반환.

        처리 흐름:
            1. record_data가 비어있으면 경고 출력 후 빈 문자열 반환
            2. filepath 미지정 시 타임스탬프 기반 파일명 자동 생성
            3. 동기화 컬럼(timestamp_sec, rec_frame_id)을 맨 앞으로 정렬
            4. DictWriter로 CSV 저장
        """
        if not record_data:
            print("[DataExporter] 내보낼 데이터가 없습니다.")
            return ""

        if filepath is None:
            filepath = self._generate_filename('joint_angles', 'csv')

        # timestamp_sec, rec_frame_id 를 맨 앞에 배치 (프레임 파일과 1:1 매핑 기준)
        # 이 컬럼들을 앞에 두면 CSV를 열었을 때 사용자가 시간 축 정보를 즉시 확인 가능
        _priority = ['timestamp_sec', 'rec_frame_id', 'time', 'frame']
        all_keys = list(record_data[0].keys())
        # 우선순위 컬럼을 앞에 배치하고, 나머지 컬럼을 원래 순서대로 뒤에 붙임
        headers = ([k for k in _priority if k in all_keys] +
                   [k for k in all_keys if k not in _priority])

        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            for row in record_data:
                # 헤더에는 있지만 이 행에는 없는 키는 빈 문자열로 채워 null 방지
                writer.writerow({k: row.get(k, '') for k in headers})

        print(f"[DataExporter] CSV 저장: {filepath} ({len(record_data)} 행)")
        return filepath

    def export_analysis_csv(self, analysis_result: Dict, filepath: str = None,
                            rec_frame_id: int = None,
                            timestamp_sec: float = None) -> str:
        """
        생체역학 분석 결과를 CSV로 내보냅니다.

        근육 데이터와 인대 데이터를 동일한 스키마의 long-format 행으로 변환하여 저장합니다.
        type 컬럼('muscle' 또는 'ligament')으로 구분합니다.

        Parameters
        ----------
        analysis_result : Dict
            BiomechEngine.get_latest_result()의 반환값
        filepath : str, optional
            저장 경로. None이면 타임스탬프 기반 파일명으로 자동 생성.
        rec_frame_id : int, optional
            분석 시점의 녹화 기준 프레임 번호.
            다른 CSV(recording_joints.csv 등)와 JOIN 기준으로 활용.
        timestamp_sec : float, optional
            분석 시점의 녹화 기준 경과 시간(초).
            rec_frame_id와 함께 시간 축 동기화에 사용.

        Returns
        -------
        str
            저장된 파일 경로. 결과/행이 없으면 빈 문자열 반환.

        처리 흐름:
            1. analysis_result가 비어있으면 경고 출력 후 빈 문자열 반환
            2. filepath 미지정 시 타임스탬프 기반 파일명 자동 생성
            3. 동기화 컬럼(_sync) 생성 (timestamp_sec, rec_frame_id)
            4. 근육 데이터를 long-format 행으로 변환 (type='muscle')
            5. 인대 데이터를 long-format 행으로 변환 (type='ligament')
            6. DictWriter로 CSV 저장
        """
        if not analysis_result:
            print("[DataExporter] 분석 결과가 없습니다.")
            return ""

        if filepath is None:
            filepath = self._generate_filename('analysis', 'csv')

        rows = []
        # 모든 행에 공통으로 붙는 동기화 컬럼 (프레임 파일과 1:1 매핑)
        # timestamp_sec이 None이면 빈 문자열로 처리하여 CSV에서 구분 가능
        _sync = {
            'timestamp_sec': round(timestamp_sec, 4) if timestamp_sec is not None else '',
            'rec_frame_id':  rec_frame_id if rec_frame_id is not None else '',
        }

        # 근육 데이터: peak(최대)와 mean(평균) 스트레스를 모두 포함
        for mr in analysis_result.get('muscle_risks', []):
            rows.append({
                **_sync,
                'type': 'muscle',
                'name': mr['muscle_name'],
                'display_name': mr['display_name'],
                'peak_value': mr['peak_stress_kPa'],
                'mean_value': mr['mean_stress_kPa'],
                'risk_level': mr['risk_level'],
                # fatigue_index: 없으면 0으로 기본값 처리 (구버전 결과 호환)
                'fatigue_index': mr.get('fatigue_index', 0),
            })

        # 인대 데이터: peak 변형률만 있고 mean은 없으므로 mean_value=0으로 패딩
        for lr in analysis_result.get('ligament_risks', []):
            rows.append({
                **_sync,
                'type': 'ligament',
                'name': lr['ligament_name'],
                'display_name': lr['display_name'],
                'peak_value': lr['peak_strain_pct'],
                # 인대는 mean 변형률을 계산하지 않으므로 0으로 채움 (스키마 통일)
                'mean_value': 0,
                'risk_level': lr['strain_risk'],
                # 인대는 피로 지수 개념이 없으므로 0으로 채움
                'fatigue_index': 0,
            })

        if not rows:
            return ""

        headers = list(rows[0].keys())
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

        print(f"[DataExporter] 분석 CSV 저장: {filepath}")
        return filepath

    def plot_angles(self, record_data: List[Dict], filepath: str = None) -> str:
        """
        관절 각도 시계열 차트를 PNG로 생성합니다.

        각 관절에 대해 서브플롯을 생성하고, x축은 공유하여 시간 동기화를 쉽게 합니다.
        비GUI 서버 환경(Agg 백엔드)에서도 동작합니다.

        Parameters
        ----------
        record_data : List[Dict]
            녹화 데이터 (export_csv와 동일한 입력)
        filepath : str, optional
            저장 경로. None이면 타임스탬프 기반 파일명으로 자동 생성.

        Returns
        -------
        str
            저장된 PNG 파일 경로. matplotlib 미설치 또는 데이터 없으면 빈 문자열 반환.

        처리 흐름:
            1. matplotlib 임포트 (실패 시 경고 후 빈 문자열 반환)
            2. record_data가 비어있으면 빈 문자열 반환
            3. filepath 미지정 시 타임스탬프 기반 파일명 자동 생성
            4. '_Angle'로 끝나는 컬럼을 관절 각도 컬럼으로 식별
            5. 관절 수만큼 서브플롯 생성 (sharex=True로 x축 공유)
            6. 각 서브플롯에 각도 시계열 플롯
            7. PNG 저장 후 figure 닫기 (메모리 누수 방지)
        """
        try:
            import matplotlib
            # Agg: 비GUI 백엔드. 디스플레이 없는 서버 환경에서도 차트 저장 가능
            matplotlib.use('Agg')  # 비GUI 백엔드
            import matplotlib.pyplot as plt
        except ImportError:
            print("[DataExporter] matplotlib가 설치되지 않았습니다.")
            return ""

        if not record_data:
            return ""

        if filepath is None:
            filepath = self._generate_filename('angles_chart', 'png')

        # 시간 배열 추출: x축 기준이 되는 시간 값 (초 단위)
        times = [r['time'] for r in record_data]

        # 관절별 각도 추출: '_Angle'로 끝나되 '_conf'(신뢰도 컬럼)는 제외
        angle_names = [k for k in record_data[0].keys()
                       if k.endswith('_Angle') and not k.endswith('_conf')]

        # 관절 수만큼 서브플롯 생성, sharex=True: 줌/패닝 시 모든 서브플롯이 동기화
        fig, axes = plt.subplots(len(angle_names), 1, figsize=(12, 3 * len(angle_names)),
                                 sharex=True)
        # 관절이 1개일 때 axes가 리스트가 아닌 단일 Axes 객체이므로 리스트로 감쌈
        if len(angle_names) == 1:
            axes = [axes]

        # 관절별 색상 순환 팔레트 (Material Design 색상계)
        colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63', '#9C27B0', '#00BCD4']

        for i, name in enumerate(angle_names):
            values = [r.get(name, 0) for r in record_data]
            # JOINT_LABELS에서 사람이 읽기 좋은 레이블을 가져옴 (없으면 컬럼명 그대로 사용)
            label = JOINT_LABELS.get(name, name)
            # 색상 순환: 관절 수가 팔레트 크기를 넘어도 모듈로 연산으로 자동 반복
            color = colors[i % len(colors)]

            axes[i].plot(times, values, color=color, linewidth=1.5, label=label)
            axes[i].set_ylabel(f'{label} (deg)')
            axes[i].legend(loc='upper right')
            axes[i].grid(True, alpha=0.3)
            # y축 범위를 0~200도로 고정하여 모든 서브플롯의 스케일을 통일
            axes[i].set_ylim(0, 200)

        axes[-1].set_xlabel('Time (s)')
        fig.suptitle('Joint Angle Time Series (Dual Camera Fused)', fontsize=14)
        plt.tight_layout()
        # dpi=150: 화면 표시와 인쇄 모두에 적합한 해상도 (72dpi 화면 기준 약 2배)
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        # figure를 명시적으로 닫아 matplotlib의 메모리 누수 방지
        plt.close(fig)

        print(f"[DataExporter] 각도 차트 저장: {filepath}")
        return filepath

    def plot_muscle_stress(self, analysis_result: Dict, filepath: str = None) -> str:
        """
        근육 스트레스 수평 바 차트를 PNG로 생성합니다.

        각 근육의 peak_stress_kPa를 수평 막대로 표시하고,
        위험도 임계값을 수직 점선으로 오버레이합니다.

        Parameters
        ----------
        analysis_result : Dict
            생체역학 분석 결과 (muscle_risks 키 필수)
        filepath : str, optional
            저장 경로. None이면 타임스탬프 기반 파일명으로 자동 생성.

        Returns
        -------
        str
            저장된 PNG 파일 경로. matplotlib 미설치 또는 결과 없으면 빈 문자열 반환.

        처리 흐름:
            1. matplotlib 임포트 (실패 시 경고 후 빈 문자열 반환)
            2. analysis_result 또는 muscle_risks 없으면 빈 문자열 반환
            3. filepath 미지정 시 타임스탬프 기반 파일명 자동 생성
            4. 근육별 display_name, peak 값, 위험 등급 추출
            5. 위험 등급별 색상 매핑
            6. 수평 막대 차트 생성 + 임계값 수직 점선 오버레이
            7. PNG 저장 후 figure 닫기
        """
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except ImportError:
            print("[DataExporter] matplotlib가 설치되지 않았습니다.")
            return ""

        if not analysis_result or 'muscle_risks' not in analysis_result:
            return ""

        if filepath is None:
            filepath = self._generate_filename('muscle_stress', 'png')

        muscle_risks = analysis_result['muscle_risks']
        # display_name: 사람이 읽기 좋은 근육 이름 (예: '대퇴사두근')
        names = [mr['display_name'] for mr in muscle_risks]
        peak_values = [mr['peak_stress_kPa'] for mr in muscle_risks]
        risk_levels = [mr['risk_level'] for mr in muscle_risks]

        # 위험도별 색상: 초록(정상) → 노랑(경고) → 빨강(위험) 순으로 직관적 배색
        risk_color_map = {
            'Normal': '#4CAF50', 'Low': '#8BC34A', 'Medium': '#FF9800',
            'High': '#FF5722', 'Critical': '#F44336',
        }
        # 매핑에 없는 위험 등급은 회색으로 표시 (미지 등급 방어 처리)
        colors = [risk_color_map.get(r, '#9E9E9E') for r in risk_levels]

        fig, ax = plt.subplots(figsize=(10, 6))
        # barh: 수평 막대 차트. 근육 이름 레이블을 y축에 표시하기 위해 수평 방향 선택
        bars = ax.barh(names, peak_values, color=colors, edgecolor='white', linewidth=0.5)

        # 임계값 표시선: 각 위험 등급의 경계값을 점선으로 표시
        # 100 kPa = Low 등급 경계, 250 kPa = Medium 등급 경계, 400 kPa = High 등급 경계
        ax.axvline(x=100, color='green', linestyle='--', alpha=0.5, label='Low (100 kPa)')
        ax.axvline(x=250, color='orange', linestyle='--', alpha=0.5, label='Medium (250 kPa)')
        ax.axvline(x=400, color='red', linestyle='--', alpha=0.5, label='High (400 kPa)')

        ax.set_xlabel('Peak Muscle Stress (kPa)')
        ax.set_title('Muscle Stress Analysis')
        ax.legend(loc='lower right')
        ax.grid(True, axis='x', alpha=0.3)

        plt.tight_layout()
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close(fig)

        print(f"[DataExporter] 근육 스트레스 차트 저장: {filepath}")
        return filepath

    def plot_body_risks(self, analysis_result: Dict, filepath: str = None) -> str:
        """
        부위별 위험도 수평 바 차트를 PNG로 생성합니다.

        각 신체 부위의 risk_score(0~4)를 수평 막대로 표시하고,
        막대 끝에 risk_level 레이블을 텍스트로 추가합니다.

        Parameters
        ----------
        analysis_result : Dict
            생체역학 분석 결과 (body_risks 키 필수)
        filepath : str, optional
            저장 경로. None이면 타임스탬프 기반 파일명 자동 생성.

        Returns
        -------
        str
            저장된 PNG 파일 경로. matplotlib 미설치 또는 결과 없으면 빈 문자열 반환.

        처리 흐름:
            1. matplotlib 임포트 (실패 시 경고 후 빈 문자열 반환)
            2. analysis_result 또는 body_risks 없으면 빈 문자열 반환
            3. filepath 미지정 시 타임스탬프 기반 파일명 자동 생성
            4. 부위별 이름, risk_score, risk_level 추출
            5. 위험 등급별 색상 매핑
            6. 수평 막대 차트 생성 + 막대 끝에 위험 등급 텍스트 추가
            7. x축 범위를 0~5로 고정하고 RISK_LEVELS로 눈금 레이블 설정
            8. PNG 저장 후 figure 닫기
        """
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except ImportError:
            print("[DataExporter] matplotlib가 설치되지 않았습니다.")
            return ""

        if not analysis_result or 'body_risks' not in analysis_result:
            return ""

        if filepath is None:
            filepath = self._generate_filename('body_risks', 'png')

        body_risks = analysis_result['body_risks']
        regions = list(body_risks.keys())
        # risk_score: 0(Normal)~4(Critical) 정수값으로 위험 수준을 수치화
        scores = [body_risks[r]['risk_score'] for r in regions]
        risk_levels_list = [body_risks[r]['risk_level'] for r in regions]

        # 위험 등급별 색상: 근육 스트레스 차트와 동일한 팔레트로 일관성 유지
        risk_color_map = {
            'Normal': '#4CAF50', 'Low': '#8BC34A', 'Medium': '#FF9800',
            'High': '#FF5722', 'Critical': '#F44336',
        }
        colors = [risk_color_map.get(r, '#9E9E9E') for r in risk_levels_list]

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(regions, scores, color=colors, edgecolor='white', linewidth=0.5)

        # 레벨 라벨: 각 막대 오른쪽 끝에 위험 등급 텍스트 표시
        # bar.get_width(): 막대 길이(= risk_score), bar.get_y(): 막대 y 시작점
        for bar, level in zip(bars, risk_levels_list):
            ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                    level, va='center', fontsize=10)

        ax.set_xlabel('Risk Score (0-4)')
        # x축 범위를 5까지 여유 있게 설정하여 레이블 텍스트가 잘리지 않도록 함
        ax.set_xlim(0, 5)
        ax.set_title('Body Region Risk Assessment')
        # x축 눈금을 0~4 정수로 설정하고 RISK_LEVELS 문자열로 레이블링
        ax.set_xticks(range(5))
        ax.set_xticklabels(RISK_LEVELS)
        ax.grid(True, axis='x', alpha=0.3)

        plt.tight_layout()
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close(fig)

        print(f"[DataExporter] 부위별 위험도 차트 저장: {filepath}")
        return filepath

    def extract_frames(self,
                       video_path: str,
                       frame_ids: Optional[List[int]] = None,
                       interval: Optional[int] = None,
                       output_subdir: str = None) -> str:
        """
        녹화 영상에서 지정한 frame_id에 해당하는 프레임을 PNG로 추출합니다.

        CSV의 frame_id와 영상 프레임 번호가 1:1 대응되므로
        원하는 frame_id 목록을 그대로 넘기면 됩니다.

        Parameters
        ----------
        video_path : str
            recording_*.mp4 경로
        frame_ids : List[int], optional
            추출할 frame_id 목록. None이면 interval 기준으로 자동 생성.
        interval : int, optional
            몇 프레임마다 추출할지. None이면 실제 fps 기준 1초 간격.
        output_subdir : str, optional
            저장 폴더명. None이면 타임스탬프 기반으로 자동 생성.

        Returns
        -------
        str
            저장 폴더 경로. 영상 열기 실패 시 빈 문자열 반환.

        처리 흐름:
            1. cv2.VideoCapture로 영상 열기 (실패 시 빈 문자열 반환)
            2. 전체 프레임 수와 FPS 읽기
            3. frame_ids 미지정 시 interval 기준으로 프레임 번호 리스트 자동 생성
               (interval 미지정 시 1초 간격 = int(fps) 프레임 간격)
            4. 저장 폴더 생성
            5. 정렬된 frame_id 순서로 순회하며 프레임 추출 및 PNG 저장
               (파일명에 frame_id와 초 단위 timestamp 포함)
            6. 영상 자원 해제 후 저장 폴더 경로 반환
        """
        # OpenCV를 로컬 임포트하여 미설치 환경에서 모듈 임포트 자체는 성공하도록 함
        import cv2 as _cv2

        cap = _cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[FrameExtractor] 영상 열기 실패: {video_path}")
            return ""

        total = int(cap.get(_cv2.CAP_PROP_FRAME_COUNT))
        # FPS가 0이면 기본값 30.0으로 대체 (손상된 메타데이터 방어 처리)
        fps   = cap.get(_cv2.CAP_PROP_FPS) or 30.0

        # frame_ids 미지정 → interval 기준으로 자동 생성
        # interval 미지정 시 1초 간격(= int(fps) 프레임)으로 설정하되, 최소 1 보장
        if frame_ids is None:
            step = interval if interval is not None else max(1, int(fps))
            frame_ids = list(range(0, total, step))

        # 저장 폴더: 미지정 시 타임스탬프 기반 폴더명 자동 생성
        if output_subdir is None:
            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_subdir = f'frames_{ts}'
        out_dir = os.path.join(self._output_dir, output_subdir)
        os.makedirs(out_dir, exist_ok=True)

        saved = 0
        # set()으로 중복 제거, sorted()로 순차 탐색하여 VideoCapture seek 횟수 최소화
        for fid in sorted(set(frame_ids)):
            # 유효 범위 밖의 frame_id는 스킵 (음수 또는 총 프레임 수 초과)
            if fid < 0 or fid >= total:
                continue
            # CAP_PROP_POS_FRAMES: 다음에 읽을 프레임 번호를 지정 (0-indexed)
            cap.set(_cv2.CAP_PROP_POS_FRAMES, fid)
            ok, img = cap.read()
            if not ok:
                continue
            # 파일명: frame_XXXXX_t{timestamp_sec}.png
            # t_sec: 프레임 번호를 FPS로 나눠 비디오 내 경과 시간으로 변환
            t_sec = round(fid / fps, 3)
            fname = os.path.join(out_dir, f'frame_{fid:05d}_t{t_sec:.3f}s.png')
            _cv2.imwrite(fname, img)
            saved += 1

        # VideoCapture 자원 해제 (파일 핸들 누수 방지)
        cap.release()
        print(f"[FrameExtractor] {saved}장 저장 완료 → {out_dir}")
        return out_dir

    def export_all(self, record_data: List[Dict], analysis_result: Optional[Dict],
                   rec_frame_id: int = None,
                   rec_elapsed: float = None) -> Dict[str, str]:
        """
        모든 데이터를 한 번에 내보냅니다.

        녹화 데이터와 분석 결과를 각각 CSV로 저장하고 Matplotlib 차트를 생성합니다.
        각 데이터의 유무를 확인하여 가능한 내보내기만 수행합니다.

        Parameters
        ----------
        record_data : List[Dict]
            녹화 데이터 (AngleFusionEngine.stop_recording() 반환값).
            None 또는 빈 리스트이면 관절 CSV와 각도 차트 생성 건너뜀.
        analysis_result : Dict
            분석 결과 (BiomechEngine.get_latest_result() 반환값).
            None이면 분석 CSV와 근육/위험도 차트 생성 건너뜀.
        rec_frame_id : int, optional
            녹화 종료 시점의 rec_frame_id.
            analysis_*.csv의 동기화 컬럼에 기록됨.
        rec_elapsed : float, optional
            녹화 종료 시점의 timestamp_sec (초).
            analysis_*.csv의 동기화 컬럼에 기록됨.

        Returns
        -------
        Dict[str, str]
            {파일종류: 저장경로} 딕셔너리.
            생성된 파일만 포함됨 (실패한 항목은 포함되지 않음).

        처리 흐름:
            1. record_data가 있으면: 관절 CSV 저장 + 각도 차트 생성
            2. analysis_result가 있으면: 분석 CSV 저장 + 근육 스트레스 차트 + 부위 위험도 차트 생성
            3. 결과 딕셔너리 및 저장된 파일 목록 출력
        """
        results = {}

        if record_data:
            results['joint_angles'] = self.export_csv(record_data)
            results['angles_chart'] = self.plot_angles(record_data)

        if analysis_result:
            results['analysis_csv'] = self.export_analysis_csv(
                analysis_result,
                rec_frame_id=rec_frame_id,
                timestamp_sec=rec_elapsed,
            )
            results['muscle_chart'] = self.plot_muscle_stress(analysis_result)
            results['risk_chart'] = self.plot_body_risks(analysis_result)

        print(f"\n[DataExporter] 총 {len(results)}개 파일 내보내기 완료:")
        for key, path in results.items():
            if path:
                print(f"  {key}: {path}")

        return results
