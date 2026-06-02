"""
angle_fusion.py - 듀얼 카메라 신뢰도 가중 퓨전 엔진 (핵심 신규 모듈)
======================================================================

[파일 역할]
이 파일은 2대의 카메라로부터 독립적으로 추출된 관절 각도(angle)를
각 카메라의 신뢰도(visibility) 기반 가중 평균(weighted average)으로
퓨전(fusion)하여 최종 관절 각도를 산출하는 핵심 모듈입니다.

전체 시스템에서의 위치:
    - 입력: pose_analyzer.py(카메라별 관절 각도 + visibility 딕셔너리)
    - 출력: 퓨전+스무딩된 최종 관절 각도 딕셔너리
    - 하위 소비자: BiomechEngine(생체역학 분석), 녹화/저장 파이프라인

정확도 향상 원리:
    1단계 - 양측(Bilateral) 퓨전:
        각 카메라 내에서 left/right 관절을 가중 평균 (pose_analyzer.py에서 처리)

    2단계 - 카메라간(Inter-Camera) 퓨전:
        카메라 1과 카메라 2의 같은 관절 각도를 visibility 가중 평균
        수식: fused = w1 * angle_cam1 + w2 * angle_cam2
              w1 = vis1 / (vis1 + vis2 + epsilon)

    3단계 - 이동 평균 스무딩:
        퓨전된 각도에 N프레임 이동 평균을 적용하여 프레임간 노이즈 제거

추가 기능:
    - 롤링 버퍼 (deque, 60프레임): 생체역학 분석용 시계열 데이터 유지
    - 녹화 기능: 전체 세션의 퓨전 결과를 메모리에 저장

[주요 클래스]
    AngleFusionEngine
        - 2대 카메라 관절 각도 퓨전, 스무딩, 롤링 버퍼 관리, 녹화 기능 제공

[주요 함수/메서드]
    AngleFusionEngine.fuse()        : 카메라간 퓨전 + 스무딩 수행, 핵심 메서드
    AngleFusionEngine.get_window_data()  : 생체역학 분석용 시계열 데이터 반환
    AngleFusionEngine.get_latest()       : 최신 퓨전 결과 및 confidence 반환
    AngleFusionEngine.start_recording()  : 녹화 시작
    AngleFusionEngine.stop_recording()   : 녹화 중지 및 데이터 반환
    AngleFusionEngine.get_recording_data(): 녹화 중 데이터 조회
    AngleFusionEngine.get_stats()        : 내부 통계 반환

[입력/출력]
    입력:
        angles_cam1, vis_cam1: 카메라1의 관절명→각도/visibility 딕셔너리
        angles_cam2, vis_cam2: 카메라2의 관절명→각도/visibility 딕셔너리 (선택)
    출력:
        Dict[str, float]: 관절명→최종 퓨전+스무딩 각도 딕셔너리
        None: 양쪽 카메라 모두 관절 미검출 시

사용 예시:
    engine = AngleFusionEngine()
    fused = engine.fuse(angles_cam1, vis_cam1, angles_cam2, vis_cam2)
    # fused: {'Knee_Angle': 142.5, 'Hip_Angle': 165.3, ...}
    window = engine.get_window_data()  # 생체역학 분석용 시계열
"""

import time
import numpy as np
from collections import deque
from typing import Dict, Optional, List, Tuple

# config 모듈에서 롤링 윈도우 크기, 스무딩 윈도우, 관절 레이블 등의 설정값을 가져옴
from config import (
    ROLLING_WINDOW_SIZE, SMOOTHING_WINDOW,
    JOINT_LABELS,
)


class AngleFusionEngine:
    """
    듀얼 카메라 관절 각도 퓨전 엔진.

    2대 카메라의 관절 각도를 visibility 가중 평균으로 퓨전하고,
    이동 평균 스무딩을 적용하여 최종 관절 각도를 산출합니다.

    [클래스 역할]
    - 카메라 1 / 카메라 2의 관절 각도를 프레임마다 통합
    - 신뢰도(visibility)에 비례한 가중치로 두 카메라 값을 혼합
    - 이동 평균(Moving Average)으로 시계열 노이즈 평탄화
    - 생체역학 분석 엔진(BiomechEngine)에 전달할 롤링 버퍼 유지
    - 세션 전체 또는 구간별 녹화 데이터 수집

    Attributes
    ----------
    frame_count : int
        fuse() 호출 성공 횟수 (처리된 프레임 수).
        외부에서 진행 상황을 모니터링할 때 사용.
    is_recording : bool
        현재 녹화 중인지 여부.
        True이면 fuse() 호출 시마다 _record_data에 결과가 누적됨.

    사용 예시
    ---------
    >>> engine = AngleFusionEngine(smoothing_window=5, rolling_window_size=60)
    >>> fused = engine.fuse(
    ...     angles_cam1={'Knee_Angle': 140.0},
    ...     vis_cam1={'Knee_Angle': 0.9},
    ...     angles_cam2={'Knee_Angle': 145.0},
    ...     vis_cam2={'Knee_Angle': 0.7},
    ... )
    >>> print(fused)  # {'Knee_Angle': 142.1875}  (visibility 가중 평균)
    """

    def __init__(self, smoothing_window=None, rolling_window_size=None):
        """
        AngleFusionEngine 초기화.

        config 기본값을 사용하되, 인자로 덮어쓸 수 있습니다.
        테스트 환경에서 작은 윈도우를 지정하거나,
        고속 카메라 환경에서 더 큰 스무딩을 적용할 때 사용합니다.

        Parameters
        ----------
        smoothing_window : int, optional
            이동 평균 윈도우 크기. None이면 config 기본값(SMOOTHING_WINDOW) 사용.
            클수록 부드럽지만 반응이 느려짐.
        rolling_window_size : int, optional
            롤링 버퍼 크기 (프레임 수). None이면 config 기본값(ROLLING_WINDOW_SIZE) 사용.
            생체역학 분석에 사용할 시계열 길이를 결정함.
        """
        # 인자가 없으면 config 설정값을 그대로 사용 (or 연산자로 Falsy 값 대체)
        self._smooth_n = smoothing_window or SMOOTHING_WINDOW
        self._window_size = rolling_window_size or ROLLING_WINDOW_SIZE

        # 이동 평균용 히스토리 버퍼 (관절별)
        # {angle_name: deque(maxlen=smooth_n)}
        # 관절이 처음 등장할 때 동적으로 생성되므로 초기에는 빈 딕셔너리
        self._smooth_buffers: Dict[str, deque] = {}

        # 생체역학 분석용 롤링 윈도우 (시계열)
        # {'time': deque, 'joints': {name: deque}}
        # maxlen으로 자동 오래된 데이터 삭제 (FIFO 방식의 슬라이딩 윈도우)
        self._rolling_time = deque(maxlen=self._window_size)
        self._rolling_joints: Dict[str, deque] = {}

        # 녹화 데이터
        # _recording이 True일 때만 _record_data에 프레임 데이터가 누적됨
        self._recording = False
        self._record_data: List[Dict] = []
        self._recording_start_mono: float = 0.0   # monotonic 기준 녹화 시작 시각
        self._rec_frame_count: int = 0             # 녹화 시작부터 0-indexed 프레임 카운터

        # 처리 프레임 수 카운터 (fuse() 성공 시 1씩 증가)
        self._frame_count = 0
        # 엔진 시작 절대 시각 (세션 경과 시간 계산 기준)
        self._start_time = time.time()

        # 최신 퓨전 결과 캐시: get_latest()로 재계산 없이 즉시 반환
        self._latest_fused: Optional[Dict[str, float]] = None
        self._latest_confidence: Optional[Dict[str, float]] = None

    @property
    def frame_count(self) -> int:
        """처리된 프레임 수."""
        return self._frame_count

    @property
    def is_recording(self) -> bool:
        """녹화 중 여부."""
        return self._recording

    def fuse(self,
             angles_cam1: Optional[Dict[str, float]],
             vis_cam1: Optional[Dict[str, float]],
             angles_cam2: Optional[Dict[str, float]] = None,
             vis_cam2: Optional[Dict[str, float]] = None,
             ) -> Optional[Dict[str, float]]:
        """
        2대 카메라의 관절 각도를 visibility 가중 평균으로 퓨전합니다.

        한 문장 요약:
            카메라별 관절 각도를 visibility 비례 가중치로 퓨전하고,
            이동 평균 스무딩 후 롤링 버퍼에 저장하는 핵심 처리 메서드.

        [처리 흐름]
        1. 조기 반환: 두 카메라 모두 미검출이면 None 반환
        2. 카메라간 퓨전: 관절별로 visibility 가중 평균 계산
           - 양쪽 유효: w1*a1 + w2*a2 (visibility 비례 가중치)
           - 한쪽만 유효: 유효한 값을 그대로 사용
        3. 이동 평균 스무딩: 최근 N프레임 평균으로 떨림(jitter) 제거
        4. 롤링 버퍼 갱신: 생체역학 분석용 시계열 데이터 업데이트
        5. 녹화 처리: 녹화 중이면 타임스탬프 포함 레코드를 _record_data에 추가
        6. 캐시 및 카운터 업데이트

        Parameters
        ----------
        angles_cam1 : Optional[Dict[str, float]]
            카메라 1의 관절명→각도 딕셔너리.
            None이면 해당 프레임에서 카메라 1이 관절을 검출하지 못한 것.
        vis_cam1 : Optional[Dict[str, float]]
            카메라 1의 관절명→visibility 딕셔너리 (값 범위: 0.0~1.0).
            visibility가 높을수록 해당 카메라의 각도 신뢰도가 높음.
        angles_cam2 : Optional[Dict[str, float]]
            카메라 2의 관절명→각도 딕셔너리.
            None이면 단일 카메라 모드로 동작(카메라 1 값만 사용).
        vis_cam2 : Optional[Dict[str, float]]
            카메라 2의 관절명→visibility 딕셔너리.

        Returns
        -------
        Optional[Dict[str, float]]
            관절명→퓨전+스무딩된 최종 각도 딕셔너리.
            두 카메라 모두 미검출이면 None 반환.
        """
        # 두 카메라 모두 미검출 → None
        # 처리할 데이터 자체가 없으므로 조기 반환하여 불필요한 연산 방지
        if angles_cam1 is None and angles_cam2 is None:
            return None

        # ================================================================
        # 카메라간 퓨전 (Inter-Camera Fusion)
        # ================================================================
        # 수식: fused = w1 * angle1 + w2 * angle2
        #        w1 = vis1 / (vis1 + vis2 + eps)  → 카메라1 신뢰도 비례 가중치
        #        w2 = vis2 / (vis1 + vis2 + eps)  → 카메라2 신뢰도 비례 가중치
        # eps(1e-6)는 두 visibility가 모두 0일 때 0으로 나누는 것을 방지하는 수치 안정화 상수
        # ================================================================
        eps = 1e-6
        fused = {}
        confidence = {}

        # 두 카메라에 존재하는 모든 관절 이름을 합집합으로 수집
        # 한쪽 카메라에만 검출된 관절도 포함하기 위해 set union 사용
        all_joints = set()
        if angles_cam1:
            all_joints.update(angles_cam1.keys())
        if angles_cam2:
            all_joints.update(angles_cam2.keys())

        for joint in all_joints:
            # 각 카메라에서 해당 관절의 각도와 visibility를 추출
            # dict.get()으로 없는 관절은 None/0.0으로 안전하게 처리
            a1 = angles_cam1.get(joint) if angles_cam1 else None
            a2 = angles_cam2.get(joint) if angles_cam2 else None
            # visibility는 각도 값이 None이면 0.0으로 강제 설정 (신뢰도 무효화)
            v1 = vis_cam1.get(joint, 0.0) if vis_cam1 and a1 is not None else 0.0
            v2 = vis_cam2.get(joint, 0.0) if vis_cam2 and a2 is not None else 0.0

            if a1 is not None and a2 is not None:
                # 양쪽 카메라 모두 유효 → 가중 평균
                # w1 = vis1 / (vis1 + vis2 + eps) → 신뢰도 비례 가중치 (합산 1)
                w1 = v1 / (v1 + v2 + eps)
                # w2 = vis2 / (vis1 + vis2 + eps) → 카메라2 가중치
                w2 = v2 / (v1 + v2 + eps)
                # 최종 퓨전 각도: 두 카메라 가중 평균
                fused[joint] = w1 * a1 + w2 * a2
                # confidence: 두 visibility의 산술 평균 (얼마나 잘 보이는지 종합 지표)
                confidence[joint] = (v1 + v2) / 2.0
            elif a1 is not None:
                # 카메라1만 유효 → 카메라1 값 그대로 사용
                fused[joint] = a1
                confidence[joint] = v1
            elif a2 is not None:
                # 카메라2만 유효 → 카메라2 값 그대로 사용
                fused[joint] = a2
                confidence[joint] = v2

        # 퓨전 결과가 하나도 없으면 None 반환 (모든 관절 처리 실패 시)
        if not fused:
            return None

        # ================================================================
        # 이동 평균 스무딩 (Moving Average Smoothing)
        # ================================================================
        # 최근 N프레임의 퓨전 결과를 평균하여 프레임간 떨림(jitter) 제거
        # 갑작스러운 이상치 각도가 최종 출력에 미치는 영향을 줄이는 효과
        # ================================================================
        smoothed = {}
        for joint, val in fused.items():
            # 새 관절이 등장하면 해당 관절의 스무딩 버퍼를 동적으로 생성
            # maxlen=smooth_n으로 자동으로 오래된 값은 밀려남 (FIFO)
            if joint not in self._smooth_buffers:
                self._smooth_buffers[joint] = deque(maxlen=self._smooth_n)
            # 현재 프레임의 퓨전 값을 버퍼에 추가
            self._smooth_buffers[joint].append(val)
            # 버퍼에 쌓인 최근 N개 값의 평균을 최종 스무딩 결과로 사용
            smoothed[joint] = float(np.mean(self._smooth_buffers[joint]))

        # ================================================================
        # 롤링 윈도우에 저장 (생체역학 분석용)
        # ================================================================
        # 세션 시작 시각(_start_time) 기준 경과 시간을 타임스탬프로 기록
        current_time = time.time() - self._start_time
        self._rolling_time.append(current_time)
        for joint, val in smoothed.items():
            # 새 관절 등장 시 롤링 버퍼도 동적 생성
            if joint not in self._rolling_joints:
                self._rolling_joints[joint] = deque(maxlen=self._window_size)
            # 스무딩된 최종 값을 롤링 버퍼에 추가 (maxlen 초과 시 가장 오래된 값 자동 삭제)
            self._rolling_joints[joint].append(val)

        # 녹화 중이면 데이터 저장
        if self._recording:
            # monotonic 클럭으로 녹화 시작 후 경과 시간 계산 (시스템 시각 변경에 무관)
            elapsed = time.monotonic() - self._recording_start_mono
            record = {
                'timestamp_sec': round(elapsed, 4),       # 녹화 시작 기준 0.000…
                'rec_frame_id':  self._rec_frame_count,   # 영상 프레임 번호와 1:1
                'time':          current_time,            # 세션 기준 (하위 호환)
                'frame':         self._frame_count,       # 절대 카운터 (하위 호환)
            }
            # 스무딩된 관절 각도 값을 레코드에 병합 (관절명이 키로 들어감)
            record.update(smoothed)
            # confidence도 저장
            # 각 관절의 신뢰도를 '{관절명}_conf' 키로 별도 저장하여 품질 추적 가능
            for joint, conf in confidence.items():
                record[f'{joint}_conf'] = conf
            self._record_data.append(record)
            # 녹화 내 프레임 번호 증가 (0부터 시작하는 영상 프레임 인덱스)
            self._rec_frame_count += 1

        # 최신 결과를 캐시에 저장 (get_latest() 호출 시 재계산 없이 반환)
        self._latest_fused = smoothed
        self._latest_confidence = confidence
        # 전체 처리 프레임 카운터 증가 (성공적으로 퓨전이 완료된 경우에만 증가)
        self._frame_count += 1

        return smoothed

    def get_window_data(self) -> Optional[Dict]:
        """
        생체역학 분석용 롤링 윈도우 데이터를 반환합니다.

        한 문장 요약:
            내부 롤링 버퍼의 시계열 데이터를 numpy 배열로 변환하여 반환.

        [처리 흐름]
        1. 데이터 충분성 검사: 타임스탬프가 2개 미만이면 None 반환
        2. 타임스탬프 배열 생성: deque → numpy 1D 배열
        3. 관절별 배열 생성: 타임스탬프와 길이가 일치하는 관절만 포함
        4. 관절 데이터가 없으면 None 반환, 있으면 dict 반환

        BiomechEngine.submit_analysis()에 전달할 수 있는 형식으로
        시계열 데이터를 변환합니다.

        Returns
        -------
        Optional[Dict]
            {'time': np.ndarray, 'joints': {name: np.ndarray}}
            형식의 딕셔너리. 데이터가 부족하면 None.
        """
        # 최소 2개 이상의 타임스탬프가 있어야 시계열 분석 의미가 있음
        # (1개로는 속도/가속도 등 시간 미분 불가)
        if len(self._rolling_time) < 2:
            return None

        # deque를 numpy 배열로 변환 (생체역학 분석 연산에 필요)
        time_arr = np.array(self._rolling_time)
        joints = {}
        for name, buf in self._rolling_joints.items():
            # 타임스탬프 배열과 길이가 동일한 관절 버퍼만 포함
            # 길이 불일치 시 인덱스 오류가 발생하므로 안전하게 제외
            if len(buf) == len(self._rolling_time):
                joints[name] = np.array(buf)

        # 유효한 관절 데이터가 없으면 분석 불가
        if not joints:
            return None

        return {'time': time_arr, 'joints': joints}

    def get_latest(self) -> Tuple[Optional[Dict[str, float]], Optional[Dict[str, float]]]:
        """
        최신 퓨전 결과와 confidence를 반환합니다.

        한 문장 요약:
            fuse() 재호출 없이 마지막 프레임의 퓨전 결과를 즉시 반환.

        [활용]
        - UI 렌더링 루프에서 매 프레임 fuse() 없이 최신 값 조회 시
        - 두 값(각도, 신뢰도)을 동시에 필요로 하는 외부 모듈에서 사용

        Returns
        -------
        Tuple[Optional[Dict], Optional[Dict]]
            첫 번째 요소: 퓨전+스무딩된 관절 각도 딕셔너리 (또는 None)
            두 번째 요소: 관절별 confidence 딕셔너리 (또는 None)
        """
        return self._latest_fused, self._latest_confidence

    def start_recording(self):
        """
        녹화 시작. 기존 데이터 초기화.

        [처리 흐름]
        1. _recording 플래그를 True로 설정
        2. 이전 녹화 데이터 초기화
        3. monotonic 타이머로 녹화 시작 시각 기록
        4. 녹화 내 프레임 카운터를 0으로 초기화
        """
        self._recording = True
        # 새 녹화 시작 시 이전 세션 데이터를 초기화하여 메모리 해제
        self._record_data = []
        # monotonic 클럭 사용: OS 시각 변경(예: NTP 동기화)에 영향받지 않는 안정적인 타이머
        self._recording_start_mono = time.monotonic()
        # 녹화 구간 내 프레임 인덱스를 0부터 다시 시작
        self._rec_frame_count = 0
        print("[AngleFusion] 녹화 시작")

    def stop_recording(self) -> List[Dict]:
        """
        녹화 중지 및 데이터 반환.

        [처리 흐름]
        1. _recording 플래그를 False로 설정 (이후 fuse() 호출부터 저장 중단)
        2. 누적된 _record_data의 복사본 반환 (원본 유지로 안전성 확보)

        Returns
        -------
        List[Dict]
            녹화된 프레임별 데이터 리스트.
            각 원소는 {'timestamp_sec', 'rec_frame_id', 'time', 'frame',
                       <관절명>, <관절명>_conf, ...} 형식의 딕셔너리.
        """
        self._recording = False
        # list()로 복사본 반환 → 외부에서 수정해도 내부 _record_data에 영향 없음
        data = list(self._record_data)
        print(f"[AngleFusion] 녹화 중지 ({len(data)} 프레임)")
        return data

    def get_recording_data(self) -> List[Dict]:
        """
        현재까지 녹화된 데이터 반환 (녹화 중단 없이).

        [활용]
        - 녹화 중 중간 저장(checkpoint) 또는 실시간 미리보기 시 사용
        - stop_recording()과 달리 녹화 상태를 변경하지 않음

        Returns
        -------
        List[Dict]
            현재까지 누적된 녹화 데이터의 복사본 리스트.
        """
        return list(self._record_data)

    def get_stats(self) -> Dict:
        """
        퓨전 엔진 통계 정보 반환.

        한 문장 요약:
            엔진 내부 상태를 진단/모니터링용 딕셔너리로 반환.

        [활용]
        - 성능 모니터링 대시보드, 로그 기록
        - 단위 테스트에서 내부 상태 검증

        Returns
        -------
        Dict
            다음 키를 포함하는 딕셔너리:
            - 'frame_count'   : 총 처리 프레임 수 (int)
            - 'buffer_size'   : 현재 롤링 버퍼에 쌓인 프레임 수 (int)
            - 'recording'     : 현재 녹화 중 여부 (bool)
            - 'record_frames' : 현재 녹화 세션에서 저장된 프레임 수 (int)
            - 'elapsed'       : 엔진 시작 후 경과 시간 (float, 초)
        """
        return {
            'frame_count': self._frame_count,
            'buffer_size': len(self._rolling_time),
            'recording': self._recording,
            'record_frames': len(self._record_data),
            'elapsed': time.time() - self._start_time,
        }
