"""
biomech_engine.py - Hill-type 근육 모델 + 인대 모델 + 비동기 분석 엔진
======================================================================

[전체 시스템에서의 역할]
    이 파일은 관절 각도 시계열 데이터를 받아 근육/인대의 생체역학적 상태를
    수치 시뮬레이션으로 추정하고, 신체 각 부위의 부상 위험도를 산출하는
    핵심 분석 엔진입니다.

    oakd_realtime/biomech_engine.py를 거의 그대로 재사용합니다.
    입력 형식은 angle_fusion.py의 get_window_data() 출력과 동일합니다.

[주요 클래스 및 함수]
    DeGrooteFregly2016Muscle
        - Hill-type 3요소 근육 모델 구현 클래스
        - 능동/수동 힘-길이 곡선, 힘-속도 곡선, 활성화 ODE를 포함
        - simulate() 메서드로 근육 스트레스 시계열 반환

    Blankevoort1991Ligament
        - 3구간 비선형 인대 모델 구현 클래스
        - 이완/전이(toe)/선형 구간 + 점성 감쇠 포함
        - simulate() 메서드로 인대 변형률 및 힘 시계열 반환

    BiomechEngine
        - ThreadPoolExecutor 기반 비동기 분석 래퍼 클래스
        - submit/poll 패턴으로 메인 루프 차단 없이 시뮬레이션 실행

    classify_risk(value, thresholds)
        - 수치값을 임계값 테이블 기준으로 위험도 레벨로 분류하는 헬퍼 함수

    _convert_window_to_scenario(window_data, load_kg, body_mass_kg, task_type)
        - 관절 각도 윈도우 데이터를 시뮬레이션 입력 시나리오로 변환하는 내부 함수

    _run_simulation(scenario)
        - 근육·인대 시뮬레이션 전체를 실행하고 위험도를 집계하는 내부 함수

[입력]
    - angle_fusion.py의 get_window_data()가 반환하는 dict:
        {
            'time': np.ndarray,       # 시간 배열 [초]
            'joints': {
                'joint_name': np.ndarray,  # 관절별 각도 시계열 [deg]
                ...
            }
        }

[출력]
    - BiomechEngine.get_latest_result() 반환값:
        {
            'muscle_risks': [...],    # 근육별 스트레스·위험도 리스트
            'ligament_risks': [...],  # 인대별 변형률·위험도 리스트
            'body_risks': {...},      # 신체 부위별 최대 위험도 dict
            'overall_risk': str,      # 전체 종합 위험 레벨 문자열
            'overall_score': int,     # 전체 위험 점수 (정수 인덱스)
            'timestamp': float,       # 분석 완료 시각 (UNIX timestamp)
        }

[구성요소]
    1. DeGrooteFregly2016Muscle: Hill-type 3요소 근육 모델
       - 수축 요소(CE) + 병렬 탄성(PE) + 직렬 탄성(SE=건)
       - 활성 힘-길이, 수동 힘-길이, 힘-속도 관계
       - 활성화 역학 ODE (De Groote 2016 매끄러운 전환)

    2. Blankevoort1991Ligament: 3구간 비선형 인대 모델
       - 이완/전이(toe)/선형 구간 + 점성 감쇠

    3. BiomechEngine: ThreadPoolExecutor 기반 비동기 분석 래퍼
       - submit/poll 패턴으로 메인 루프 차단 없이 시뮬레이션

참고문헌:
    - De Groote, F., et al. (2016). Annals of Biomedical Engineering, 44(10), 2922-2936.
    - Blankevoort, L., et al. (1991). J. Biomechanics, 24(11), 1019-1031.
    - Hill, A.V. (1938). Proceedings of the Royal Society B, 126(843), 136-195.
"""

# 표준 라이브러리 및 수치 계산 패키지 임포트
import time
import numpy as np
from scipy.integrate import solve_ivp  # 상미분방정식(ODE) 수치 적분기
from concurrent.futures import ThreadPoolExecutor, Future  # 비동기 스레드 실행기
from typing import Optional, Dict

# 프로젝트 설정값 임포트 (근육/인대 파라미터, 관절-근육 매핑, 임계값 등)
from config import (
    ANALYSIS_MAX_WORKERS,        # 분석에 사용할 최대 스레드 수
    MUSCLE_PARAMS, LIGAMENT_PARAMS,   # 근육·인대별 생체역학 파라미터 dict
    ANGLE_TO_MUSCLE, ANGLE_TO_LIGAMENT,  # 관절각도→근육/인대 매핑 테이블
    LOAD_TASK_PROFILES,          # 작업 유형별 부하 프로파일 (짐 들기 등)
    MUSCLE_STRESS_THRESHOLDS, LIGAMENT_STRAIN_THRESHOLDS,  # 위험도 임계값
    RISK_LEVELS, REGION_MAP,     # 위험 레벨 순서 리스트, 근육→신체부위 매핑
    EXCITATION_GAIN, EXCITATION_BASE,  # 흥분도 산출용 게인/기저값
)


# =============================================================================
# DeGrooteFregly2016Muscle - Hill-type 근육 모델
# =============================================================================

class DeGrooteFregly2016Muscle:
    """
    De Groote & Fregly (2016) Hill-type 근육 모델.

    OpenSim 생체역학 소프트웨어의 표준 근육 모델을 구현합니다.
    근섬유의 역학적 특성(힘-길이, 힘-속도, 활성화 역학)을 수학적으로
    모델링하여 관절 움직임으로부터 근육 스트레스를 예측합니다.

    [Hill-type 3요소 모델 구조]
        - 수축 요소(CE, Contractile Element): 능동적으로 힘을 생성하는 근섬유
        - 병렬 탄성 요소(PE, Parallel Elastic): 근육 전체에 병렬로 작용하는 수동 탄성
        - 직렬 탄성 요소(SE, Series Elastic=건): 근섬유와 직렬 연결된 건

    Attributes
    ----------
    name : str
        근육 식별 이름 (예: 'rectus_femoris')
    max_isometric_force : float
        최대 등척성 근력 [N]. 활성화=1, 최적 길이, 속도=0일 때 근육이 낼 수 있는 최대 힘
    optimal_fiber_length : float
        최적 근섬유 길이 [m]. 능동 힘-길이 곡선의 피크 위치
    tendon_slack_length : float
        건 이완 길이 [m]. 건이 힘을 내기 시작하는 임계 길이
    pennation_angle_at_optimal : float
        최적 길이에서 근섬유와 건 사이의 깃각도 [rad]. 힘 전달 효율에 영향
    pcsa : float
        생리학적 횡단면적 [m^2]. 스트레스(Pa) 산출에 사용 (stress = force / pcsa)
    tau_a : float
        활성화 시정수 [s]. 흥분→활성화 전환 속도 (기본값: 0.015 s = 15 ms)
    tau_d : float
        비활성화 시정수 [s]. 활성화→이완 전환 속도 (기본값: 0.060 s = 60 ms)
    fiber_damping : float
        근섬유 점성 감쇠 계수 (기본값: 0.01)

    [사용 예시]
        params = MUSCLE_PARAMS['rectus_femoris']
        muscle = DeGrooteFregly2016Muscle(name='rectus_femoris', **params)
        result = muscle.simulate(time_arr, excitation, nfl_profile, nfv_profile)
        peak_stress_kPa = np.max(result['muscle_stress_kPa'])
    """

    # -------------------------------------------------------------------------
    # 능동적 힘-길이 곡선의 3개 가우시안 피팅 계수
    # De Groote (2016) 논문의 Table 1에서 도출된 값
    # 정규화 근섬유 길이(nfl) 1.0 근방에서 피크를 가지는 종 모양 곡선을 3개의
    # 비대칭 가우시안 합으로 표현
    # -------------------------------------------------------------------------
    _b11, _b21, _b31, _b41 = 0.8150671134243542, 1.055033428970575, 0.162384573599574, 0.063303448465465
    _b12, _b22, _b32, _b42 = 0.433004984392647, 0.716775413397760, -0.029947116970696, 0.200356847296188
    _b13, _b23, _b33, _b43 = 0.1, 1.0, 0.353553390593274, 0.0

    # 수동적 힘-길이 곡선 계수
    # _kPE: 지수 함수의 기울기 파라미터. 값이 클수록 근육이 늘어났을 때 급격히 힘이 증가
    _kPE = 4.0

    # 건 관련 계수 (직렬 탄성 요소 힘-변형률 관계)
    # _c1, _c2, _c3: De Groote 2016의 건 힘-변형률 곡선 파라미터
    _c1, _c2, _c3 = 0.200, 1.0, 0.200

    # 힘-속도 곡선 계수 (역쌍곡사인 기반)
    # De Groote (2016)에서 제안한 역쌍곡사인(arcsinh) 함수 기반 힘-속도 관계
    # 단축(양의 속도): 힘 감소, 신장(음의 속도): 힘 증가 (편심 수축)
    _d1, _d2, _d3, _d4 = -0.3211346127989808, -8.149, -0.374, 0.8825327733249912

    # 정규화 근섬유 길이의 최솟값 (수치 안정성을 위한 하한값)
    MIN_NORM_FIBER_LENGTH = 0.2

    def __init__(self, name, max_isometric_force, optimal_fiber_length,
                 tendon_slack_length, pennation_angle_at_optimal, pcsa, **kwargs):
        """
        Hill-type 근육 모델 인스턴스 생성.

        Parameters
        ----------
        name : str - 근육 이름
        max_isometric_force : float - 최대 등척성 근력 [N]
        optimal_fiber_length : float - 최적 근섬유 길이 [m]
        tendon_slack_length : float - 건 이완 길이 [m]
        pennation_angle_at_optimal : float - 최적 길이에서의 깃각도 [rad]
        pcsa : float - 생리학적 횡단면적 [m^2]

        [처리 흐름]
        1. 생체역학 파라미터를 인스턴스 변수에 저장
        2. 활성화/비활성화 시정수 설정 (근육 반응 속도 결정)
        3. 건 탄성 모델의 비선형 파라미터 _kT 계산
           - _kT = ln((1 + c3) / c1) / 0.049 : 건 힘-변형률 곡선의 곡률 계수
        """
        self.name = name
        self.max_isometric_force = max_isometric_force
        self.optimal_fiber_length = optimal_fiber_length
        self.tendon_slack_length = tendon_slack_length
        self.pennation_angle_at_optimal = pennation_angle_at_optimal
        self.pcsa = pcsa
        self.tau_a = 0.015  # 활성화 시간상수 15ms
        self.tau_d = 0.060  # 비활성화 시간상수 60ms
        self.fiber_damping = 0.01
        self._e0 = 0.6
        # _kT: 건 힘-변형률 곡선의 기울기 계수
        # ln((1 + c3) / c1) / 0.049 → 건이 0.049(=4.9%) 변형률에서 선형 구간에 진입하도록 정규화
        self._kT = np.log((1.0 + self._c3) / self._c1) / 0.049

    @staticmethod
    def _gaussian_like(x, b1, b2, b3, b4):
        """
        비대칭 가우시안 유사 함수.

        한 문장 요약: 능동 힘-길이 곡선 구성에 사용되는 비대칭 가우시안 기저 함수.

        Parameters
        ----------
        x : float
            정규화 근섬유 길이 (입력값)
        b1 : float
            가우시안의 진폭(amplitude). 피크 높이 결정
        b2 : float
            가우시안의 중심(mean). 피크 위치 결정
        b3 : float
            가우시안의 기본 폭(width) 파라미터
        b4 : float
            비대칭 폭 조절 파라미터. x에 비례하여 폭이 변하게 해 비대칭성 구현

        Returns
        -------
        float
            b1 * exp(-0.5 * ((x - b2) / (b3 + b4*x))^2)

        [수식 의미]
            표준 가우시안과 달리 분모가 (b3 + b4*x)로 x에 따라 폭이 달라짐
            → 힘-길이 곡선의 비대칭적 형태(짧은 쪽 급감, 긴 쪽 완만)를 재현

        [처리 흐름]
        1. 분모 계산: denom = b3 + b4 * x
        2. 수치 안정성을 위해 분모가 0에 너무 가까우면 최솟값으로 클리핑
        3. 가우시안 수식 적용 후 반환
        """
        denom = b3 + b4 * x
        # 분모가 0에 가까울 때 수치적 폭발 방지: 최소값 1e-12로 보호
        if abs(denom) < 1e-12:
            denom = 1e-12
        return b1 * np.exp(-0.5 * ((x - b2) / denom) ** 2)

    def calc_active_fl(self, nfl):
        """
        능동적 힘-길이 관계 (3-가우시안 근사).

        한 문장 요약: 정규화 근섬유 길이(nfl)에서의 최대 능동 힘 비율을 반환.

        Parameters
        ----------
        nfl : float or array-like
            정규화 근섬유 길이 (= 실제 근섬유 길이 / 최적 근섬유 길이)
            1.0이면 최적 길이, 0.5이면 절반, 1.5이면 1.5배 길이

        Returns
        -------
        np.ndarray
            능동 힘 비율 [0~1+]. nfl=1.0 근방에서 ~1.0, 양 끝으로 갈수록 감소

        [처리 흐름]
        1. 입력을 1D 배열로 변환 (atleast_1d)
        2. 길이별로 3개의 비대칭 가우시안을 계산하여 합산
           - 첫 번째 가우시안: 주 피크 (nfl ≈ 1.05 근방)
           - 두 번째 가우시안: 보조 피크 (nfl ≈ 0.72 근방, 수동 성분 보정)
           - 세 번째 가우시안: 넓은 배경 가우시안 (nfl ≈ 1.0 중심)
        3. 각 요소의 합을 반환
        """
        nfl = np.atleast_1d(nfl)
        fl = np.zeros_like(nfl, dtype=float)
        for i, lm in enumerate(nfl):
            # 3개의 비대칭 가우시안 합산 → 생리학적으로 측정된 힘-길이 곡선에 피팅
            fl[i] = (self._gaussian_like(lm, self._b11, self._b21, self._b31, self._b41) +
                     self._gaussian_like(lm, self._b12, self._b22, self._b32, self._b42) +
                     self._gaussian_like(lm, self._b13, self._b23, self._b33, self._b43))
        return fl

    def calc_passive_fl(self, nfl):
        """
        수동적 힘-길이 관계 (지수 함수 기반).

        한 문장 요약: 근섬유가 늘어날수록 증가하는 수동 탄성력(PE) 비율을 반환.

        Parameters
        ----------
        nfl : float or array-like
            정규화 근섬유 길이

        Returns
        -------
        np.ndarray
            수동 힘 비율 [0 이상]. nfl ≤ 1.0이면 0에 가깝고, 1.0을 초과하면 급격히 증가

        [수식 의미]
            num = exp(kPE * (nfl - 1.0) / e0)
            denom = exp(kPE)
            offset = exp(kPE * (MIN_NORM_FIBER_LENGTH - 1.0) / e0)
            passive_fl = max(0, (num - offset) / (denom - offset))
            → kPE=4.0, e0=0.6으로 최적 길이(nfl=1.0)에서 시작해 지수적 증가
            → offset 보정으로 최솟값을 0으로 고정

        [처리 흐름]
        1. 지수 분자(num), 분모(denom), 오프셋(offset) 계산
        2. 정규화 후 0 미만 클리핑 (음수 수동력은 물리적으로 불가)
        """
        nfl = np.atleast_1d(nfl)
        # 지수 함수의 분자: 현재 길이에서의 탄성 에너지 비례값
        num = np.exp(self._kPE * (nfl - 1.0) / self._e0)
        # 지수 함수의 분모: 정규화 기준값 (nfl=1.0+e0 수준의 최대 기준)
        denom = np.exp(self._kPE)
        # 오프셋: 최솟값 고정을 위한 보정값 (MIN_NORM_FIBER_LENGTH 기준)
        offset = np.exp(self._kPE * (self.MIN_NORM_FIBER_LENGTH - 1.0) / self._e0)
        return np.maximum((num - offset) / (denom - offset), 0.0)

    def calc_fv(self, nfv):
        """
        힘-속도 관계 (역쌍곡사인 기반).

        한 문장 요약: 정규화 근섬유 속도(nfv)에서의 힘 수정 계수를 반환.

        Parameters
        ----------
        nfv : float or array-like
            정규화 근섬유 속도 (= 실제 속도 / 최대 수축 속도)
            음수: 단축 수축(concentric), 양수: 신장 수축(eccentric)

        Returns
        -------
        np.ndarray
            힘-속도 수정 계수 [0.0 ~ 1.8].
            nfv=0 (등척성): ~1.0, 단축 수축: <1.0, 신장 수축: >1.0 (최대 1.8)

        [수식 의미]
            fv = d1 * arcsinh(d2*v + d3) + d4
            arcsinh(x) = ln(x + sqrt(x^2 + 1))
            → 기존 Hill 방정식의 쌍곡선 형태를 역쌍곡사인으로 매끄럽게 재표현
            → [0.0, 1.8] 범위로 클리핑: 수동 신장 시 힘이 최대 80% 증가

        [처리 흐름]
        1. inner = d2*v + d3 계산
        2. arcsinh(inner) = ln(inner + sqrt(inner^2 + 1)) 적용
        3. d1, d4로 선형 변환 후 [0.0, 1.8] 클리핑
        """
        v = np.atleast_1d(nfv)
        # arcsinh 내부 인수 계산 (d2, d3는 속도 축 스케일링 및 이동)
        inner = self._d2 * v + self._d3
        # arcsinh 적용: ln(x + sqrt(x^2 + 1))
        # d1 < 0 이므로 음수 속도(단축)에서 힘 감소, 양수 속도(신장)에서 힘 증가
        return np.clip(self._d1 * np.log(inner + np.sqrt(inner**2 + 1.0)) + self._d4, 0.0, 1.8)

    def activation_derivative(self, a, e):
        """
        활성화 역학 ODE (De Groote 2016 매끄러운 전환).

        한 문장 요약: 근육 활성화 상태(a)와 신경 흥분도(e)로부터 활성화 변화율(da/dt)을 계산.

        Parameters
        ----------
        a : float
            현재 근육 활성화 수준 [0~1]
        e : float
            신경 흥분도(neural excitation) [0~1]

        Returns
        -------
        float
            활성화 변화율 da/dt [1/s]

        [수식 의미]
            f = 0.5 * tanh(10*(e - a))
                → e > a이면 f ≈ +0.5 (활성화 상승 중), e < a이면 f ≈ -0.5 (하강 중)
                → tanh으로 매끄럽게 전환 (불연속 없음)
            z = 0.5 + 1.5*a
                → 활성화 수준에 따라 시정수 스케일링 (높은 활성화 → 더 느린 이완)
            da/dt = [(f + 0.5) / (tau_a * z) + (-f + 0.5) * z / tau_d] * (e - a)
                → 활성화 증가 시: tau_a 기준 속도로 상승
                → 활성화 감소 시: tau_d 기준 속도로 하강 (tau_d > tau_a이므로 더 느림)

        [처리 흐름]
        1. tanh 함수로 활성화 전환 방향 및 크기 계산 (f)
        2. 현재 활성화 수준에 따른 시정수 스케일 인수 계산 (z)
        3. 활성화/비활성화 시정수를 가중 합산한 변화율 반환
        """
        # f: 흥분도와 활성화의 차이에 기반한 전환 방향 지시자 (-0.5 ~ +0.5)
        f = 0.5 * np.tanh(10.0 * (e - a))
        # z: 현재 활성화 수준에 따른 스케일 인수 (높은 활성화 → z 큼 → 이완 느림)
        z = 0.5 + 1.5 * a
        # 활성화 상승 기여: (f+0.5)/(tau_a*z) → e > a 일 때 주도적
        # 활성화 하강 기여: (-f+0.5)*z/tau_d → e < a 일 때 주도적
        # 전체에 (e-a)를 곱해 흥분도와 활성화의 차가 클수록 빠르게 변화하도록 조절
        return ((f + 0.5) / (self.tau_a * z) + (-f + 0.5) * z / self.tau_d) * (e - a)

    def simulate(self, time_arr, excitation, nfl_profile, nfv_profile):
        """
        근육 시뮬레이션 전체 파이프라인.

        한 문장 요약: 주어진 시간 동안 근육의 활성화, 힘, 스트레스 시계열을 계산.

        Parameters
        ----------
        time_arr : np.ndarray
            시간 배열 [s], shape=(N,)
        excitation : np.ndarray
            신경 흥분도 시계열 [0~1], shape=(N,)
        nfl_profile : np.ndarray
            정규화 근섬유 길이 시계열 [무차원], shape=(N,)
        nfv_profile : np.ndarray
            정규화 근섬유 속도 시계열 [무차원], shape=(N,)

        Returns
        -------
        dict
            키별 설명:
            - 'time': np.ndarray, 시간 배열 [s]
            - 'activation': np.ndarray, 근육 활성화 시계열 [0~1]
            - 'active_fiber_force': np.ndarray, 능동 근섬유 힘 [N]
            - 'passive_fiber_force': np.ndarray, 수동 근섬유 힘 [N]
            - 'total_fiber_force': np.ndarray, 총 근섬유 힘(능동+수동+감쇠) [N]
            - 'force_along_tendon': np.ndarray, 건 방향 힘 [N] (깃각도 보정)
            - 'muscle_stress_Pa': np.ndarray, 근육 스트레스 [Pa]
            - 'muscle_stress_kPa': np.ndarray, 근육 스트레스 [kPa]

        [처리 흐름]
        1. 활성화 ODE를 RK45로 수치 적분 → 활성화 시계열 산출
           - solve_ivp의 t_eval로 time_arr와 동일한 시점에서 결과 평가
        2. 깃각도의 코사인 계산 (힘 벡터 투영 보정 인수)
        3. 능동 힘-길이(f_act_fl), 수동 힘-길이(f_pass_fl), 힘-속도(f_fv) 보정 계수 계산
        4. 능동 힘 = F0 * activation * f_act_fl * f_fv
           수동 힘 = F0 * f_pass_fl
           감쇠 힘 = F0 * fiber_damping * nfv
        5. 총 힘, 건 방향 힘, 스트레스 산출
        """
        # 내부 ODE 함수: 시간 t에서의 활성화 변화율 반환
        def ode(t, y):
            # 흥분도를 현재 시간 t에서 선형 보간하여 연속 함수로 취급
            exc = np.interp(t, time_arr, excitation)
            return [self.activation_derivative(y[0], exc)]

        # RK45(룽게-쿠타 4-5차)로 활성화 ODE 수치 적분
        # 초기값 [0.05]: 완전 이완 상태에 가까운 최솟값으로 시작
        sol = solve_ivp(ode, [time_arr[0], time_arr[-1]], [0.05],
                        t_eval=time_arr, method='RK45', max_step=0.01)
        # 활성화를 [0.01, 1.0] 범위로 클리핑 (물리적 의미: 완전 이완~완전 활성)
        activations = np.clip(sol.y[0], 0.01, 1.0)

        # 깃각도(pennation angle) 코사인: 근섬유 힘에서 건 방향 힘 성분 추출에 사용
        # force_tendon = force_fiber * cos(pennation_angle)
        cos_penn = np.cos(self.pennation_angle_at_optimal)

        # 힘-길이 및 힘-속도 보정 계수 계산
        f_act_fl = self.calc_active_fl(nfl_profile)   # 능동 힘-길이 곡선 [0~1+]
        f_pass_fl = self.calc_passive_fl(nfl_profile) # 수동 힘-길이 곡선 [0 이상]
        f_fv = self.calc_fv(nfv_profile)              # 힘-속도 곡선 [0~1.8]

        # 능동 힘: F0 * a * FL_active * FV
        # activation: 활성화 비율, f_act_fl: 현재 길이에서의 힘 용량, f_fv: 속도 보정
        active = self.max_isometric_force * activations * f_act_fl * f_fv

        # 수동 힘: F0 * FL_passive (활성화와 무관한 근육 탄성에 의한 힘)
        passive = self.max_isometric_force * f_pass_fl

        # 점성 감쇠 힘: F0 * c_damp * nfv (속도에 비례, 진동 에너지 소산)
        damp = self.max_isometric_force * self.fiber_damping * nfv_profile

        # 총 근섬유 힘 = 능동 + 수동 + 감쇠
        total = active + passive + damp

        # 스트레스 = 힘 / 생리학적 횡단면적 [Pa]
        stress = total / self.pcsa

        return {
            'time': time_arr, 'activation': activations,
            'active_fiber_force': active, 'passive_fiber_force': passive,
            'total_fiber_force': total, 'force_along_tendon': total * cos_penn,
            'muscle_stress_Pa': stress, 'muscle_stress_kPa': stress / 1000.0,
        }


# =============================================================================
# Blankevoort1991Ligament - 인대 모델
# =============================================================================

class Blankevoort1991Ligament:
    """
    Blankevoort et al. (1991) 비선형 인대 모델.
    3구간 힘-변형률 관계 (이완/전이/선형) + 점성 감쇠.

    [인대 역학 모델 구조]
        - 이완 구간 (slack): 변형률 ≤ 0 → 힘 = 0 (인대 느슨한 상태)
        - 전이 구간 (toe): 0 < 변형률 < transition_strain → 2차 포물선
          (콜라겐 섬유가 점진적으로 펴지는 구간)
        - 선형 구간 (linear): 변형률 ≥ transition_strain → 선형 증가
          (콜라겐 섬유가 완전히 펴져 선형 탄성 거동)
        - 점성 감쇠: 변형률과 변형률 속도에 비례하여 힘 추가

    Attributes
    ----------
    name : str
        인대 식별 이름 (예: 'ACL_right')
    slack_length : float
        인대 이완 길이 [m]. 이 길이 이하에서는 힘 = 0
    linear_stiffness : float
        선형 구간의 강성(stiffness) [N]. 힘-변형률 기울기
    transition_strain : float
        전이 구간 종료 변형률 [무차원]. 기본값 0.06 (6%)
    damping_coefficient : float
        점성 감쇠 계수 [N]. 기본값 0.003

    [사용 예시]
        lig = Blankevoort1991Ligament(name='ACL', **LIGAMENT_PARAMS['ACL_right'])
        result = lig.simulate(time_arr, length_profile, velocity_profile)
        peak_strain_pct = np.max(result['strain_percent'])
    """

    def __init__(self, name, slack_length, linear_stiffness,
                 transition_strain=0.06, damping_coefficient=0.003, **kwargs):
        """
        인대 모델 인스턴스 생성.

        Parameters
        ----------
        name : str
            인대 이름
        slack_length : float
            인대 이완 길이 [m]
        linear_stiffness : float
            선형 구간 강성 [N/m]
        transition_strain : float, optional
            toe-to-linear 전환 변형률 (기본값: 0.06 = 6%)
        damping_coefficient : float, optional
            점성 감쇠 계수 (기본값: 0.003)
        """
        self.name = name
        self.slack_length = slack_length
        self.linear_stiffness = linear_stiffness
        self.transition_strain = transition_strain
        self.damping_coefficient = damping_coefficient

    def calc_force(self, strain, strain_rate):
        """
        인대의 순간 힘 계산 (3구간 + 감쇠).

        한 문장 요약: 현재 변형률과 변형률 속도에서 인대 총 힘, 탄성력, 감쇠력을 계산.

        Parameters
        ----------
        strain : float
            현재 인대 변형률 = (현재 길이 / slack_length) - 1
        strain_rate : float
            변형률 변화율 [1/s]

        Returns
        -------
        tuple of (float, float, float)
            (total_force, spring_force, damping_force) [N]
            - total_force: 탄성 + 감쇠 힘의 합 (음수 불가)
            - spring_force: 탄성력만 (3구간 모델)
            - damping_force: 점성 감쇠력만

        [3구간 힘-변형률 모델]
            구간 1 (이완): strain ≤ 0
                → sf = 0 (콜라겐 섬유가 느슨하여 힘 없음)
            구간 2 (전이/toe): 0 < strain < transition_strain
                → sf = 0.5 * (k / eps_t) * strain^2
                   k=linear_stiffness, eps_t=transition_strain
                   (2차 포물선: 기울기가 선형 강성의 절반에서 시작해 선형까지 증가)
            구간 3 (선형): strain ≥ transition_strain
                → sf = k * (strain - eps_t/2)
                   (선형 탄성: eps_t/2 오프셋으로 구간 2와 연속성 보장)

        [감쇠력]
            df = c * strain_rate * 0.5*(1 + tanh(strain/0.005))
            → tanh으로 변형률이 0보다 클 때만 감쇠력 활성화 (매끄러운 전환)
            → c = damping_coefficient

        [처리 흐름]
        1. 구간 판별 후 탄성력 sf 계산
        2. 변형 중(양의 strain, 양의 strain_rate)이면 감쇠력 df 계산
        3. total = max(0, sf + df) 반환 (압축력 제외)
        """
        # 3구간 힘-변형률 관계 계산
        if strain <= 0:
            # 구간 1: 이완 상태 - 인대가 팽팽하지 않아 힘 없음
            sf = 0.0
        elif strain < self.transition_strain:
            # 구간 2: toe 구간 - 콜라겐 섬유가 점진적으로 펴지는 비선형 구간
            # 0.5 * (k / eps_t) * strain^2 : 2차 포물선으로 선형 구간과 매끄럽게 연결
            sf = 0.5 * self.linear_stiffness / self.transition_strain * strain**2
        else:
            # 구간 3: 선형 구간 - 콜라겐 섬유 완전 신전, 선형 탄성 거동
            # eps_t/2 오프셋은 구간 2 끝점과의 연속성을 보장하기 위한 보정값
            sf = self.linear_stiffness * (strain - self.transition_strain / 2.0)

        df = 0.0
        if strain > 0 and strain_rate > 0:
            # 점성 감쇠: 변형률이 양수이고 늘어나는 방향일 때만 적용
            # tanh(strain/0.005)는 strain=0 근방에서 0→1로 매끄럽게 전환
            # → 이완 상태에서 갑작스러운 감쇠 발생 방지
            df = self.damping_coefficient * strain_rate * 0.5 * (1.0 + np.tanh(strain / 0.005))

        # 인대는 당기는 힘(장력)만 전달 → 음수 불가
        return max(0.0, sf + df), sf, df

    def simulate(self, time_arr, length_profile, velocity_profile):
        """
        인대 시뮬레이션 실행.

        한 문장 요약: 인대 길이 시계열로부터 변형률과 힘 시계열을 계산.

        Parameters
        ----------
        time_arr : np.ndarray
            시간 배열 [s], shape=(N,)
        length_profile : np.ndarray
            인대 길이 시계열 [m], shape=(N,)
        velocity_profile : np.ndarray
            인대 길이 변화 속도 시계열 [m/s], shape=(N,)

        Returns
        -------
        dict
            키별 설명:
            - 'time': np.ndarray, 시간 배열 [s]
            - 'strain': np.ndarray, 변형률 시계열 [무차원]
            - 'strain_percent': np.ndarray, 변형률 시계열 [%]
            - 'spring_force': np.ndarray, 탄성력 시계열 [N]
            - 'damping_force': np.ndarray, 감쇠력 시계열 [N]
            - 'total_force': np.ndarray, 총 힘 시계열 [N]

        [처리 흐름]
        1. 결과 dict 초기화 (각 항목을 0으로 채운 배열)
        2. 각 시간 스텝에서:
           a. 변형률 계산: strain = length / slack_length - 1
              → 0이면 slack 상태, 양수면 신전
           b. 변형률 속도 계산: strain_rate = velocity / slack_length
           c. calc_force()로 탄성+감쇠 힘 계산
           d. 결과 배열에 저장
        """
        n = len(time_arr)
        # 결과 저장용 dict 초기화
        results = {
            'time': time_arr, 'strain': np.zeros(n), 'strain_percent': np.zeros(n),
            'spring_force': np.zeros(n), 'damping_force': np.zeros(n),
            'total_force': np.zeros(n),
        }
        for i in range(n):
            # 변형률 = (현재 길이 / 이완 길이) - 1
            # 예: 이완 길이 0.1m인 인대가 0.106m이면 strain = 0.06 (6%)
            strain = length_profile[i] / self.slack_length - 1.0
            # 변형률 속도 = 길이 속도 / 이완 길이 (단위: 1/s)
            strain_rate = velocity_profile[i] / self.slack_length
            total, spring, damp = self.calc_force(strain, strain_rate)
            results['strain'][i] = strain
            results['strain_percent'][i] = strain * 100.0
            results['spring_force'][i] = spring
            results['damping_force'][i] = damp
            results['total_force'][i] = total
        return results


# =============================================================================
# 헬퍼 함수 (시나리오 변환 + 시뮬레이션 실행)
# =============================================================================

def classify_risk(value, thresholds):
    """
    임계값 기반 위험도 분류. 역순 검색으로 최고 매칭 반환.

    한 문장 요약: 수치값을 순서형 임계값 테이블과 비교해 해당 위험 레벨 문자열을 반환.

    Parameters
    ----------
    value : float
        분류할 수치 (예: 근육 스트레스 [Pa], 인대 변형률 [무차원])
    thresholds : dict
        위험 레벨(str) → 임계값(float) 매핑. 오름차순 정렬 가정.
        예: {'Caution': 100000, 'Warning': 200000, 'Danger': 350000}

    Returns
    -------
    str
        해당하는 위험 레벨. 어떤 임계값도 초과하지 않으면 'Normal' 반환.

    [처리 흐름]
    1. 임계값을 역순(높은 값부터)으로 순회
    2. value가 해당 임계값 이상이면 대응 레벨 즉시 반환
    3. 어떤 임계값도 초과하지 않으면 'Normal' 반환

    [주의]
        역순 탐색을 통해 "가장 높은 해당 레벨"을 정확히 반환
        (순방향 탐색 시 낮은 레벨에서 조기 종료될 수 있음)
    """
    levels = list(thresholds.keys())
    vals = list(thresholds.values())
    # 역순 탐색: 가장 높은 임계값부터 비교하여 최고 위험 레벨 반환
    for i in range(len(vals) - 1, -1, -1):
        if value >= vals[i]:
            return levels[i]
    return 'Normal'


def _convert_window_to_scenario(window_data, load_kg, body_mass_kg, task_type):
    """
    관절 각도 윈도우 → 시뮬레이션 시나리오 변환.

    한 문장 요약: angle_fusion 출력 dict를 근육·인대 시뮬레이션 입력 형식으로 변환.

    Parameters
    ----------
    window_data : dict
        angle_fusion.get_window_data() 반환값.
        {'time': np.ndarray, 'joints': {'joint_name': np.ndarray, ...}}
    load_kg : float
        손에 들고 있는 짐의 무게 [kg]. 0이면 무부하
    body_mass_kg : float
        피험자 체중 [kg]. 인대 부하 보정에 사용
    task_type : str
        작업 유형 식별자. LOAD_TASK_PROFILES의 키와 일치해야 함
        (예: 'lifting', 'carrying', 'none')

    Returns
    -------
    dict
        시뮬레이션 시나리오:
        {
            'time': np.ndarray,
            'muscles': {
                'muscle_name': {
                    'excitation': np.ndarray,       # 신경 흥분도 [0~1]
                    'fiber_length': (nfl, nfv),     # 정규화 길이·속도 tuple
                }
            },
            'ligaments': {
                'lig_name': (length_profile, velocity_profile)  # [m, m/s]
            }
        }

    근육: 관절각도→정규화 섬유길이→속도→흥분도
    인대: 관절각도→변형률→길이→속도

    [처리 흐름]
    1. 시간 배열과 관절 데이터 추출, dt 계산
    2. 작업 유형에 따른 부하 프로파일 로드
    3. [근육 시나리오] ANGLE_TO_MUSCLE 매핑 테이블을 순회:
       a. 관절 각도를 [theta_min, theta_max] 범위로 정규화 (t = 0~1)
       b. 정규화 근섬유 길이(nfl) = nfl_min + t*(nfl_max - nfl_min)로 선형 보간
       c. nfv = gradient(nfl) / 10으로 속도 추정 (속도 범위 스케일링)
       d. 기저 흥분도: EXCITATION_BASE + EXCITATION_GAIN * |ang_vel|
       e. 부하가 있으면 토크 기반 추가 흥분도를 계산해 합산
    4. [인대 시나리오] ANGLE_TO_LIGAMENT 매핑 테이블을 순회:
       a. 관절 각도를 변형률로 선형 변환
       b. 부하가 있으면 체중 대비 부하 비율로 변형률 보정
       c. 인대 길이 = slack_length * (1 + strain), 속도 = gradient(length)
    """
    time_arr = window_data['time']
    joints = window_data['joints']
    # dt: 평균 시간 간격. 시간 배열이 1개 이하면 기본값 1/30초(30fps) 사용
    dt = np.mean(np.diff(time_arr)) if len(time_arr) > 1 else 1.0 / 30.0

    task_profile = LOAD_TASK_PROFILES.get(task_type, None)
    # 짐이 있고 유효한 작업 프로파일이 있을 때만 부하 보정 적용
    has_load = load_kg > 0 and task_profile is not None

    # -------------------------------------------------------------------------
    # 근육 시나리오 생성
    # -------------------------------------------------------------------------
    muscles = {}
    for muscle_name, mapping in ANGLE_TO_MUSCLE.items():
        joint = mapping['joint']
        # 해당 관절 데이터가 없으면 이 근육은 건너뜀
        if joint not in joints:
            continue
        angles = joints[joint]
        theta_min, theta_max = mapping['theta_range']
        nfl_min, nfl_max = mapping['nfl_range']

        # 관절 각도를 [0, 1]로 정규화 → 정규화 근섬유 길이 선형 보간
        # t=0이면 theta_min에서의 길이(nfl_min), t=1이면 theta_max에서의 길이(nfl_max)
        t = np.clip((angles - theta_min) / (theta_max - theta_min), 0, 1)
        nfl = nfl_min + t * (nfl_max - nfl_min)

        # 정규화 근섬유 속도: nfl의 시간 미분 / 10
        # /10: 단위를 최대 수축 속도(Vmax) 대비 비율로 스케일링
        nfv = np.gradient(nfl, time_arr) / 10.0

        # 각속도 기반 기저 흥분도 계산
        ang_vel = np.gradient(angles, dt)
        # 흥분도 = 기저값 + 게인 * 각속도 절댓값 (빠를수록 근육 더 많이 사용)
        excitation = EXCITATION_BASE + EXCITATION_GAIN * np.abs(ang_vel)

        if has_load:
            # 부하가 있을 때 관절 토크 기반 추가 흥분도 계산
            load_factor = task_profile['muscle_load_factor'].get(muscle_name, 0.1)
            max_force = MUSCLE_PARAMS[muscle_name]['max_isometric_force']
            angle_rad = np.radians(angles)

            # 자세 인수: sin(angle/2)로 굴곡 자세일수록 부하 효과 증가
            # clip으로 [0.3, 1.0] 범위 제한 (최소 30% 효과 보장)
            posture_factor = np.clip(np.sin(angle_rad / 2.0), 0.3, 1.0)

            load_force = load_kg * 9.81  # 짐의 중력 [N]

            # 간략화된 관절 토크: 짐 무게 * 모멘트 팔(0.05m) * 자세 계수 * 근육별 부하 계수
            joint_torque = load_force * 0.05 * posture_factor * load_factor

            # 최대 관절 토크: 최대 근력 * 모멘트 팔(0.05m)
            max_torque = max_force * 0.05

            # 부하로 인한 추가 흥분도: 토크 비율로 정규화, [0, 0.8] 클리핑
            # 부하 토크 / 최대 토크 → 근육이 얼마나 더 활성화되어야 하는지 추정
            load_exc = np.clip(joint_torque / max_torque, 0.0, 0.8)
            excitation = excitation + load_exc

        # 최종 흥분도를 생리적 범위 [0.01, 1.0]으로 클리핑
        excitation = np.clip(excitation, 0.01, 1.0)
        muscles[muscle_name] = {'excitation': excitation, 'fiber_length': (nfl, nfv)}

    # -------------------------------------------------------------------------
    # 인대 시나리오 생성
    # -------------------------------------------------------------------------
    ligaments = {}
    for lig_name, mapping in ANGLE_TO_LIGAMENT.items():
        joint = mapping['joint']
        # 해당 관절 데이터가 없으면 이 인대는 건너뜀
        if joint not in joints:
            continue
        angles = joints[joint]
        theta_min, theta_max = mapping['theta_range']
        strain_min, strain_max = mapping['strain_range']
        params = LIGAMENT_PARAMS[lig_name]

        # 관절 각도를 [0, 1]로 정규화 → 변형률 선형 보간
        # theta_min일 때 strain_min, theta_max일 때 strain_max
        t = np.clip((angles - theta_min) / (theta_max - theta_min), 0, 1)
        strain = strain_min + t * (strain_max - strain_min)

        if has_load:
            # 부하가 있을 때 체중 대비 부하 비율로 변형률 추가 보정
            strain_factor = task_profile['ligament_strain_factor'].get(lig_name, 0.1)

            # load_ratio = load_kg / body_mass_kg: 체중 대비 부하 비율
            # (예: 10kg 짐, 체중 50kg → load_ratio=0.2 = 체중의 20%)
            load_ratio = load_kg / body_mass_kg

            # 추가 변형률 = 현재 변형률 * 부하 비율 * 인대별 부하 계수
            strain = strain + strain * load_ratio * strain_factor

        # 변형률로부터 인대 길이 계산: length = slack_length * (1 + strain)
        length = params['slack_length'] * (1.0 + strain)

        # 인대 길이의 시간 미분으로 속도 계산
        velocity = np.gradient(length, time_arr)
        ligaments[lig_name] = (length, velocity)

    return {'time': time_arr, 'muscles': muscles, 'ligaments': ligaments}


def _run_simulation(scenario):
    """
    전체 생체역학 시뮬레이션 실행 (백그라운드 스레드).

    한 문장 요약: 시나리오 dict를 받아 근육·인대 시뮬레이션을 수행하고 위험도 집계 결과를 반환.

    Parameters
    ----------
    scenario : dict
        _convert_window_to_scenario()의 반환값.
        {'time', 'muscles', 'ligaments'} 키를 포함

    Returns
    -------
    dict
        {
            'muscle_risks': list of dict,  # 근육별 위험도
            'ligament_risks': list of dict,  # 인대별 위험도
            'body_risks': dict,              # 신체 부위별 최고 위험도
            'overall_risk': str,             # 전체 종합 위험 레벨
            'overall_score': int,            # 전체 위험 점수 인덱스
            'timestamp': float,              # 분석 완료 UNIX 타임스탬프
        }

    [처리 흐름]
    1. [근육 시뮬레이션]
       a. 각 근육에 대해 DeGrooteFregly2016Muscle 인스턴스 생성
       b. simulate() 호출 → 스트레스 시계열 획득
       c. 피크/평균 스트레스 및 위험 레벨 분류
       d. 피로 지수: trapz(max(stress/250kPa, 0)^2, dt)
          → 임계 스트레스(250kPa) 초과분의 제곱 적분 (Miner's rule 근사)
    2. [인대 시뮬레이션]
       a. 각 인대에 대해 Blankevoort1991Ligament 인스턴스 생성
       b. simulate() 호출 → 변형률·힘 시계열 획득
       c. 피크 변형률 및 위험 레벨 분류
    3. [신체 부위별 집계]
       a. REGION_MAP으로 근육/인대를 신체 부위에 매핑
       b. 부위별 위험 점수 최댓값 선택
    4. [전체 위험도]
       a. 모든 근육·인대 위험 점수 중 최댓값
       b. RISK_LEVELS 리스트의 해당 인덱스로 레벨 문자열 반환
    """
    time_arr = scenario['time']
    # dt: 평균 시간 간격 (피로 지수 적분에 사용)
    dt = np.mean(np.diff(time_arr)) if len(time_arr) > 1 else 1.0 / 30.0

    # -------------------------------------------------------------------------
    # 근육 시뮬레이션
    # -------------------------------------------------------------------------
    muscle_risks = []
    for muscle_name, profiles in scenario['muscles'].items():
        # name_kr 등 생성자에 불필요한 키 제거 후 파라미터 전달
        params = MUSCLE_PARAMS[muscle_name]
        ctor_params = {k: v for k, v in params.items() if k != 'name_kr'}
        muscle = DeGrooteFregly2016Muscle(name=muscle_name, **ctor_params)
        nfl, nfv = profiles['fiber_length']
        result = muscle.simulate(time_arr, profiles['excitation'], nfl, nfv)

        peak_stress = np.max(result['muscle_stress_Pa'])
        mean_stress = np.mean(result['muscle_stress_Pa'])
        risk = classify_risk(peak_stress, MUSCLE_STRESS_THRESHOLDS)

        # 피로 지수: 스트레스가 250kPa(근육 피로 임계값) 초과하는 구간의 제곱 누적
        # trapz로 시간 적분 → 지속 시간까지 고려한 누적 피로 추정
        # (stress/250kPa)^2: 높은 스트레스일수록 피로 기여 급격히 증가 (비선형)
        fatigue = np.trapz(np.maximum(result['muscle_stress_Pa'] / 250e3, 0)**2, dx=dt)

        muscle_risks.append({
            'muscle_name': muscle_name,
            'display_name': MUSCLE_PARAMS[muscle_name].get('name_kr', muscle_name),
            'peak_stress_kPa': peak_stress / 1000,
            'mean_stress_kPa': mean_stress / 1000,
            'risk_level': risk,
            'fatigue_index': fatigue,
        })

    # -------------------------------------------------------------------------
    # 인대 시뮬레이션
    # -------------------------------------------------------------------------
    ligament_risks = []
    for lig_name, (length, velocity) in scenario['ligaments'].items():
        # name_kr, estimated_failure_force 등 생성자에 불필요한 키 제거
        params = LIGAMENT_PARAMS[lig_name]
        ctor_params = {k: v for k, v in params.items()
                       if k not in ('name_kr', 'estimated_failure_force')}
        lig = Blankevoort1991Ligament(name=lig_name, **ctor_params)
        result = lig.simulate(time_arr, length, velocity)

        peak_strain = np.max(result['strain'])
        peak_force = np.max(result['total_force'])
        strain_risk = classify_risk(peak_strain, LIGAMENT_STRAIN_THRESHOLDS)

        ligament_risks.append({
            'ligament_name': lig_name,
            'display_name': LIGAMENT_PARAMS[lig_name].get('name_kr', lig_name),
            'peak_strain_pct': peak_strain * 100,
            'peak_force_N': peak_force,
            'strain_risk': strain_risk,
        })

    # -------------------------------------------------------------------------
    # 신체 부위별 위험도 집계
    # -------------------------------------------------------------------------
    # REGION_MAP: 근육/인대 이름 → 신체 부위 (예: 'rectus_femoris' → 'Thigh')
    region_scores = {}
    for mr in muscle_risks:
        r = REGION_MAP.get(mr['muscle_name'], 'Other')
        # RISK_LEVELS 리스트에서 위험 레벨의 인덱스 = 위험 점수 (높을수록 위험)
        s = RISK_LEVELS.index(mr['risk_level']) if mr['risk_level'] in RISK_LEVELS else 0
        region_scores.setdefault(r, []).append(s)
    for lr in ligament_risks:
        r = REGION_MAP.get(lr['ligament_name'], 'Other')
        s = RISK_LEVELS.index(lr['strain_risk']) if lr['strain_risk'] in RISK_LEVELS else 0
        region_scores.setdefault(r, []).append(s)

    body_risks = {}
    for region, scores in region_scores.items():
        # 부위별 최고 위험 점수 선택 (보수적 접근: 가장 위험한 요소가 기준)
        ms = max(scores)
        body_risks[region] = {'risk_level': RISK_LEVELS[ms], 'risk_score': ms}

    # -------------------------------------------------------------------------
    # 전체 종합 위험도
    # -------------------------------------------------------------------------
    # 모든 근육·인대 위험 점수를 수집하여 최댓값으로 전체 위험 결정
    all_scores = []
    for mr in muscle_risks:
        idx = RISK_LEVELS.index(mr['risk_level']) if mr['risk_level'] in RISK_LEVELS else 0
        all_scores.append(idx)
    for lr in ligament_risks:
        idx = RISK_LEVELS.index(lr['strain_risk']) if lr['strain_risk'] in RISK_LEVELS else 0
        all_scores.append(idx)
    # all_scores가 비어 있으면 0(Normal) 반환
    overall_score = max(all_scores) if all_scores else 0
    overall_risk = RISK_LEVELS[overall_score]

    return {
        'muscle_risks': muscle_risks,
        'ligament_risks': ligament_risks,
        'body_risks': body_risks,
        'overall_risk': overall_risk,
        'overall_score': overall_score,
        'timestamp': time.time(),
    }


# =============================================================================
# BiomechEngine - 비동기 래퍼 클래스
# =============================================================================

class BiomechEngine:
    """
    비동기 생체역학 분석 엔진.

    ThreadPoolExecutor를 사용하여 시뮬레이션을 백그라운드에서 실행합니다.
    submit/poll 패턴으로 메인 루프를 차단하지 않습니다.

    [동작 방식]
        1. submit_analysis(): 관절 각도 윈도우를 받아 백그라운드 스레드에서 시뮬레이션 제출
        2. get_latest_result(): 완료된 분석 결과가 있으면 반환 (없으면 None)
        3. 이전 분석이 아직 진행 중이면 새 요청은 무시 (과부하 방지)

    Attributes
    ----------
    _executor : ThreadPoolExecutor
        백그라운드 시뮬레이션 실행을 위한 스레드 풀
    _current_future : Optional[Future]
        현재 진행 중인 분석 작업의 Future 객체
    _latest_result : Optional[dict]
        가장 최근에 완료된 분석 결과
    _analysis_count : int
        완료된 분석 횟수 누계
    _load_kg : float
        들고 있는 짐의 무게 [kg]
    _body_mass_kg : float
        피험자 체중 [kg]
    _task_type : str
        작업 유형 식별자

    [사용 예시]
        engine = BiomechEngine(load_kg=10.0, body_mass_kg=70.0, task_type='lifting')
        # 메인 루프에서:
        engine.submit_analysis(window_data)
        result = engine.get_latest_result()
        if result:
            print(result['overall_risk'])
        # 종료 시:
        engine.shutdown()
    """

    def __init__(self, load_kg=0.0, body_mass_kg=75.0, task_type='none'):
        """
        BiomechEngine 초기화.

        Parameters
        ----------
        load_kg : float, optional
            들고 있는 짐의 무게 [kg] (기본값: 0.0 = 무부하)
        body_mass_kg : float, optional
            피험자 체중 [kg] (기본값: 75.0 kg)
        task_type : str, optional
            작업 유형. LOAD_TASK_PROFILES의 키와 일치해야 함 (기본값: 'none')

        [처리 흐름]
        1. ThreadPoolExecutor 생성 (설정값 ANALYSIS_MAX_WORKERS 스레드)
        2. 상태 변수 초기화 (Future, 결과, 카운터)
        3. 부하·작업 유형 파라미터 저장
        """
        # ANALYSIS_MAX_WORKERS: config에서 지정된 최대 동시 분석 스레드 수
        self._executor = ThreadPoolExecutor(max_workers=ANALYSIS_MAX_WORKERS)
        self._current_future: Optional[Future] = None
        self._latest_result: Optional[dict] = None
        self._analysis_count = 0
        self._load_kg = load_kg
        self._body_mass_kg = body_mass_kg
        self._task_type = task_type

    def submit_analysis(self, window_data: dict):
        """
        비차단 분석 요청 제출. 이전 분석 진행 중이면 건너뜀.

        한 문장 요약: 관절 각도 윈도우 데이터를 백그라운드 스레드에 제출하여 비동기 분석을 시작.

        Parameters
        ----------
        window_data : dict
            angle_fusion.get_window_data() 반환값

        [처리 흐름]
        1. 이전 분석이 완료되지 않았으면 새 요청 무시 (스레드 과부하 방지)
        2. 관절 각도 윈도우를 시뮬레이션 시나리오로 변환
        3. ThreadPoolExecutor에 _run_simulation 제출 → Future 저장
        """
        # 이전 분석이 아직 실행 중이면 새 요청 건너뜀
        # (실시간 시스템에서 연산이 누적되어 지연이 발생하는 것을 방지)
        if self._current_future is not None and not self._current_future.done():
            return
        scenario = _convert_window_to_scenario(
            window_data, self._load_kg, self._body_mass_kg, self._task_type
        )
        # 백그라운드 스레드에 시뮬레이션 제출 → 즉시 Future 반환 (비차단)
        self._current_future = self._executor.submit(_run_simulation, scenario)

    def get_latest_result(self) -> Optional[dict]:
        """
        최신 완료된 분석 결과 폴링 (non-blocking).

        한 문장 요약: 백그라운드에서 완료된 가장 최신 분석 결과를 반환하고 상태를 업데이트.

        Returns
        -------
        Optional[dict]
            완료된 분석 결과 dict. 아직 완료된 결과가 없으면 None 반환.

        [처리 흐름]
        1. 현재 Future가 완료 상태이면 결과 회수
        2. 성공 시 _latest_result 갱신 및 카운터 증가
        3. 예외 발생 시 경고 출력 (분석 실패 처리)
        4. Future 참조 초기화 (다음 제출 허용)
        5. _latest_result 반환 (완료 전이면 이전 결과 또는 None)
        """
        if self._current_future is not None and self._current_future.done():
            try:
                # Future에서 시뮬레이션 결과 회수 (예외가 있으면 여기서 재발생)
                result = self._current_future.result()
                self._latest_result = result
                self._analysis_count += 1
            except Exception as e:
                # 시뮬레이션 오류 발생 시 경고 출력, 이전 결과 유지
                print(f"[WARN] Analysis error: {e}")
            # Future 참조 해제: 다음 submit_analysis() 호출 허용
            self._current_future = None
        return self._latest_result

    @property
    def analysis_count(self) -> int:
        """완료된 분석 횟수 누계를 반환하는 읽기 전용 프로퍼티."""
        return self._analysis_count

    @property
    def is_analyzing(self) -> bool:
        """현재 분석이 진행 중인지 여부를 반환하는 읽기 전용 프로퍼티."""
        return self._current_future is not None and not self._current_future.done()

    def shutdown(self):
        """
        엔진 종료. ThreadPoolExecutor 해제.

        한 문장 요약: 스레드 풀을 종료하여 리소스를 해제.

        [주의]
            wait=False로 설정하여 진행 중인 작업이 완료될 때까지 기다리지 않고 즉시 반환.
            애플리케이션 종료 시 호출해야 스레드 리소스 누수를 방지할 수 있음.
        """
        # wait=False: 진행 중인 백그라운드 작업을 기다리지 않고 즉시 종료
        # 실시간 시스템에서 종료 지연을 방지하기 위한 설정
        self._executor.shutdown(wait=False)
