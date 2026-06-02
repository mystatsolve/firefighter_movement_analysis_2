"""
injury_predictor.py - 위험도 분류 및 부상 예측 보고서 모듈
==========================================================

【전체 시스템에서의 역할】
    이 모듈은 생체역학 엔진(biomech_engine.py)이 계산한 근육 응력(stress)·인대
    변형률(strain)·신체 부위별 위험 점수를 받아서, 사람이 읽을 수 있는 형태의
    위험도 요약·경고·텍스트 보고서로 변환하는 역할을 담당합니다.

    데이터 흐름:
        골격 감지 (pose estimation)
            ↓
        생체역학 엔진 (biomech_engine.py)  ← 시뮬레이션·수치 계산 담당
            ↓
        InjuryPredictor (이 모듈)          ← 해석·보고서 생성 담당
            ↓
        UI / 파일 저장

【주요 클래스】
    - InjuryPredictor : 분석 결과를 요약·경고·보고서로 변환하는 메인 클래스

【주요 메서드 목록】
    - get_risk_summary(analysis_result)  : 위험 요약 딕셔너리 반환
    - get_warnings(analysis_result)      : 위험 경고 메시지 리스트 반환
    - generate_report(analysis_result)   : 포맷된 전체 텍스트 보고서 문자열 반환
    - save_report(analysis_result, filepath) : 보고서를 UTF-8 파일로 저장

【입력】
    - analysis_result (Dict) : biomech_engine.BiomechEngine.get_latest_result()
      가 반환하는 딕셔너리. 다음 키를 포함합니다:
        * 'overall_risk'    (str)  : 'Normal' | 'Low' | 'Medium' | 'High' | 'Critical'
        * 'overall_score'   (int)  : 0~4 범위의 종합 위험 점수
        * 'body_risks'      (Dict) : 신체 부위 → {'risk_level': str, 'risk_score': int}
        * 'muscle_risks'    (List) : 근육별 응력 분석 결과 딕셔너리 목록
        * 'ligament_risks'  (List) : 인대별 변형률 분석 결과 딕셔너리 목록

【출력】
    - 요약 딕셔너리, 경고 문자열 리스트, 또는 포맷된 보고서 문자열 / 파일

【의존성】
    - config.py : RISK_LEVELS, RISK_COLORS, REGION_MAP, MUSCLE_PARAMS, LIGAMENT_PARAMS

사용 예시:
    predictor = InjuryPredictor()
    result = engine.get_latest_result()
    if result:
        report = predictor.generate_report(result)
        warnings = predictor.get_warnings(result)
"""

import time
from datetime import datetime
from typing import Dict, List, Optional

# 설정 파일에서 위험 등급, 색상, 신체 부위 매핑,
# 근육·인대 파라미터를 일괄 임포트
from config import (
    RISK_LEVELS, RISK_COLORS, REGION_MAP,
    MUSCLE_PARAMS, LIGAMENT_PARAMS,
)


class InjuryPredictor:
    """
    부상 위험도 분류 및 보고서 생성기.

    생체역학 분석 결과를 인간이 읽을 수 있는 보고서로 변환합니다.

    【클래스 역할】
        biomech_engine.py 가 생산한 수치 결과(근육 응력, 인대 변형률, 부위별
        위험 점수)를 해석하여 다음 세 가지 출력을 제공합니다.
            1. 핵심 위험 요약 딕셔너리 (get_risk_summary)
            2. 즉각 조치가 필요한 경고 메시지 목록 (get_warnings)
            3. 전체 텍스트 보고서 문자열 / 파일 (generate_report / save_report)

    Attributes
    ----------
    RISK_DESCRIPTIONS_KR : dict
        위험 등급(str) → 사용자에게 보여줄 영문 설명 문자열.
        등급별 대처 행동 지침을 포함합니다.
    REGION_NAMES_KR : dict
        내부 신체 부위 키(str) → 화면·보고서에 출력할 표시 이름(str).
        현재는 영문 표시명으로 통일되어 있습니다.
    _report_count : int
        인스턴스 생성 이후 generate_report()가 호출된 횟수.
        보고서 헤더에 일련번호로 표시됩니다.

    사용 예시
    ---------
    >>> predictor = InjuryPredictor()
    >>> result = engine.get_latest_result()   # biomech_engine 에서 받아온 결과
    >>> print(predictor.generate_report(result))
    >>> predictor.save_report(result, 'report.txt')
    """

    # 위험 등급별 영문 안내 문구 매핑
    # Normal~Critical 순으로 행동 지침의 긴박도가 높아집니다.
    RISK_DESCRIPTIONS_KR = {
        'Normal': 'Normal range - posture is safe.',
        'Low': 'Low risk - fatigue may accumulate over time.',
        'Medium': 'Medium risk - posture correction needed.',
        'High': 'High risk - change posture immediately.',
        'Critical': 'Critical - high injury risk. Stop immediately.',
    }

    # 내부 키와 보고서 표시 이름을 분리하여 UI 변경 시 코드 수정 최소화
    REGION_NAMES_KR = {
        'Knee': 'Knee',
        'Knee/Thigh': 'Knee/Thigh',
        'Ankle/Calf': 'Ankle/Calf',
        'Hip': 'Hip',
        'Lumbar': 'Lumbar',
        'Shoulder': 'Shoulder',
        'Shoulder/Back': 'Shoulder/Back',
        'Elbow': 'Elbow',
    }

    def __init__(self):
        """
        InjuryPredictor 초기화.

        보고서 일련번호 카운터를 0으로 초기화합니다.
        """
        # 보고서 발행 횟수 추적용 카운터 — 보고서 헤더에 #번호로 표시
        self._report_count = 0

    def get_risk_summary(self, analysis_result: Dict) -> Dict:
        """
        분석 결과에서 주요 위험 요약 정보를 추출합니다.

        biomech_engine 의 전체 결과 딕셔너리에서 UI나 경고 시스템이
        즉시 활용할 수 있는 핵심 5가지 항목만 추려 반환합니다.

        Parameters
        ----------
        analysis_result : Dict
            BiomechEngine.get_latest_result()의 반환값.
            None 또는 빈 딕셔너리를 전달하면 기본(안전) 값을 반환합니다.

        Returns
        -------
        Dict
            다음 키를 포함하는 딕셔너리:
            - 'overall_risk'       (str)        : 전체 위험도 등급 문자열
            - 'overall_score'      (int/float)  : 위험 점수 (0~4)
            - 'high_risk_regions'  (List[Dict]) : risk_score >= 2 인 부위 목록.
              각 항목은 {'region', 'region_kr', 'risk_level', 'risk_score'} 포함.
              위험 점수 내림차순 정렬.
            - 'top_muscle_risk'    (Dict|None)  : 가장 위험한 단일 근육 정보
            - 'top_ligament_risk'  (Dict|None)  : 가장 위험한 단일 인대 정보

        처리 흐름
        ---------
        1. analysis_result 가 비어있으면 안전한 기본값 딕셔너리 즉시 반환.
        2. body_risks 에서 risk_score >= 2 (Medium 이상) 인 부위만 필터링.
        3. high_risk_regions 를 risk_score 내림차순으로 정렬.
        4. muscle_risks 를 순회하며 RISK_LEVELS 인덱스 기준 최대값 탐색.
        5. ligament_risks 를 순회하며 동일한 방식으로 최대값 탐색.
        6. 종합 요약 딕셔너리 조립 후 반환.
        """
        # analysis_result 가 None 이거나 빈 딕셔너리이면
        # 아무 위험도 없는 기본 안전 상태를 반환하여 호출부 오류 방지
        if not analysis_result:
            return {
                'overall_risk': 'Normal',
                'overall_score': 0,
                'high_risk_regions': [],
                'top_muscle_risk': None,
                'top_ligament_risk': None,
            }

        # ── 위험 부위 추출 (Medium 이상) ──────────────────────────────────
        # risk_score 0=Normal, 1=Low, 2=Medium, 3=High, 4=Critical
        # >= 2 기준을 사용하면 Medium부터 경고 대상에 포함
        high_risk_regions = []
        for region, info in analysis_result.get('body_risks', {}).items():
            if info['risk_score'] >= 2:  # Medium 이상
                # 내부 키를 표시 이름으로 변환 (없으면 원본 키 그대로 사용)
                kr_name = self.REGION_NAMES_KR.get(region, region)
                high_risk_regions.append({
                    'region': region,
                    'region_kr': kr_name,
                    'risk_level': info['risk_level'],
                    'risk_score': info['risk_score'],
                })
        # 가장 위험한 부위를 앞에 오도록 내림차순 정렬
        high_risk_regions.sort(key=lambda x: x['risk_score'], reverse=True)

        # ── 최고 위험 근육 탐색 ───────────────────────────────────────────
        # RISK_LEVELS 리스트의 인덱스가 위험 등급 수치에 해당하므로
        # index()를 이용해 등급 간 비교를 수행합니다.
        top_muscle = None
        max_muscle_score = 0
        for mr in analysis_result.get('muscle_risks', []):
            # 알 수 없는 등급은 0(Normal)으로 처리하여 KeyError 방지
            score = RISK_LEVELS.index(mr['risk_level']) if mr['risk_level'] in RISK_LEVELS else 0
            if score > max_muscle_score:
                max_muscle_score = score
                top_muscle = mr

        # ── 최고 위험 인대 탐색 ───────────────────────────────────────────
        # 인대는 'strain_risk' 키를 사용하므로 근육과 키 이름이 다름에 주의
        top_ligament = None
        max_lig_score = 0
        for lr in analysis_result.get('ligament_risks', []):
            # 알 수 없는 등급은 0(Normal)으로 처리
            score = RISK_LEVELS.index(lr['strain_risk']) if lr['strain_risk'] in RISK_LEVELS else 0
            if score > max_lig_score:
                max_lig_score = score
                top_ligament = lr

        # 수집한 모든 핵심 정보를 하나의 딕셔너리로 반환
        return {
            'overall_risk': analysis_result.get('overall_risk', 'Normal'),
            'overall_score': analysis_result.get('overall_score', 0),
            'high_risk_regions': high_risk_regions,
            'top_muscle_risk': top_muscle,
            'top_ligament_risk': top_ligament,
        }

    def get_warnings(self, analysis_result: Dict) -> List[str]:
        """
        분석 결과에서 경고 메시지 목록을 생성합니다.

        즉각적인 조치가 필요한 상황(전체 위험도 High/Critical, 또는
        특정 부위 High/Critical)만 골라서 짧은 경고 문자열 목록으로 반환합니다.
        UI 알림창이나 음성 경고에 직접 활용할 수 있습니다.

        Parameters
        ----------
        analysis_result : Dict
            BiomechEngine.get_latest_result()의 반환값.

        Returns
        -------
        List[str]
            경고 메시지 리스트.
            위험 상황이 없으면 빈 리스트([])를 반환합니다.

        처리 흐름
        ---------
        1. analysis_result 가 비어있으면 빈 리스트 즉시 반환.
        2. 전체(overall) 위험도가 High 또는 Critical 이면 첫 번째 경고 추가.
        3. 개별 신체 부위 위험도가 risk_score >= 3(High 이상)이면
           해당 부위 이름과 등급을 경고 목록에 추가.
        """
        warnings = []
        # 분석 결과가 없으면 경고도 없음 — 빈 리스트 반환
        if not analysis_result:
            return warnings

        # 전체 위험 등급이 High 또는 Critical 일 때만 전체 경고를 생성
        # Low/Medium 은 UI 색상 표시만으로 충분하고, 즉각 알림은 불필요
        overall = analysis_result.get('overall_risk', 'Normal')
        if overall in ('High', 'Critical'):
            warnings.append(f"[{overall}] {self.RISK_DESCRIPTIONS_KR.get(overall, '')}")

        # ── 위험 부위별 경고 ──────────────────────────────────────────────
        # risk_score >= 3 → High(3) 또는 Critical(4) 부위만 경고 대상
        # Medium(2) 은 보고서에는 포함되지만 즉각 경고까지는 불필요
        for region, info in analysis_result.get('body_risks', {}).items():
            if info['risk_score'] >= 3:  # High 이상
                kr_name = self.REGION_NAMES_KR.get(region, region)
                # 들여쓰기로 부위별 경고가 전체 경고의 하위 항목임을 시각적으로 표현
                warnings.append(f"  - {kr_name}: {info['risk_level']}")

        return warnings

    def generate_report(self, analysis_result: Dict) -> str:
        """
        분석 결과로부터 포맷된 전체 텍스트 보고서를 생성합니다.

        보고서는 다음 세 섹션으로 구성됩니다:
            1. Body Region Risks  — 신체 부위별 위험 등급
            2. Muscle Stress      — 근육별 최대/평균 응력(kPa) 및 등급
            3. Ligament Strain    — 인대별 최대 변형률(%) 및 힘(N), 등급

        Parameters
        ----------
        analysis_result : Dict
            BiomechEngine.get_latest_result()의 반환값.

        Returns
        -------
        str
            줄바꿈으로 이어진 포맷된 보고서 문자열.
            analysis_result 가 비어있으면 간단한 오류 메시지 반환.

        처리 흐름
        ---------
        1. analysis_result 가 없으면 "[Report] No analysis data" 즉시 반환.
        2. _report_count 를 1 증가시켜 보고서 일련번호 생성.
        3. get_risk_summary() 를 호출해 요약 정보 획득.
        4. 헤더(구분선·제목·날짜·전체 위험도) 줄 목록 생성.
        5. 신체 부위 섹션 줄 추가.
        6. 근육 응력 섹션 — peak_stress_kPa 내림차순 정렬 후 추가.
        7. 인대 변형률 섹션 — peak_strain_pct 내림차순 정렬 후 추가.
        8. 하단 구분선 추가 후 "\n".join() 으로 단일 문자열 반환.
        """
        # 분석 결과가 없으면 보고서를 생성할 데이터가 없음을 알림
        if not analysis_result:
            return "[Report] No analysis data"

        # 보고서 발행 횟수를 1 증가시켜 헤더에 일련번호로 표기
        self._report_count += 1
        # 보고서 생성 시각을 사람이 읽기 쉬운 형식으로 포맷
        now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        # 핵심 요약 딕셔너리를 별도 메서드로 추출하여 코드 중복 방지
        summary = self.get_risk_summary(analysis_result)

        # 보고서 줄(line)을 리스트로 수집한 뒤 마지막에 join — 문자열 반복 연결보다 효율적
        lines = [
            "=" * 60,
            f"  Firefighter Injury Risk Report #{self._report_count}",
            f"  Generated: {now}",
            "=" * 60,
            "",
            # 전체 위험 점수는 0~4 범위 (0=Normal, 4=Critical)
            f"  [Overall Risk] {summary['overall_risk']} "
            f"(score: {summary['overall_score']}/4)",
            # 위험 등급에 해당하는 행동 지침 안내 문구 삽입
            f"  {self.RISK_DESCRIPTIONS_KR.get(summary['overall_risk'], '')}",
            "",
        ]

        # ── 신체 부위별 위험 섹션 ────────────────────────────────────────
        lines.append("  --- Body Region Risks ---")
        for region, info in analysis_result.get('body_risks', {}).items():
            # 내부 키를 표시 이름으로 변환하여 가독성 향상
            en_name = self.REGION_NAMES_KR.get(region, region)
            # :<16s 포맷으로 열 정렬하여 등급이 한 열에 정렬되도록 출력
            lines.append(f"    {en_name:16s}: {info['risk_level']}")
        lines.append("")

        # ── 근육 응력 섹션 ────────────────────────────────────────────────
        # peak_stress_kPa 기준 내림차순 정렬 → 가장 위험한 근육이 먼저 출력
        lines.append("  --- Muscle Stress ---")
        for mr in sorted(analysis_result.get('muscle_risks', []),
                         key=lambda x: x['peak_stress_kPa'], reverse=True):
            lines.append(
                f"    {mr['display_name']:16s}: "
                # peak_stress: 순간 최대 응력(kPa) — 급성 손상 위험 지표
                f"peak {mr['peak_stress_kPa']:6.1f} kPa, "
                # mean_stress: 평균 응력(kPa) — 누적 피로 손상 위험 지표
                f"mean {mr['mean_stress_kPa']:6.1f} kPa "
                f"[{mr['risk_level']}]"
            )
        lines.append("")

        # ── 인대 변형률 섹션 ─────────────────────────────────────────────
        # peak_strain_pct 기준 내림차순 정렬 → 가장 늘어난 인대가 먼저 출력
        lines.append("  --- Ligament Strain ---")
        for lr in sorted(analysis_result.get('ligament_risks', []),
                         key=lambda x: x['peak_strain_pct'], reverse=True):
            lines.append(
                f"    {lr['display_name']:16s}: "
                # peak_strain_pct: 원래 길이 대비 최대 신장 비율(%) — 파열 위험 지표
                f"peak {lr['peak_strain_pct']:5.2f}%, "
                # peak_force_N: 인대에 가해진 최대 힘(N) — 단면 하중 평가 지표
                f"force {lr['peak_force_N']:7.1f} N "
                f"[{lr['strain_risk']}]"
            )

        # 보고서 하단 구분선으로 끝맺음
        lines.append("")
        lines.append("=" * 60)
        # 리스트로 모은 줄들을 개행 문자로 합쳐 하나의 문자열로 반환
        return "\n".join(lines)

    def save_report(self, analysis_result: Dict, filepath: str):
        """
        보고서를 파일로 저장합니다.

        generate_report() 로 생성한 텍스트를 지정한 경로에 UTF-8 인코딩으로
        기록합니다. 저장 완료 후 콘솔에 경로를 출력합니다.

        Parameters
        ----------
        analysis_result : Dict
            BiomechEngine.get_latest_result()의 반환값.
        filepath : str
            저장할 파일의 절대 또는 상대 경로.
            파일이 이미 존재하면 덮어씁니다.

        처리 흐름
        ---------
        1. generate_report() 를 호출하여 텍스트 보고서 생성.
        2. 지정 경로에 UTF-8 인코딩으로 파일 쓰기 (기존 파일 덮어쓰기).
        3. 저장 완료 메시지를 콘솔에 출력.
        """
        # 텍스트 보고서를 생성하여 변수에 저장
        report = self.generate_report(analysis_result)
        # UTF-8 인코딩으로 저장하여 한국어·특수문자 깨짐 방지
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(report)
        # 저장 완료 사실과 경로를 콘솔에 출력하여 디버깅 및 로그 확인 용이
        print(f"[InjuryPredictor] Report saved: {filepath}")
