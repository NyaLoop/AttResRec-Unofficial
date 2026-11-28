"""
================================================================================
src/utils/io.py — 공통 유틸리티 모듈
--------------------------------------------------------------------------------
이 파일은 실험 재현성과 결과 관리를 위한 도우미 함수들을 모아 둔 곳입니다.
- set_seed: 랜덤 시드를 고정해 매번 같은 결과를 재현할 수 있게 함
- load_config: configs/*.yaml 설정 파일을 파이썬 딕셔너리(dict)로 읽어옴
- resolve_device: GPU(CUDA, 예: VESSL A100)가 있으면 GPU, 없으면 CPU를 자동 선택
- save_json / save_csv: 실험 지표를 파일로 저장
- log_to_vessl: VESSL 환경이면 대시보드에 실시간 지표 기록, 로컬이면 안전하게 무시
================================================================================
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import yaml


def set_seed(seed: int) -> None:
    """
    파이썬, NumPy, PyTorch(CPU 및 GPU)의 모든 난수 생성기 시드를 고정합니다.

    [학부생 참고]
    추천 모델의 초기 가중치(임베딩 벡터)와 미니배치 셔플 순서는 무작위로 정해집니다.
    시드를 고정하지 않으면 같은 코드를 돌려도 매번 숫자가 조금씩 달라져
    SVD++와 AttResRec의 공정한 비교가 어려워집니다.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # GPU 연산에서도 최대한 동일한 결과를 얻도록 결정적(deterministic) 옵션 설정
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """
    YAML 설정 파일(예: configs/ml100k.yaml)을 읽어 파이썬 딕셔너리로 반환합니다.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"설정 파일을 찾을 수 없습니다: {path}")
    with path.open("r", encoding="utf-8") as f:
        # yaml.safe_load는 보안상 안전하게 YAML 문법을 dict/list로 변환합니다.
        return yaml.safe_load(f)


def resolve_device(device_str: str = "auto") -> torch.device:
    """
    사용할 연산 장치(torch.device)를 결정합니다.
    - 'auto': CUDA GPU(예: VESSL A100)가 사용 가능하면 'cuda', 아니면 'cpu'
    - 'cuda' / 'cpu': 사용자가 지정한 장치 (단, 'cuda' 요청 시 GPU 없으면 경고 후 CPU 폴백)
    """
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        print("[경고] CUDA GPU를 찾을 수 없어 CPU로 자동 전환합니다.")
        return torch.device("cpu")
    return torch.device(device_str)


def ensure_dir(path: str | Path) -> Path:
    """디렉터리가 없으면 상위 폴더까지 포함해 자동으로 생성합니다."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(data: Dict[str, Any], path: str | Path) -> Path:
    """딕셔너리를 보기 좋게 들여쓰기(indent=2)된 JSON 파일로 저장합니다."""
    p = Path(path)
    ensure_dir(p.parent)

    # NumPy 숫자 타입(np.float32, np.int64 등)은 기본 json.dump가 못 읽으므로
    # 파이썬 기본 float/int/list로 변환하는 도우미 함수를 지정합니다.
    def _default_serializer(obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"JSON 직렬화 불가 타입: {type(obj)}")

    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=_default_serializer)
    return p


def save_csv(rows: List[Dict[str, Any]], path: str | Path) -> Path:
    """실험 결과 딕셔너리 리스트를 표 형태(CSV)로 저장합니다."""
    p = Path(path)
    ensure_dir(p.parent)
    df = pd.DataFrame(rows)
    df.to_csv(p, index=False, encoding="utf-8-sig")
    return p


def log_to_vessl(metrics: Dict[str, float], step: Optional[int] = None) -> None:
    """
    VESSL AI 실행 환경일 경우 대시보드에 실시간 지표(Loss, NDCG, PS, HR 등)를 기록합니다.
    로컬 컴퓨터에 vessl 패키지가 설치되어 있지 않거나 VESSL Run 외부에서 실행 중이면
    아무 에러 없이 조용히 넘어갑니다.
    """
    # VESSL Run 내부에서는 보통 VESSL_* 환경변수가 자동으로 설정됩니다.
    if not any(k.startswith("VESSL_") for k in os.environ):
        return
    try:
        import vessl  # type: ignore

        if step is not None:
            vessl.log(step=step, payload=metrics)
        else:
            vessl.log(payload=metrics)
    except Exception:
        # 로깅 실패로 학습 전체가 중단되면 안 되므로 예외를 무시합니다.
        pass
