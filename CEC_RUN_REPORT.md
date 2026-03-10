# CEC 실행 안내 보고서

## 1) 목적
- 저장소: `/home/mlic/mingukang/cec-zero-shot`
- 대상 코드: `baselines/CEC/`
- 목표: CEC 실험을 재현할 때 필요한 실행 순서, 명령어, 체크포인트 경로 규칙, 주의사항 정리

## 2) 확인된 진입점
- 기본 학습: `python baselines/CEC/ippo_general.py`
- FCP 학습: `python baselines/CEC/fcp_general.py`
- 일반 평가(크로스플레이 CSV): `python baselines/CEC/test_general.py`
- Oracle 평가: `python baselines/CEC/test_oracle.py`
- E3T 학습/평가: `baselines/CEC/e3t.py`, `baselines/CEC/test_e3t.py`
- 알고리즘 간 교차평가: `python baselines/CEC/cross_algo.py`

## 3) 사전 준비

### 3.1 실행 위치
- 반드시 저장소 루트(`/home/mlic/mingukang/cec-zero-shot`)에서 실행 권장
- 이유: 코드가 상대경로 `ckpts/ippo/...`를 사용함

### 3.2 설치
```bash
cd /home/mlic/mingukang/cec-zero-shot
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

### 3.3 버전 참고
- `requirements/requirements.txt` 기준
- 핵심: `jax==0.4.18`, `jaxlib==0.4.18`, `hydra-core==1.3.2`, `wandb==0.16.2`

## 4) 핵심 설정 파일
- 기본 설정: `baselines/CEC/config/ippo_final.yaml`
- 자주 바꾸는 항목:
  - `ENV_NAME`: `ToyCoop` 또는 `overcooked`
  - `ENV_KWARGS.layout`: 예) `cramped_room_9`
  - `ENV_KWARGS.random_reset`: `True`(IK/CEC), `False`(single-task)
  - `ENV_KWARGS.random_reset_fn`: 예) `reset_all`
  - `SEED`, `NUM_ENVS`, `NUM_STEPS`, `TOTAL_TIMESTEPS`
  - `TRAIN_KWARGS.ckpt_id`, `TRAIN_KWARGS.overwrite_ckpt`
  - `WANDB_MODE`: 기본 `disabled`

## 5) 최소 실행 예시 (IPPO)

### 5.1 Overcooked single-task(SK) 학습 시작점
```bash
cd /home/mlic/mingukang/cec-zero-shot
python baselines/CEC/ippo_general.py \
  ENV_NAME=overcooked \
  ENV_KWARGS.layout=cramped_room_9 \
  ENV_KWARGS.random_reset=False \
  ENV_KWARGS.random_reset_fn=reset_all \
  GRAPH_NET=True \
  SEED=0 \
  TRAIN_KWARGS.ckpt_id=0 \
  WANDB_MODE=disabled
```

### 5.2 IK/CEC 학습 시작점
```bash
cd /home/mlic/mingukang/cec-zero-shot
python baselines/CEC/ippo_general.py \
  ENV_NAME=overcooked \
  ENV_KWARGS.layout=cramped_room_9 \
  ENV_KWARGS.random_reset=True \
  ENV_KWARGS.random_reset_fn=reset_all \
  GRAPH_NET=True \
  SEED=0 \
  TRAIN_KWARGS.ckpt_id=0 \
  WANDB_MODE=disabled
```

## 6) 체크포인트 규칙

### 6.1 저장 경로 패턴 (ippo_general)
- `ckpts/ippo/{ENV_NAME}/{layout}/ik{random_reset}/{random_reset_fn}/graph{GRAPH_NET}/`
- 파일명:
  - 기본: `seed{SEED}_ckpt{ckpt_id}_improved.pkl`
  - finetune: `..._improved_finetune.pkl`

### 6.2 이어서 학습
- `TRAIN_KWARGS.ckpt_id > 0`이면 자동으로 `ckpt_id - 1`을 로드해 이어서 학습
- 따라서 보통 `ckpt_id=0,1,2,...` 순차 실행

## 7) 권장 실행 순서 (CEC 실험 관점)

### 7.1 1단계: base 정책 수집 (seed 여러 개)
- `ippo_general.py`로 seed 0~5 학습
- SK 실험이면 `ENV_KWARGS.random_reset=False`
- IK 실험이면 `ENV_KWARGS.random_reset=True`

### 7.2 2단계: FCP 학습
```bash
cd /home/mlic/mingukang/cec-zero-shot
python baselines/CEC/fcp_general.py \
  ENV_NAME=overcooked \
  ENV_KWARGS.layout=cramped_room_9 \
  ENV_KWARGS.random_reset=False \
  ENV_KWARGS.random_reset_fn=reset_all \
  GRAPH_NET=True \
  SEED=0 \
  TRAIN_KWARGS.ckpt_id=0 \
  WANDB_MODE=disabled
```
- `fcp_general.py`는 내부에서 기존 `seed*_ckpt*.pkl`들을 모아 frozen pool을 구성함
- 즉, FCP 실행 전 base ckpt들이 먼저 있어야 함

### 7.3 3단계: 평가
```bash
cd /home/mlic/mingukang/cec-zero-shot
python baselines/CEC/test_general.py \
  ENV_NAME=overcooked \
  ENV_KWARGS.layout=cramped_room_9 \
  ENV_KWARGS.random_reset_fn=reset_all \
  TEST_KWARGS.ik=False \
  TRAIN_KWARGS.ckpt_id=15 \
  GRAPH_NET=True
```
- 산출물: `.../eval_on_ik{...}_ckpt{...}.csv`

## 8) 확인된 현재 이슈

문법 검사(`python3 -m py_compile`) 결과:
- 정상: `ippo_general.py`, `fcp_general.py`, `test_general.py`, `test_oracle.py`
- 오류:
  - `baselines/CEC/e3t.py`
  - `baselines/CEC/test_e3t.py`
  - `baselines/CEC/cross_algo.py`

오류 원인:
- 일부 f-string에서 `config["..."]`를 같은 큰따옴표 f-string 내부에 그대로 사용하여 구문 오류 발생

영향:
- E3T 학습/평가 및 cross-algo 스크립트는 현재 상태로 바로 실행 불가

## 9) 자주 막히는 포인트
- `Checkpoint already exists, exiting`:
  - `TRAIN_KWARGS.overwrite_ckpt=False`일 때 기존 파일 있으면 즉시 종료
- 경로 불일치:
  - 실행 CWD가 루트가 아니면 `ckpts/...` 상대경로가 달라져 파일을 못 찾음
- FCP에서 모델 미탐지:
  - 사전에 필요한 seed/ckpt 조합이 충분히 생성되지 않았을 가능성 큼

## 10) 바로 실행 가능한 최소 조합 요약
- 학습: `ippo_general.py` (현재 즉시 실행 가능)
- FCP: `fcp_general.py` (base ckpt 선행 필요)
- 평가: `test_general.py` (대상 ckpt 존재 필요)
- E3T/cross-algo: 문법 수정 후 실행 권장

