# AISC 26/27 serving system

대회 규칙과 공식 클라이언트는 `docs/2627/`에 있습니다(공식 저장소 클론, 수정하지 않음).

## 구성

| 경로 | 내용 |
|---|---|
| `server/entrypoint.sh` | 제출 이미지의 진입점. 24GiB 상한에 맞춰 `--gpu-memory-utilization`을 계산하고 `vllm serve` 실행. 로컬 테스트에서도 같은 파일을 씀 |
| `server/Dockerfile` | 제출 이미지. `--build-arg CONFIG=configs/<x>.env`로 설정 프로필을 넣음 |
| `configs/*.env` | 실험별 설정 프로필. `baseline.env`는 BF16 기준(수정 금지) |
| `scripts/setup_env.sh` | 로그인 노드에서 한 번 실행: conda 환경 2개, 모델, 데이터셋, server env tarball(`pack`) |
| `scripts/run_local_eval.sh` | 평가 흐름 재현: 서버 기동 → 준비 판정(15분) → GPU 메모리 피크 기록 → 벤치 → 채점 |
| `scripts/slurm_eval.sbatch` | 위 스크립트를 RTX 3090 1장으로 실행하는 Slurm 래퍼 |
| `scripts/bench_ext.py` | 공식 `bench.py`에 `--rate`, `--books`, `--only-books`, `--max-requests`, `--serial` 추가 |
| `scripts/judge.py` | 규칙대로 판정: 오류 0, 정확도 95%/60%, TTFT/TPOT 10배, 메모리 24GiB, 준비 시간 |
| `scripts/build_image.sh` | 이미지 빌드(푸시 안 함). Docker가 있는 머신에서 실행 |
| `scripts/submit.sh` | **제출**(GHCR 푸시). 대화형 확인 필요, 하루 1회 |

## 사용법

```bash
# 0) 한 번만 (로그인 노드, 인터넷 필요)
scripts/setup_env.sh all
# server env를 바꾼 뒤에는 다시 묶기 (노드 로컬로 풀어 쓰는 tarball)
scripts/setup_env.sh pack

# 1) 기준 실행: baseline 설정, 요청을 하나씩 (정확도 기준 + SLO 기준값)
sbatch scripts/slurm_eval.sbatch --config configs/baseline.env --name baseline-serial --serial

# 2) 스모크 테스트 (책 1권, 요청 6개)
sbatch scripts/slurm_eval.sbatch --config configs/dev.env --name smoke1 --only-books 32 --max-requests 6

# 3) 실험: 부하를 주고 기준 대비 판정
sbatch scripts/slurm_eval.sbatch --config configs/dev.env --name dev-r0.2 --rate 0.2 \
    --baseline results/baseline-serial

# 결과: results/<name>/{summary.json,tasks.log,requests.jsonl,gpu_mem.json,meta.json,judge.log}
```

`--books`는 생성되는 질문 자체를 바꿉니다(책 목록 전체에서 RNG 하나로 질문을 뽑기 때문에, 같은 요청 id라도 다른 질문이 됩니다). 일부 책만 돌릴 때는 `--only-books`를 쓰세요. 공식 10권 기준으로 질문을 만든 뒤 걸러 내므로 전체 실행과 비교할 수 있습니다. judge는 id별 정답(gold)이 다르면 FAIL로 판정합니다.

## 실험 → 이미지 검증 → 제출

| 단계 | 어디서 | 이미지 | 비고 |
|---|---|---|---|
| ① 실험 | Slurm + conda | – | `configs/*.env`로 실험하고 `judge.py`로 판정 |
| ② dev 이미지 | GitHub Actions `AISC dev image` | `ghcr.io/mye0n9/my-server-dev:<tag>` | **제출 아님.** 제출 workflow는 `my-server` 이름만 처리합니다 |
| ③ 검증 | Slurm GPU 노드 | dev 이미지 그대로 실행 | (준비 중) |
| ④ 제출 | `scripts/submit.sh` | 검증한 digest를 `my-server:<tag>`로 복사 | **사용자 지시가 있을 때만** |

dev 이미지 빌드 (workflow가 기본 branch에 있어야 실행할 수 있습니다):
```bash
# Actions 탭 → "AISC dev image" → Run workflow (config, tag 입력)
# 또는
gh workflow run aisc-dev-image.yml -f config=configs/kv-int8pth.env -f tag=int8-v1
```
- workflow는 `my-server-dev`에만 push합니다. 이름이 제출 이미지와 같거나, 태그가 `latest`이거나, 정확도 기준값 전용 설정이면 거부합니다.
- **`ghcr.io/mye0n9/my-server`에 `latest`가 아닌 태그를 push하면 곧바로 제출됩니다.** 손으로 push하지 마세요.

## RTX 3090과 평가 환경(A100)의 차이

- 메모리: 3090은 장치 전체가 24GiB(실사용 약 23.6GiB)라 상한은 비슷하지만, A100보다 KV에 쓸 공간이 약 1GiB 적습니다. 3090에서 통과하면 메모리 면에서는 대체로 안전합니다.
- 속도: BF16 연산은 약 1/4, 메모리 대역폭은 약 0.6배입니다. QPS와 지연시간의 절대값은 비교할 수 없고, 같은 GPU에서 설정끼리 상대 비교에만 쓰세요. SLO 판정도 같은 GPU의 기준 실행과 비교하므로 상대적으로는 유효합니다.
- 컨테이너: 로컬 native 모드는 `--cap-drop ALL`과 `/model` 읽기 전용을 재현하지 않습니다. 제출 전에 Docker가 있는 머신에서 `--mode docker --image aisc-local:<tag>`로 한 번 확인하세요.
