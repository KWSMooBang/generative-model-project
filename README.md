# Training-Free Goal and Constraint Conditioning of Diffusion Policies via Posterior Sampling

430.758 (002) 생성 모델 미니 프로젝트 · Track B (Inverse Problems)

학습된 diffusion 모델을 prior로 두고, 재학습 없이 측정 y에 맞는 샘플을 만드는 세 근사
(DPS, ΠGDM, range–null-space projection; 강의 L15)를 재현하고, 같은 방법을 Diffusion Policy에 적용한다.

1. **재현**
   - L15 Fig. 1: 2-D 혼합분포, 가로 좌표만 측정 (y = 1.5, σ_y = 0.3).
     강의 숫자는 upper mode 정답 42% · DPS 18% · ΠGDM 41% · projection 47%.
   - MNIST: 하반부 inpainting (σ_y = 0.05)과 잡음 복원 (σ_y = 0.2). 재구성 품질, 다양성, 정규화 잔차.
2. **확장**: 목표 조건 없이 학습한 Diffusion Policy를 action prior로, 동역학을 forward operator로, 원하는 미래 상태를
   측정으로 두고, DPS·ΠGDM·projection으로 목표·부분 상태·waypoint 제약을 재학습 없이 건다.
   - 가설: 학습한 행동 분포 안이나 근처의 목표에서는 가이던스가 가이던스 없는 정책보다 목표 도달률과 제약 만족도를 높인다.
   - 부차 분석: 세 방법의 행동 다양성, 측정 잡음에 대한 강건성, 모호한 제약에서의 목표 선택 bias.
   - 과제: 정답 사후분포를 중요도 샘플링으로 계산할 수 있게 직접 만든 다중 목표 2-D reaching.
     선형 적분기(주)와 unicycle(비선형) 두 동역학.

## 설치

```bash
# PyTorch는 CUDA 버전에 맞게 먼저 설치 (https://pytorch.org)
pip install -e ".[dev,mnist]"
```

## 재현 명령

GPU가 필요한 명령은 `GPU=<번호>`로 장치를 고른다 (예: `make mnist GPU=2`). Python 경로가 다르면 `PY=/path/to/python`.
시간은 RTX 4090 한 장 기준이다.

| 명령 | 내용 | 결과 | 시간 |
|---|---|---|---|
| `make test` | 단위 테스트 (강의 해석해, Tweedie, 정답 사후분포, 연산자, 과제 생성기) | | CPU 수 초 |
| `make fig1` | L15 Fig. 1 재현 (**파라미터 placeholder**) | `results/summary/repro_fig1.md`, `paper/figures/fig1_repro.pdf` | CPU 15초 |
| `make mnist` | 분류기·denoiser 학습, 네 방법 × 두 과제 × 시드 5개 | `results/summary/repro_mnist.md`, `paper/figures/mnist_*.png` | GPU 약 1시간 |
| `make nav` | 시연 생성, 정책 5개 학습, 8개 시나리오 + sweep (선형) | `results/summary/ext_nav.md`, `paper/figures/ext_nav_trajectories.png` | GPU 약 1시간 |
| `make nav-unicycle` | 같은 실험, unicycle 동역학 | `results/summary/ext_nav_unicycle.md`, `paper/figures/ext_nav_unicycle_trajectories.png` | GPU 약 1시간 |
| `make sweep` | 목표 선택 bias vs 퍼짐 비율 (정확한 prior) | `results/summary/ext_spread_sweep.md`, `paper/figures/spread_sweep.png` | CPU 수 분 |
| `make pilot` | 퍼짐 비율 파일럿 (비율 4 한 점) | `results/summary/pilot_spread.md` | CPU 20초 |
| `make proposal` | 제안서 | `paper/proposal/proposal.pdf` | |
| `make paper` | 결과 파일에서 표·그림 생성 후 보고서 컴파일 | `paper/tables/*.tex`, `paper/figures/fig_*.pdf`, `paper/main.pdf` | CPU 수 분 |

참조 사후분포의 궤적 다양성: `python scripts/analysis/reference_diversity.py configs/ext_nav.yaml configs/ext_nav_unicycle.yaml`
→ `results/summary/reference_diversity.md`.

## 주요 결과 (시드 5개 평균, 자세한 값은 results/summary/)

- **MNIST**: inpainting PSNR DPS 16.8 / ΠGDM 15.1 / projection 12.9, 분류 정확도 0.92 / 0.84 / 0.54.
  정규화 잔차는 projection 0 (잡음까지 맞춤), DPS 1보다 작음, ΠGDM 1보다 큼으로 L15의 예측과 같은 방향.
- **확장 (선형)**: 학습 분포 안 목표의 성공률이 가이던스 없음 0.14 → DPS·projection 1.00, ΠGDM 0.73.
  분포 밖 목표에서도 DPS·projection은 도달하지만 시연 분포를 벗어나서 도달하고, 정답 사후분포는 거의 도달하지 않는다.
  측정 잡음이 크면 ΠGDM이 가장 강하다. waypoint만 제약하면 projection 궤적은 waypoint 뒤에서 흩어진다.
- **확장 (unicycle)**: DPS 1.00, ΠGDM 0.70. DPS 궤적 다양성은 참조의 1/4–1/5, ΠGDM은 약 2배 (과신 vs 너무 넓음).
  멀리 벗어난 목표에서는 두 방법 모두 실패하고 DPS는 발산한다.
- **목표 선택 bias**: 퍼짐 비율 1 → 6에서 정답의 넓은 목표 비율 0.40 → 0.19, ΠGDM 0.37 → 0.35, projection 0.43 → 0.41.
  DPS는 비율마다 맞는 ζ가 다르다 (모든 비율에 통하는 하나의 ζ 없음).

## 규약 (L15를 따른다)

- t = 0이 노이즈, t = 1이 데이터: x_t = t·x + (1−t)·ε. Euler 샘플러 x ← x + (t_{k+1} − t_k)(x̂_y − x)/(1 − t_k).
- 사후 추정: x̂_y = x̂ + ((1−t)²/t)·∇log p_t(y | x_t) (L15 slide 10).
- DPS (Alg. 2.2): x ← x − ζ∇‖y − A x̂‖². 논문의 ζ′/‖r‖ 정규화는 쓰지 않는다. ζ는 held-out 설정에서 고른다.
- ΠGDM (Def. 2.3): r_t² = (1−t)²/(t² + (1−t)²). 비선형 A는 x̂에서 선형화한다 (강의 밖 확장).
- Projection (Alg. 2.5): x̂_y = A⁺y + (I − A⁺A)x̂. 의사역이 없는 연산자(unicycle)에는 적용하지 않는다.
- 학습된 네트워크는 flow 경로의 velocity를 예측하고 x̂ = x_t + (1−t)·v로 바꿔 쓴다.

## 구조

```
invdp/            재사용 코드
  path.py         L15 규약 (보간, r_t², 시간 격자, Euler 스텝)
  sampler.py      모든 방법이 공유하는 샘플러
  methods/        dps.py, pigdm.py, projection.py (+ 가이던스 없는 Unguided)
  priors/         같은 인터페이스 x̂(x_t, t): gaussian, gmm(해석적, 정확), learned(네트워크 래퍼)
  operators/      linear.py (Mask, MatrixOperator), dynamics.py (LinearIntegrator, Unicycle)
  exact.py        정답 사후분포: GMM + 선형 측정 닫힌 형태 / 중요도 샘플링
  metrics.py      모드 비율 오차, 측정 잔차, PSNR, sliced W2
  nav.py          reaching 과제와 시연 생성기 (선형, unicycle)
  nets/           MNIST UNet, 평가용 분류기, Diffusion Policy (1D temporal CNN)
configs/          실험 하나 = YAML 하나
scripts/          run_inverse / run_mnist / run_nav / run_spread_sweep, 학습, 시연 생성, plot/, analysis/
tests/            구현이 강의와 맞는지 확인하는 테스트
paper/            proposal/, main.tex, figures/ (스크립트가 생성)
```

## 결과 기록 규칙

- 모든 결과 json에 config 해시, 체크포인트를 포함한 입력 해시(`inputs_hash`), 코드 해시, git commit을 기록한다.
  요약 스크립트는 현재 입력과 해시가 같은 실행만 쓰고, 빠지거나 오래된 실행은 WARNING으로 표시한다.
- 논문의 표는 `results/summary/`에서만, 그림은 스크립트가 만든 `paper/figures/`에서만 가져온다.
- `results/`의 원본 실행 결과, `data/`, `checkpoints/`, `logs/`는 git에 넣지 않는다.

## 열린 문제

- `configs/repro_fig1.yaml`의 혼합분포 파라미터, DPS ζ, 스텝 수는 슬라이드에 없어 **placeholder**다.
  정답 upper mode가 42%가 되도록만 맞춰 두었다. 강의 설정을 받으면 교체한다 (그 전까지 Fig. 1 결과는 커밋하지 않는다).
- 분포 밖 목표에서는 중요도 샘플링 참조의 ESS가 1–40이라 참조값을 믿을 수 없다 (요약표에 low ESS로 표시).
- MNIST inpainting의 샘플당 시간은 정책 학습과 GPU를 함께 쓰던 때 측정해 편차가 크다.
