# Posterior Sampling for Diffusion Policies

430.758 (002) 생성 모델 미니 프로젝트 · Track B (Inverse Problems)

학습된 diffusion 모델을 prior로 두고, 재학습 없이 측정 y에 맞는 샘플을 만드는 세 근사
(DPS, ΠGDM, range–null-space projection; 강의 L15)를 재현하고, 같은 방법을 Diffusion Policy에 적용한다.

1. **재현**
   - L15 Fig. 1 (주): 2-D 혼합분포, 가로 좌표만 측정 (y = 1.5, σ_y = 0.3).
     강의 숫자는 upper mode 정답 42% · DPS 18% · ΠGDM 41% · projection 47%.
   - MNIST (보조): inpainting과 잡음 복원, 측정 잔차로 bias 측정.
2. **확장**: Diffusion Policy를 action prior로, 동역학을 forward operator로 두고 training-free로 적용한다.
   - 질문: 측정에 맞는 action 중에서 목표(모드)를 정답 사후분포의 비율대로 고르는가?
   - 가설: 목표마다 측정 공간에서 퍼진 정도가 다르면 ΠGDM과 projection은 더 퍼진 목표를 너무 자주 고르고,
     퍼짐 비율이 클수록 오차가 커진다. DPS는 퍼짐 비율마다 다시 튜닝한 ζ에서만 정답 비율을 맞춘다.
   - 파일럿 (`configs/pilot_spread.yaml`, 정확한 prior, 퍼짐 0.15 vs 0.6): 정답 0.75, ΠGDM 0.64, projection 0.58,
     DPS 0.62 (ζ=0.005) → 0.75 (ζ=0.05) → 0.99 (ζ=1).

## 설치

```bash
# PyTorch는 CUDA 버전에 맞게 먼저 설치 (https://pytorch.org)
pip install -e ".[dev]"          # MNIST 단계에서는 ".[dev,mnist]"
```

## 재현 명령

| 명령 | 내용 | 상태 | 시간 (참고) |
|---|---|---|---|
| `make test` | 단위 테스트 (강의 해석해, Tweedie, 정답 사후분포, 연산자) | 구현 | CPU 수 초 |
| `make fig1` | L15 Fig. 1 재현 → `results/summary/repro_fig1.md`, `paper/figures/fig1_repro.pdf` | 구현 (파라미터 placeholder) | CPU 약 15초 |
| `make pilot` | 확장 가설 파일럿 → `results/summary/pilot_spread.md` | 구현 | CPU 약 20초 |
| `make proposal` | 제안서 → `paper/proposal/proposal.pdf` | 구현 | |
| `make mnist` | MNIST 재현 | TODO (12/3–12/9) | |
| `make sweep` | 확장: 해석적 prior에서 퍼짐 비율 sweep | TODO | |
| `make nav` | 확장: 학습된 Diffusion Policy | TODO (12/10–12/15) | |

Python 경로가 다르면 `make fig1 PY=/path/to/python`.

## 규약 (L15를 따른다)

- t = 0이 노이즈, t = 1이 데이터: x_t = t·x + (1−t)·ε. Euler 샘플러 x ← x + (t_{k+1} − t_k)(x̂_y − x)/(1 − t_k).
- 사후 추정: x̂_y = x̂ + ((1−t)²/t)·∇log p_t(y | x_t) (L15 slide 10).
- DPS (Alg. 2.2): x ← x − ζ∇‖y − A x̂‖². 논문의 ζ′/‖r‖ 정규화는 쓰지 않는다.
- ΠGDM (Def. 2.3): r_t² = (1−t)²/(t² + (1−t)²). 비선형 A는 x̂에서 선형화한다 (강의 밖 확장).
- Projection (Alg. 2.5): x̂_y = A⁺y + (I − A⁺A)x̂. 의사역이 없는 연산자에는 적용하지 않는다.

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
  build.py        config → prior, operator, method
  nets/           MNIST UNet, Diffusion Policy denoiser (TODO)
configs/          실험 하나 = YAML 하나
scripts/          run_inverse.py, aggregate.py, plot/, 학습·시연 생성 (TODO)
tests/            구현이 강의와 맞는지 확인하는 테스트
paper/            proposal/, main.tex, figures/ (스크립트가 생성)
```

## 결과 기록 규칙

- 실행 단위는 (prior, operator, method, seed). 결과는 `results/<실험>/<방법>/seed_k/metrics.json`에
  config 경로와 git commit과 함께 저장된다.
- 논문의 표는 `scripts/aggregate.py`가 만든 `results/summary/`에서만, 그림은 `scripts/plot/`에서만 가져온다.
- `results/`의 원본 실행 결과와 `data/`, `checkpoints/`는 git에 넣지 않는다.

## 열린 문제

- `configs/repro_fig1.yaml`의 혼합분포 파라미터, DPS ζ, 스텝 수는 슬라이드에 없어 **placeholder**다.
  정답 upper mode가 42%가 되도록만 맞춰 두었다. 강의 설정을 받으면 교체한다.
