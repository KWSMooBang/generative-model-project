# Goal-selection bias vs spread ratio (exact prior score, 5 seeds, mean ± std)

Wide-goal share of the samples (exact posterior in the first column); TV = mode-mass total variation.

| ratio | exact | ΠGDM | projection | best DPS ζ (TV) | DPS ζ=0.005 TV | DPS ζ=0.01 TV | DPS ζ=0.02 TV | DPS ζ=0.05 TV | DPS ζ=0.1 TV | DPS ζ=0.2 TV |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.400 | 0.373 ± 0.010 | 0.427 ± 0.009 | 0.005 (0.017) | 0.017 | 0.018 | 0.035 | 0.057 | 0.079 | 0.103 |
| 1.5 | 0.374 | 0.372 ± 0.011 | 0.428 ± 0.009 | 0.01 (0.010) | 0.027 | 0.010 | 0.012 | 0.037 | 0.074 | 0.132 |
| 2 | 0.346 | 0.370 ± 0.010 | 0.426 ± 0.010 | 0.02 (0.016) | 0.053 | 0.031 | 0.016 | 0.023 | 0.079 | 0.161 |
| 3 | 0.293 | 0.369 ± 0.010 | 0.423 ± 0.009 | 0.05 (0.010) | 0.100 | 0.076 | 0.057 | 0.010 | 0.093 | 0.187 |
| 4 | 0.250 | 0.365 ± 0.010 | 0.420 ± 0.010 | 0.05 (0.007) | 0.133 | 0.109 | 0.082 | 0.007 | 0.088 | 0.171 |
| 6 | 0.191 | 0.350 ± 0.011 | 0.413 ± 0.010 | 0.05 (0.024) | 0.174 | 0.147 | 0.106 | 0.024 | 0.029 | 0.075 |

## Hypothesis checks

- ΠGDM: wide-goal excess -0.028 ± 0.010 at ratio 1 → +0.159 ± 0.011 at ratio 6: supports
- projection: wide-goal excess +0.027 ± 0.009 at ratio 1 → +0.222 ± 0.010 at ratio 6: supports
- DPS: fixed step sizes with TV ≤ 0.03 at every ratio: none (worst-case TV per ζ: 0.005: 0.174, 0.01: 0.147, 0.02: 0.106, 0.05: 0.057, 0.1: 0.093, 0.2: 0.187) → supports 'DPS needs retuning' (every ratio has a passing step size, none is shared)
