#!/usr/bin/env python
"""Generate demonstrations for the multi-goal 2-D reaching task (extension stage, 12/10-12/15).

The generator is a known distribution, so the exact posterior stays computable:
- observation o: start position (sampled from a small region; evaluation uses fixed starts)
- action chunk A: 16 steps x 2, p(A | o) = mixture over goals; each component is a smooth
  velocity profile toward its goal plus noise whose size scales with speed
  (far goals end up more spread out: the spread ratio of the extension hypothesis)
- dynamics: invdp.operators.LinearIntegrator or Unicycle (actions = (v, w))
- output: data/nav/demos.pt with o, A, goal label, and the generator parameters
"""
raise SystemExit("TODO: demonstration generator is not implemented yet (extension stage)")
