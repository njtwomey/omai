import { odeint } from 'omai-engine/dynamics/ode'
import { concat, linspace, mul, neg, sin, sub, take, type Value } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Dynamics and control',
  lede: 'Systems that change in time: equations of motion, filters, controllers and random processes.',
  body: [
    '`omai-engine/dynamics` solves ordinary differential equations (explicit and implicit Runge-Kutta, adaptive steps, the adjoint method for gradients), filters noisy observations of a state (Kalman, extended, unscented, particle filters and smoothers), identifies systems from data, and controls them (PID, LQR, model-predictive control). `omai-engine/systems` has linear systems in transfer-function and state-space form, with step and frequency responses; `omai-engine/stochastic` has random processes (Brownian motion, SDE solvers, point processes, branching processes) and diffusion models.',
    'Below, a pendulum with friction, θ″ = -sin θ - c θ′, is solved by `odeint` from 2.5 radians at rest, for three amounts of friction.',
  ],
  reading: [
    "Without friction the pendulum swings for ever with the same amplitude; its period is longer than a small swing's, since sin θ < θ. With friction the swings shrink; with c = 2.5 the pendulum creeps back to rest without crossing zero (overdamped).",
  ],
  api: ['dynamics', 'systems', 'stochastic'],
  examples: ['dynamics/ode', 'dynamics/lorenz', 'dynamics/kalman'],
  next: [
    'Start from 3.1 radians, near the top, and see how long the first swing takes.',
    'Draw the phase portrait: θ′ against θ.',
    'Add a PID controller that holds the pendulum at 1 radian.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const t = linspace(0, 20, 400)
  // The state is [angle, angular velocity].
  const pendulum = (friction: number) => (_t: number, y: Value) => {
    const angle = take(y, [0])
    const velocity = take(y, [1])
    const acceleration = sub(neg(sin(angle)), mul(velocity, friction))
    return concat([velocity, acceleration])
  }
  const frictions = [0, 0.3, 2.5]
  const curves = frictions.map((c) => {
    const path = odeint(pendulum(c), [2.5, 0], t)
    return { x: t, y: take(path, [0], 1), name: `friction c = ${c}` }
  })
  return cartesian([lines(curves, { mode })], {
    mode,
    x: { label: 'time' },
    y: { label: 'angle θ (radians)' },
  })
}
// endregion
