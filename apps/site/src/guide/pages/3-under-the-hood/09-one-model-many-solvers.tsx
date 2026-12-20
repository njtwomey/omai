import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { linearModel } from 'omai-engine/linear'
import { key } from 'omai-engine/random'
import { add, item, maximum, min, sub, type Tensor } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'One model, many solvers',
  lede: 'A model is an objective; the solver that minimises it is an option.',
  body: [
    "Logistic regression is not a fitting method. It is an objective: the average log loss of a linear score, here with a small ridge penalty. Many solvers minimise it, and in this library the solver is one of the model's options (`solver`), filled from a shared table of solvers in `omai-engine/optim`.",
    'First-order solvers use the gradient only: `gradientDescent`, and `gradient`, which takes stochastic steps on minibatches. Second-order ones use curvature: `newton` and the quasi-Newton `bfgs` and `lbfgs`. A solver for one family, such as `irls` for generalised linear models, sits beside them as one more choice.',
    'Below, the same model is fitted four times, once per solver, with the objective recorded at every step. Each curve is the objective minus the lowest value any of them reached.',
  ],
  reading: [
    'Both axes are logarithmic. Newton reaches the optimum in five steps, L-BFGS in about ten and gradient descent in about thirty; the curves stop at the floor of 1e-12. The stochastic `gradient` solver sees one minibatch per step with a fixed learning rate and is still far off after a thousand. All four minimise the same objective: their coefficients differ only by what each left undone.',
  ],
  api: ['linear', 'optim', 'losses'],
  examples: ['optim/optimisers', 'autodiff/newton'],
  next: [
    'Add `irls` and `conjugateGradient` to the list.',
    'Raise `alpha`: the problem is better conditioned and the first-order solvers catch up.',
    "Fit a Poisson model (`family: 'poisson'`) with the same solvers.",
  ],
}

// region
export function figure(mode: ColourMode) {
  const { data } = generate(moons, { knobs: { n: 150, noise: 0.25 }, key: key(0) })
  // One model, four solvers; each fit records its objective at every step.
  const solvers = ['gradientDescent', 'gradient', 'lbfgs', 'newton'] as const
  const watch = { fit: { 'solver/objective': true } } as const
  const fits = solvers.map((solver) => {
    const model = linearModel({ family: 'binomial', alpha: 0.01, solver })
    return model.withObservables(watch).fit(data)
  })
  type Trace = { steps: Tensor; values: Tensor }
  const traces = fits.map((fitted) => fitted.observed['solver/objective'] as Trace)
  // The lowest objective any solver reached.
  const lowest = Math.min(...traces.map((t) => item(min(t.values))))
  const curves = traces.map((t, i) => ({
    x: add(t.steps, 1),
    y: maximum(sub(t.values, lowest), 1e-12),
    name: solvers[i] ?? '',
  }))
  return cartesian([lines(curves, { mode })], {
    mode,
    x: { label: 'step', scale: 'log' },
    y: { label: 'excess objective', scale: 'log' },
  })
}
// endregion
