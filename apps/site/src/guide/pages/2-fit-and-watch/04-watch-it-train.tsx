import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { key } from 'omai-engine/random'
import { svc } from 'omai-engine/svm'
import { metricSeries } from 'omai-engine/trace'
import { cartesian, lines } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Watch it train',
  lede: 'A fit writes what it did to a tape, step by step; you choose what goes on it.',
  body: [
    "An iterative fit is an algorithm run one step at a time, and each step can write to named channels: the objective, a gap, the coefficients, the rows it touched. Nothing is recorded unless you ask: `estimator.withObservables({ fit: { ... } })` switches channels on by name, and the names are checked against the estimator's own table (`estimator.channels`).",
    'The fitted model keeps the tape as `fitted.run`. Functions in `omai-engine/trace` read it: `metricSeries(run, name)` gives the values of one channel against the step, `tensorSeries` the same for tensors.',
    'A fitted model also returns exposition records (`fitted.exposition`): plain data that says what the model is, such as a coefficient table or a decision surface. The render package draws them; page 7 shows how.',
    'Below, a support vector classifier is fitted to the two-moons dataset with two channels of its solver switched on.',
  ],
  reading: [
    'The solver maximises the dual objective; the gap between it and the primal objective is how far it is from the optimum. The gap falls in steps as pairs of rows are updated, and the fit stops when it is small enough.',
  ],
  api: ['trace', 'svm', 'exposition'],
  examples: ['trace/session', 'networks/classification'],
  next: [
    'Switch on `solver/support` as well and draw the number of support vectors against the step.',
    'Raise `C` to 20: the fit takes more steps. Why?',
    'Read `fitted.exposition` and look at the kinds of record it holds.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const { data } = generate(moons, { knobs: { n: 120, noise: 0.25 }, key: key(0) })
  // Nothing is recorded unless asked for: switch on two channels of the solver.
  const model = svc({ kernel: 'rbf', C: 1 })
  const watched = model.withObservables({ fit: { 'solver/dual': true, 'solver/gap': true } })
  const fitted = watched.fit(data)
  // The tape of the fit, read back by channel name.
  const dual = metricSeries(fitted.run, 'solver/dual')
  const gap = metricSeries(fitted.run, 'solver/gap')
  const curves = [
    { x: dual.steps, y: dual.values, name: 'dual objective' },
    { x: gap.steps, y: gap.values, name: 'duality gap' },
  ]
  return cartesian([lines(curves, { mode })], {
    mode,
    x: { label: 'step of the solver' },
    y: { label: 'value' },
  })
}
// endregion
