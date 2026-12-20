import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { key } from 'omai-engine/random'
import { svc } from 'omai-engine/svm'
import { metricSeries } from 'omai-engine/trace'
import { cartesian, lines } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Sessions',
  lede: 'Run a fit a few steps at a time, go back to any step, and fork it with other options.',
  body: [
    '`estimator.session(data, { key })` opens the fit without running it. `advance({ steps })` runs some steps and pauses; `advance()` runs to the end. The session keeps enough of the run to go back: `fittedAt(t)` is the model as it was at step t, with all its verbs.',
    '`fork(t, { config })` starts a second session from step t with some options changed. The first session is not touched, so the two can be compared step by step.',
    '`probe(t, name)` asks the model at step t for a record, such as `model/decision-surface`, without rerunning anything.',
    'Below, a support vector classifier is paused after three steps and forked there with a larger penalty `C`; both run to the end.',
  ],
  reading: [
    'The two runs share their first three steps. After the fork, the run with the larger penalty starts far from its optimum (the axis is logarithmic) and takes many more steps to close its gap; it ends with a higher accuracy on the training rows. The legend gives the accuracy of each at its end, read with `fittedAt`.',
  ],
  api: ['trace', 'estimator'],
  examples: ['trace/session', 'timeseries/changepoints'],
  next: [
    'Fork at step 20 instead of step 3.',
    'Probe both sessions for `model/decision-surface` at their last step and compare the boundaries.',
    'Call `fittedAt(3).score(data)` to see how good the model was after three steps.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const { data } = generate(moons, { knobs: { n: 120, noise: 0.25 }, key: key(0) })
  const model = svc({ kernel: 'rbf', C: 1 }).withObservables({ fit: { 'solver/gap': true } })
  // Open the fit as a session and pause it after three steps.
  const run = model.session(data, { key: key(1) })
  run.advance({ steps: 3 })
  // Fork at step 3 with a larger penalty; the first session is untouched.
  const fork = run.fork(3, { config: { C: 20 } })
  // Run both to the end.
  run.advance()
  fork.advance()
  // Each session's model at its last step.
  const first = run.fittedAt(run.t).score(data)
  const second = fork.fittedAt(fork.t).score(data)
  const a = metricSeries(run.run(), 'solver/gap')
  const b = metricSeries(fork.run(), 'solver/gap')
  const curves = [
    { x: a.steps, y: a.values, name: `C = 1: accuracy ${first.toFixed(2)}` },
    { x: b.steps, y: b.values, name: `C = 20 from step 3: accuracy ${second.toFixed(2)}` },
  ]
  return cartesian([lines(curves, { mode })], {
    mode,
    x: { label: 'step' },
    y: { label: 'gap', scale: 'log' },
  })
}
// endregion
