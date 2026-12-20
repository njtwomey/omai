import { generate } from 'omai-engine/data'
import { sineCurve } from 'omai-engine/datasets'
import { defineEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
import { crossValidate } from 'omai-engine/learn/model-selection'
import { key } from 'omai-engine/random'
import {
  asTensor,
  div,
  exp,
  linspace,
  matmul,
  mean,
  neg,
  primalOf,
  reshape,
  square,
  sub,
  sum,
  tensor,
  toFlat,
} from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Write your own model',
  lede: "A model written in a few lines on the estimator protocol gets the library's tools for free.",
  body: [
    '`defineEstimator` turns a spec into an estimator: a name, a kind (`regressor`, `classifier`, ...), what fitting keeps (plain data, so a fitted model can be saved and revived), and the verbs a fitted model answers. The default `score` of its kind comes with it.',
    'Because it follows the protocol, the new model works wherever a built-in one does: `with` copies it with other options, `crossValidate` and the searches of `omai-engine/tune` run it, and pipelines can hold it.',
    'Below, a kernel smoother (Nadaraya and Watson) is written from scratch. Fitting keeps the rows; a prediction is the average of the targets, each weighted by a Gaussian of its distance to the query. Its one option is the width of the Gaussian, and each width is scored by five-fold cross-validation.',
  ],
  reading: [
    "A narrow width follows the noise and a wide one flattens the wave; the cross-validated score, in the legend, is best in between. The page used no code of the library's beyond the protocol and tensor operations: that is all a model needs.",
  ],
  api: ['estimator', 'learn/model-selection'],
  examples: ['estimator/custom-model', 'learn/cross-validation'],
  next: [
    'Give the smoother a `predictInterval` from the weighted spread of the targets.',
    'Search the width with `gridSearchCv` instead of the fixed list.',
    'Make it a classifier: average one-hot labels instead of targets.',
  ],
}

// region
const kernelSmoother = defineEstimator(
  {
    name: 'kernel-smoother',
    kind: 'regressor',
    channels: NOTHING_TO_OBSERVE,
    // Fitting keeps the rows, as plain numbers.
    fit: (data) => ({ x: toFlat(asTensor(data.x)), y: toFlat(asTensor(data.y ?? [])) }),
    // A prediction averages the targets, weighted by a Gaussian of the distance.
    methods: (params, hyper) => ({
      predict: (x) => {
        const distance = sub(reshape(asTensor(x), [-1, 1]), reshape(tensor(params.x), [1, -1]))
        const weight = exp(neg(div(square(distance), 2 * hyper.width ** 2)))
        const average = div(matmul(weight, tensor(params.y)), sum(weight, 1))
        // A prediction is a plain tensor, outside any gradient.
        return primalOf(average)
      },
    }),
  },
  { width: 0.05 },
)

export function figure(mode: ColourMode) {
  const { data } = generate(sineCurve, { knobs: { n: 60, noise: 0.2 }, key: key(4) })
  const grid = reshape(linspace(0, 1, 200), [200, 1])
  // The same model at three widths, each scored by five-fold cross-validation.
  const widths = [0.01, 0.05, 0.25]
  const curves = widths.map((width) => {
    const model = kernelSmoother.with({ width })
    const folds = crossValidate(model, data, { cv: 5, scoring: 'r2' })
    const score = toFlat(mean(tensor(folds.testScores['r2'] ?? [])))[0] ?? 0
    const fitted = model.fit(data)
    return { x: grid, y: fitted.predict(grid), name: `width ${width}: CV R² ${score.toFixed(2)}` }
  })
  const rows = points([{ x: data.x, y: data.y, name: 'rows', colour: 'muted', size: 5 }], { mode })
  return cartesian([rows, lines(curves, { mode })], { mode, x: { label: 'x' }, y: { label: 'y' } })
}
// endregion
