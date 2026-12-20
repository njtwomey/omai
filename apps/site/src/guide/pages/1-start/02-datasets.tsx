import { bayesPredict, generate, withOutliers } from 'omai-engine/data'
import { dataCheck } from 'omai-engine/data-check'
import { sineCurve } from 'omai-engine/datasets'
import { key } from 'omai-engine/random'
import { linspace, reshape, toFlat, type Value } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Datasets that carry their truth',
  lede: 'A generated dataset comes with what made it, so a model can be judged against the truth and not only against noise.',
  body: [
    'The datasets in `omai-engine/datasets` are generators: `generate(sineCurve, { knobs, key })` returns the rows and a truth. For a regression the truth holds the true function and the noise level; for a classification, the true boundary and the Bayes error rate.',
    'Modifiers in `omai-engine/data` spoil a dataset in a known way and say where: `withOutliers`, `withLabelNoise`, `withMissing`, `withCovariateShift` and more. The truth records which rows they touched.',
    '`dataCheck` reads any dataset as if you had been handed it: constant columns, copies, leaks, labels that look wrong, outliers, drift. Every finding names its rows.',
    'Below, a noisy sine has a tenth of its targets spoiled. The check of targets that look wrong is asked to find them, and the figure compares what it flagged with what the truth says.',
  ],
  reading: [
    'The dashed curve is the true function, the best any model could do. Rings mark the rows the truth says were spoiled; crosses mark the rows the check flagged. Here every ring has its cross. With a smaller `scale` some spoiled rows land near the curve and pass for ordinary ones.',
  ],
  api: ['datasets', 'data', 'data-check'],
  examples: ['ensembles/bart', 'svm/anomaly'],
  next: [
    'Set `scale` to 1.5: how many does the check still find?',
    "Spoil the features instead of the targets (`target: 'features'`).",
    'Try another generator from `omai-engine/datasets`, such as `twoMoons`, and read its truth.',
  ],
}

// region
export function figure(mode: ColourMode) {
  // Rows from a generator, with the truth that made them.
  const clean = generate(sineCurve, { knobs: { n: 80, noise: 0.1 }, key: key(1) })
  // Spoil a tenth of the targets; the truth records which rows.
  const spoiled = withOutliers(clean, { fraction: 0.1, target: 'targets', scale: 4, key: key(2) })
  const { data, truth } = spoiled
  // Check the rows as you would any dataset you were handed.
  const report = dataCheck(data, { checks: ['labels'] })
  const flagged = report.findings.flatMap((f) => f.rows)
  // The truth keeps a 0/1 mask of the rows it spoiled.
  const mask = toFlat(truth.latents?.['outliers'] as Value)
  const planted = mask.flatMap((m, i) => (m === 1 ? [i] : []))
  // The true function on a grid: the best prediction any model could make.
  const grid = reshape(linspace(0, 1, 200), [200, 1])
  const best = bayesPredict(truth, grid)
  const x = toFlat(data.x)
  const y = toFlat(data.y)
  const at = (rows: number[]) => ({ x: rows.map((i) => x[i] ?? 0), y: rows.map((i) => y[i] ?? 0) })
  return cartesian(
    [
      lines([{ x: grid, y: best, name: 'true function', dash: 'dashed', colour: 'muted' }], { mode }),
      points([{ x, y, name: 'rows', size: 5 }], { mode }),
      points([{ ...at(planted), name: 'spoiled', colour: 'none', size: 13 }], {
        mode,
        outline: { colour: 'tab3', width: 2 },
      }),
      points([{ ...at(flagged), name: 'flagged', colour: 'fg', size: 9, symbol: 'cross' }], { mode }),
    ],
    { mode, x: { label: 'x' }, y: { label: 'y' } },
  )
}
// endregion
