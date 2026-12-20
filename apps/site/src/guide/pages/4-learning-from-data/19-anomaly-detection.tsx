import { isolationForest } from 'omai-engine/anomaly'
import { generate } from 'omai-engine/data'
import { blobsWithOutliers } from 'omai-engine/datasets'
import { key } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { cartesian, points } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide
import { fieldOn, planeFigure, planeOver } from '../../plane.ts' // hide

export const recipe: GuidePage = {
  title: 'Anomaly detection',
  lede: 'Rows that do not belong, scored by how easily they are told apart from the rest.',
  body: [
    '`omai-engine/anomaly` holds detectors: isolation forests, local outlier factors, one-class models, histogram and copula scores (`hbos`, `ecod`, `copod`), autoencoder and forecast-residual detectors, and detectors for streams. Each fits rows with no labels, gives an anomaly score per row and `predict`s -1 for the rows it flags.',
    'An isolation forest grows random trees on subsamples. An anomaly is isolated by few random cuts, so its path from the root is short; the score is a function of the mean path length.',
    "Below, a forest of 100 trees is fitted to two groups of rows with a tenth of the rows scattered as outliers; the dataset's truth says which.",
  ],
  reading: [
    'The shading is the score: dark where rows are dense, light far from them. Ringed rows are the ones the forest flags. Most true outliers (orange) are ringed; a few lie close to a group and look like any other row.',
  ],
  api: ['anomaly'],
  examples: ['svm/anomaly'],
  next: [
    'Raise `contamination` to 0.2 and count the flagged inliers.',
    'Replace the forest with `localOutlierFactor` and compare the shading.',
    'Use `detectionCurve` with the truth to draw precision against recall.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const knobs = { n: 300, contamination: 0.1 }
  const { data } = generate(blobsWithOutliers, { knobs, key: key(0) })
  const forest = isolationForest({ nEstimators: 100, contamination: 0.1 })
  const fitted = forest.fit(data, { key: key(2) })
  // The score over a grid, and the rows the forest flags (-1).
  const plane = planeOver(data.x)
  const scores = fitted.anomalyScores(plane.grid)
  const flags = toFlat(fitted.predict(data.x))
  const flagged = plane.rows.filter((_, i) => flags[i] === -1)
  // The truth: 1 for a planted outlier.
  const groups = toFlat(data.y).map((v) => (v === 1 ? 'outlier (truth)' : 'inlier (truth)'))
  const rows = points([{ x: plane.rows, groups, size: 5 }], { mode })
  const rings = points([{ x: flagged, name: 'flagged', colour: 'none', size: 12 }], {
    mode,
    outline: { colour: 'fg', width: 1.5 },
  })
  return cartesian([...fieldOn(plane, scores, 'anomaly score', mode), rows, rings], {
    mode,
    figure: planeFigure(mode),
    x: { label: 'x₁', limits: [...plane.window.x] },
    y: { label: 'x₂', limits: [...plane.window.y] },
  })
}
// endregion
