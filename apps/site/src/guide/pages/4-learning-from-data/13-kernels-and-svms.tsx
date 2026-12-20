import { generate } from 'omai-engine/data'
import { sineCurve } from 'omai-engine/datasets'
import { kernelRidge } from 'omai-engine/kernel-methods'
import { key } from 'omai-engine/random'
import { linspace, reshape } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Kernels and SVMs',
  lede: 'A kernel measures how alike two inputs are; a kernel method fits a weighted sum of kernels centred on the rows.',
  body: [
    '`omai-engine/kernels` holds the kernels (RBF, Laplacian, Matérn, polynomial, periodic, and sums and products of them) and their Gram matrices. The kernel methods of `omai-engine/kernel-methods` and the support vector machines of `omai-engine/svm` take a kernel by name or as a value.',
    'Kernel ridge regression solves `(K + alpha I) c = y` and predicts `k(x) · c`. A support vector machine fits the same kind of sum, but only the rows on or past the margin (the support vectors) get a weight.',
    'Below, kernel ridge regression is fitted to a noisy sine with three kernels.',
  ],
  reading: [
    'The kernel decides what the fit can be. The RBF kernel gives a smooth curve; the Laplacian kernel a rough one that bends at every row; a cubic polynomial kernel gives a cubic, which cannot follow a whole period of the sine.',
  ],
  api: ['kernels', 'kernel-methods', 'svm'],
  examples: ['svm/classification', 'svm/regression', 'svm/anomaly'],
  next: [
    'Change `gamma` of the RBF kernel from 10 to 100.',
    'Read `looPredictions` from the fitted model: leave-one-out predictions with no refitting.',
    'Fit `svr` to the same rows and compare the support vectors with the rows kernel ridge uses (all of them).',
  ],
}

// region
export function figure(mode: ColourMode) {
  const { data } = generate(sineCurve, { knobs: { n: 40, noise: 0.15 }, key: key(6) })
  const grid = reshape(linspace(0, 1, 200), [200, 1])
  // The same regression with three kernels.
  const kernels = [
    { name: 'RBF', model: kernelRidge({ kernel: 'rbf', gamma: 10, alpha: 0.05 }) },
    { name: 'Laplacian', model: kernelRidge({ kernel: 'laplacian', gamma: 5, alpha: 0.05 }) },
    { name: 'cubic polynomial', model: kernelRidge({ kernel: 'poly', degree: 3, alpha: 0.05 }) },
  ]
  const curves = kernels.map(({ name, model }) => ({ x: grid, y: model.fit(data).predict(grid), name }))
  const rows = points([{ x: data.x, y: data.y, name: 'rows', colour: 'muted', size: 5 }], { mode })
  return cartesian([rows, lines(curves, { mode })], { mode, x: { label: 'x' }, y: { label: 'y' } })
}
// endregion
