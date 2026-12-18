import { learnGolden, num } from '../../testing/learn.ts'
import { fromStorage, type Tensor, tensor, toFlat } from '../tensor/index.ts'
import { type FittedTree, refitTree } from '../trees/index.ts'
import { type GradientBoostingParams, stagedRawOf } from './_boosting.ts'
import { refreshBoosting } from './refresh.ts'

/** A tree from the arrays of a scikit-learn tree, with the values given and nothing else known. */
function treeOf(
  [feature, threshold, left, right]: readonly Tensor[],
  value: readonly (readonly number[])[],
  task: 'classification' | 'regression',
  classes: readonly number[],
): FittedTree {
  const nodes = toFlat(feature as Tensor).length
  const zeros = toFlat(feature as Tensor).map(() => 0)
  return {
    task,
    classes: [...classes],
    nFeatures: 3,
    feature: [...toFlat(feature as Tensor)],
    threshold: [...toFlat(threshold as Tensor)],
    left: [...toFlat(left as Tensor)],
    right: [...toFlat(right as Tensor)],
    value: value.map((v) => [...v]),
    impurity: zeros,
    nSamples: zeros,
    weightedNSamples: zeros,
    missingLeft: Array.from({ length: nodes }, () => false),
    categories: Array.from({ length: nodes }, () => []),
  }
}

learnGolden('Leaf refresh against scikit-learn routing and numpy arithmetic', 'ensembles/refresh', {
  refitTree: ([feature, threshold, left, right, old, fresh, target, weights]) => {
    const values = old as Tensor
    const classification = values.shape.length === 2
    const rows = classification ? toFlat(values).length / (values.shape[1] ?? 1) : toFlat(values).length
    const width = classification ? (values.shape[1] ?? 1) : 1
    const flat = toFlat(values)
    const value = Array.from({ length: rows }, (_, node) =>
      Array.from({ length: width }, (_, c) => flat[node * width + c] ?? 0),
    )
    const tree = treeOf(
      [feature, threshold, left, right] as Tensor[],
      value,
      classification ? 'classification' : 'regression',
      classification ? Array.from({ length: width }, (_, c) => c) : [],
    )
    const refit = refitTree(tree, { x: fresh as Tensor, y: target as Tensor, weights: weights as Tensor })
    return {
      value: tensor(classification ? refit.value : refit.value.map((v) => v[0] ?? 0)),
      impurity: tensor(refit.impurity),
      nSamples: tensor(refit.nSamples),
      weightedNSamples: tensor(refit.weightedNSamples),
    }
  },
  refreshBoosting: ([x, y, sizes, feature, threshold, left, right, value, init], p) => {
    const classes = num(p, 'classes')
    const rate = num(p, 'learningRate')
    const outputs = classes <= 2 ? 1 : classes
    const counts = toFlat(sizes as Tensor)
    const arrays = [feature, threshold, left, right, value].map((t) => toFlat(t as Tensor))
    const trees: FittedTree[] = []
    let at = 0
    for (const size of counts) {
      const slice = (a: readonly number[]): Tensor => tensor(a.slice(at, at + size))
      trees.push(
        treeOf(
          [slice(arrays[0] ?? []), slice(arrays[1] ?? []), slice(arrays[2] ?? []), slice(arrays[3] ?? [])],
          (arrays[4] ?? []).slice(at, at + size).map((v) => [v]),
          'regression',
          [],
        ),
      )
      at += size
    }
    const stages = Array.from({ length: trees.length / outputs }, (_, m) => trees.slice(m * outputs, (m + 1) * outputs))
    const params: GradientBoostingParams = {
      init: [...toFlat(init as Tensor)],
      stages,
      learningRate: rate,
      loss: classes === 0 ? 'squared_error' : 'log_loss',
      classes: Array.from({ length: classes }, (_, c) => c),
      nFeatures: 3,
    }
    const refreshed = refreshBoosting({ params }, { x: x as Tensor, y: y as Tensor })
    const staged = stagedRawOf(refreshed, x as Tensor, true)
    const n = (x as Tensor).shape[0] ?? 0
    const leaves = refreshed.stages.flatMap((stage) =>
      stage.flatMap((tree) => tree.value.flatMap((v, node) => (tree.left[node] === -1 ? [v[0] ?? 0] : []))),
    )
    return {
      staged: fromStorage(Float64Array.from(staged.flatMap((f) => [...f])), [staged.length, n, outputs], 'float64'),
      leaves: tensor(leaves),
    }
  },
})
