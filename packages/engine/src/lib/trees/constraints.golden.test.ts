import { learnGolden, num, str } from '../../testing/learn.ts'
import { sliceAxis, type Tensor } from '../tensor/index.ts'
import type { Criterion } from './criteria.ts'
import { decisionTreeClassifier, decisionTreeRegressor } from './decision-tree.ts'
import type { FittedTree } from './tree.ts'

const arrays = (t: FittedTree, classifier: boolean) => ({
  feature: t.feature,
  threshold: t.threshold,
  left: t.left,
  right: t.right,
  impurity: t.impurity,
  nSamples: t.nSamples,
  value: classifier
    ? t.value.map((v) => {
        const s = v.reduce((a, b) => a + b, 0)
        return v.map((c) => c / s)
      })
    : t.value,
})

const options = (p: Readonly<Record<string, unknown>>) => ({
  criterion: str(p, 'criterion') as Criterion,
  monotonic: p['monotonic'] as number[],
  maxDepth: num(p, 'maxDepth'),
  minSamplesLeaf: num(p, 'minSamplesLeaf'),
  ...(p['maxLeafNodes'] === undefined ? {} : { maxLeafNodes: num(p, 'maxLeafNodes') }),
})

learnGolden('monotonic trees against scikit-learn', 'trees/constraints', {
  classifier: (inputs, p) => {
    const [x, y] = inputs as [Tensor, Tensor]
    const f = decisionTreeClassifier(options(p) as never).fit({ x, y })
    return { ...arrays(f.params, true), proba: f.predictProba?.(sliceAxis(x, 0, 0, 8)) as Tensor }
  },
  regressor: (inputs, p) => {
    const [x, y] = inputs as [Tensor, Tensor]
    const f = decisionTreeRegressor(options(p) as never).fit({ x, y })
    return { ...arrays(f.params, false), predict: f.predict(sliceAxis(x, 0, 0, 8)) }
  },
})
