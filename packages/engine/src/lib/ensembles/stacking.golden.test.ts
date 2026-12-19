import { learnGolden } from '../../testing/learn.ts'
import { naiveBayes } from '../learn/naive-bayes.ts'
import { sliceAxis, type Tensor } from '../tensor/index.ts'
import { decisionTreeClassifier, decisionTreeRegressor } from '../trees/decision-tree.ts'
import { stackingClassifier, stackingRegressor, votingClassifier, votingRegressor } from './stacking.ts'

type In = readonly [Tensor, Tensor]

/** A stump, a depth-three tree and Gaussian naive Bayes, as the fixture's bases. */
const classifierBases = () =>
  [
    ['t1', decisionTreeClassifier({ maxDepth: 1 })],
    ['t3', decisionTreeClassifier({ maxDepth: 3 })],
    ['nb', naiveBayes()],
  ] as const

/** Trees of depth two and four. */
const regressorBases = () =>
  [
    ['a', decisionTreeRegressor({ maxDepth: 2 })],
    ['b', decisionTreeRegressor({ maxDepth: 4 })],
  ] as const

const head = (x: Tensor): Tensor => sliceAxis(x, 0, 0, 8) as Tensor

// The bases draw nothing, and stacking's five folds are scikit-learn's (unshuffled, stratified for a classifier).
learnGolden('voting and stacking against scikit-learn', 'ensembles/stacking', {
  votingSoft: (inputs, p) => {
    const [x, y] = inputs as In
    const weights = (p['weights'] as readonly number[] | undefined) ?? []
    const f = votingClassifier({
      estimators: classifierBases(),
      voting: 'soft',
      ...(weights.length === 0 ? {} : { weights: Array.from(weights) }),
    }).fit({ x, y })
    return { proba: f.predictProba?.(head(x)) as Tensor, predict: f.predict(x) }
  },
  votingHard: (inputs) => {
    const [x, y] = inputs as In
    return { predict: votingClassifier({ estimators: classifierBases(), voting: 'hard' }).fit({ x, y }).predict(x) }
  },
  votingRegressor: (inputs) => {
    const [x, y] = inputs as In
    const f = votingRegressor({ estimators: regressorBases(), weights: [1, 3] }).fit({ x, y })
    return { predict: f.predict(head(x)) }
  },
  stackingClassifier: (inputs) => {
    const [x, y] = inputs as In
    const f = stackingClassifier({
      estimators: classifierBases(),
      final: decisionTreeClassifier({ maxDepth: 2 }),
      cv: 5,
    }).fit({ x, y })
    return { proba: f.predictProba?.(head(x)) as Tensor, predict: f.predict(x) }
  },
  stackingRegressor: (inputs) => {
    const [x, y] = inputs as In
    const f = stackingRegressor({
      estimators: regressorBases(),
      final: decisionTreeRegressor({ maxDepth: 2 }),
      cv: 5,
    }).fit({ x, y })
    return { predict: f.predict(head(x)) }
  },
})
