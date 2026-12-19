import { learnGolden, num } from '../../testing/learn.ts'
import { sliceAxis, type Tensor } from '../tensor/index.ts'
import { decisionTreeClassifier, decisionTreeRegressor } from '../trees/decision-tree.ts'
import { baggingClassifier, baggingRegressor } from './bagging.ts'
import { randomForestClassifier, randomForestRegressor } from './forest.ts'

type In = readonly [Tensor, Tensor]

// Nothing is drawn (no bootstrap, every feature at every split), so every member is the same tree as scikit-learn's.
learnGolden('forests and bagging without randomness against scikit-learn', 'ensembles/forest', {
  forestClassifier: (inputs, p) => {
    const [x, y] = inputs as In
    const f = randomForestClassifier({
      nEstimators: num(p, 'nEstimators'),
      maxDepth: num(p, 'maxDepth'),
      bootstrap: false,
      maxFeatures: 'all',
    }).fit({ x, y })
    return { proba: f.predictProba?.(sliceAxis(x, 0, 0, 8)) as Tensor, importances: f.featureImportances }
  },
  forestRegressor: (inputs, p) => {
    const [x, y] = inputs as In
    const f = randomForestRegressor({
      nEstimators: num(p, 'nEstimators'),
      maxDepth: num(p, 'maxDepth'),
      bootstrap: false,
      maxFeatures: 'all',
    }).fit({ x, y })
    return { predict: f.predict(sliceAxis(x, 0, 0, 8)), importances: f.featureImportances }
  },
  baggingClassifier: (inputs, p) => {
    const [x, y] = inputs as In
    const f = baggingClassifier({
      estimator: decisionTreeClassifier({ maxDepth: num(p, 'maxDepth') }),
      nEstimators: num(p, 'nEstimators'),
      bootstrap: false,
    }).fit({ x, y })
    return { proba: f.predictProba?.(sliceAxis(x, 0, 0, 8)) as Tensor }
  },
  baggingRegressor: (inputs, p) => {
    const [x, y] = inputs as In
    const f = baggingRegressor({
      estimator: decisionTreeRegressor({ maxDepth: num(p, 'maxDepth') }),
      nEstimators: num(p, 'nEstimators'),
      bootstrap: false,
    }).fit({ x, y })
    return { predict: f.predict(sliceAxis(x, 0, 0, 8)) }
  },
})
