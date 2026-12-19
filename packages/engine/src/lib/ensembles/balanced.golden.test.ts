import { learnGolden } from '../../testing/learn.ts'
import { key } from '../random/index.ts'
import { sliceAxis, type Tensor } from '../tensor/index.ts'
import { decisionTreeClassifier } from '../trees/decision-tree.ts'
import { adaBoostClassifier } from './adaboost.ts'
import {
  balancedBaggingClassifier,
  balancedRandomForestClassifier,
  easyEnsembleClassifier,
  rusBoostClassifier,
} from './balanced.ts'

type In = readonly [Tensor, Tensor]

const head = (x: Tensor): Tensor => sliceAxis(x, 0, 0, 8) as Tensor

// Every class has 30 rows, so under-sampling keeps them all and, with the bootstrap off, nothing random is left.
learnGolden('the balanced ensembles against imbalanced-learn, the sample fixed', 'ensembles/balanced', {
  balancedBagging: (inputs) => {
    const [x, y] = inputs as In
    const f = balancedBaggingClassifier({
      estimator: decisionTreeClassifier({ maxDepth: 3 }),
      nEstimators: 3,
      bootstrap: false,
    }).fit({ x, y }, { key: key(0) })
    return { proba: f.predictProba?.(head(x)) as Tensor }
  },
  balancedRandomForest: (inputs) => {
    const [x, y] = inputs as In
    const f = balancedRandomForestClassifier({
      nEstimators: 3,
      maxDepth: 3,
      maxFeatures: 'all',
      bootstrap: false,
      balance: { samplingStrategy: 'all', replacement: false },
    }).fit({ x, y }, { key: key(0) })
    return { proba: f.predictProba?.(head(x)) as Tensor, importances: f.featureImportances }
  },
  easyEnsemble: (inputs) => {
    const [x, y] = inputs as In
    const f = easyEnsembleClassifier({ nEstimators: 2, estimator: adaBoostClassifier({ nEstimators: 5 }) }).fit(
      { x, y },
      { key: key(0) },
    )
    return { proba: f.predictProba?.(head(x)) as Tensor }
  },
  rusBoost: (inputs) => {
    const [x, y] = inputs as In
    const f = rusBoostClassifier({ nEstimators: 5 }).fit({ x, y }, { key: key(0) })
    return { proba: f.predictProba?.(head(x)) as Tensor, weights: f.params.weights }
  },
})
