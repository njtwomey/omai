import { goldenSuite } from '../../testing/suite.ts'
import { key } from '../random/index.ts'
import { tensor } from '../tensor/index.ts'
import { affinityPropagation } from './exemplar.ts'

const fit = (
  x: Parameters<ReturnType<typeof affinityPropagation>['fit']>[0]['x'],
  o: Readonly<Record<string, unknown>>,
) =>
  affinityPropagation({
    damping: o['damping'] as number,
    preference: o['preference'] === undefined ? null : (o['preference'] as number),
    maxIterations: 400,
    convergenceIter: 20,
  }).fit({ x }, { key: key(0) }).params

goldenSuite('the affinityPropagation estimator against scikit-learn', 'cluster/exemplar', {
  centres: ([x], o) => tensor(fit(x, o).exemplarIndices),
  labels: ([x], o) => tensor(fit(x, o).labels),
})
