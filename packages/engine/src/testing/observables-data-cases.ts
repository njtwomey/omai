// The observability cases of `data`: one run of each form of the stream as an Algorithm.

import { streamAlgorithm, streamContract } from '../lib/data/index.ts'
import { contractCase, type ObservableCase } from '../lib/trace/index.ts'

export const cases: readonly ObservableCase[] = [
  contractCase(
    'simulation',
    'streamAlgorithm',
    () => streamAlgorithm({ length: 6, drift: 'abrupt', points: [3], batch: 4 }),
    streamContract,
    { startOnly: true },
  ),
  contractCase(
    'simulation',
    'streamAlgorithm:regression',
    () => streamAlgorithm({ task: 'regression', length: 6, drift: 'gradual', points: [3], width: 2, batch: 4 }),
    streamContract,
    { startOnly: true },
  ),
  contractCase(
    'simulation',
    'streamAlgorithm:label',
    () => streamAlgorithm({ shift: 'label', drift: 'recurring', period: 2, length: 6, classes: 3, batch: 4 }),
    streamContract,
    { startOnly: true },
  ),
]

export const notCovered: Readonly<Record<string, string>> = {}
