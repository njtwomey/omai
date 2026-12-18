import { describe } from 'vitest'
import { goldenSuite } from '../../../testing/suite.ts'
import { tensor } from '../../tensor/index.ts'
import * as P from '../index.ts'

describe('BIF text against pgmpy', () => {
  goldenSuite('pgm/models/bif', 'pgm/models/bif', {
    joint: (_, params) => {
      const bn = P.readBif(params['text'] as string)
      const names = bn.nodes.map((n) => n.name).sort()
      const joint = P.factorValues(P.permuteFactor(P.factorProductAll(P.bayesFactors(bn)), names))
      return tensor(joint, { dtype: 'float64' })
    },
    textbook: (_, params) => {
      const bn = P.textbookNetworks.make({ kind: params['network'] as string })
      const states = params['states'] as Record<string, string[]>
      const names = bn.nodes.map((n) => n.name).sort()
      // Every assignment in the reference's state order, translated to the network's own state indices.
      const assignments = P.allAssignments(
        names,
        names.map((n) => states[n]?.length ?? 0),
      )
      const joint = assignments.map((assignment) =>
        P.jointProbability(
          bn,
          Object.fromEntries(
            names.map((n) => [n, P.bayesNode(bn, n).states.indexOf(states[n]?.[assignment[n] ?? 0] ?? '')]),
          ),
        ),
      )
      return tensor(joint, { dtype: 'float64' })
    },
  })
})
