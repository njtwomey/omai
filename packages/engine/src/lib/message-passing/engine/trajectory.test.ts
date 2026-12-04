// Every state and every tape entry of a run, pinned bit for bit. The engine reads the finiteness of the messages and the largest
// residual from what each step changed, and keeps the edges of the residual schedule in a priority queue; none of that may move
// a number, the order in which messages are chosen (ties to the lower edge), or the step at which a run restarts, diverges or
// stops. The pins were taken from the engine before that work (the scans of every message and residual at every step).

import { describe, expect, it } from 'vitest'
import { tapePin, trajectoryPin } from '../../../testing/pins.ts'
import { type Algorithm, iterate } from '../../trace/index.ts'
import type { FactorOperator } from '../core/types.ts'
import * as M from '../index.ts'

const operators = M.defaultOperators()

/** Probit regression on five rows: a Gaussian vector, a dot product per row, a probit per label (loopy through w). */
function probitGraph(): M.CompiledGraph {
  const rows = [
    [1, 0.5, -0.3],
    [1, -1.2, 0.8],
    [1, 0.3, 1.5],
    [1, 1.1, -0.7],
    [1, -0.4, -1.1],
  ]
  const labels = [1, 0, 1, 1, 0]
  return M.compileGraph(
    {
      variables: [
        { name: 'w', family: { kind: 'gaussian-mv', size: 3 } },
        ...rows.map((_, i): M.VariableSpec => ({ name: `s${i}`, family: { kind: 'gaussian' } })),
        ...rows.map(
          (_, i): M.VariableSpec => ({ name: `y${i}`, family: { kind: 'bernoulli' }, observed: labels[i] as number }),
        ),
      ],
      factors: [
        M.gaussianMvPrior('w', [0, 0, 0], [4, 0, 0, 0, 4, 0, 0, 0, 4]),
        ...rows.flatMap((row, i): M.FactorSpec[] => [
          { operator: 'dot-constant', args: [`s${i}`, 'w'], params: { a: row } },
          { operator: 'probit', args: [`y${i}`, `s${i}`] },
        ]),
      ],
    },
    operators,
  )
}

/** A ring of four Gaussians with the same prior and the same couplings: symmetric, so residuals tie (and ties go to the lower edge). */
const ring = ['a', 'b', 'c', 'd']
const ringFactors: M.FactorSpec[] = [
  ...ring.map((n) => M.gaussianPrior(n, 1, 2)),
  ...ring.map(
    (n, i): M.FactorSpec => ({
      operator: 'gaussian',
      args: [n, ring[(i + 1) % 4] as string],
      params: { precision: 3 },
    }),
  ),
]
const ringVariables = ring.map((name): M.VariableSpec => ({ name, family: { kind: 'gaussian' } }))
const ringGraph = (): M.CompiledGraph => M.compileGraph({ variables: ringVariables, factors: ringFactors }, operators)

/** Two Gaussians, their sum (a variable the sum defines, so under VMP its other messages are never stored) and a noisy observation of it. */
function sumGraph(): M.CompiledGraph {
  return M.compileGraph(
    {
      variables: [
        { name: 'x', family: { kind: 'gaussian' } },
        { name: 'y', family: { kind: 'gaussian' } },
        { name: 's', family: { kind: 'gaussian' } },
        { name: 'o', family: { kind: 'gaussian' }, observed: 1.5 },
      ],
      factors: [
        M.gaussianPrior('x', 0, 1),
        M.gaussianPrior('y', 0.5, 2),
        { operator: 'sum', args: ['s', 'x', 'y'], params: { n: 2 } },
        { operator: 'gaussian', args: ['o', 's'], params: { precision: 4 } },
      ],
    },
    operators,
  )
}

/** An operator that cannot compute its message for its first `failures` calls (an improper cavity), then observes x at 3. */
function reluctant(failures: number): FactorOperator {
  let calls = 0
  return {
    name: 'reluctant',
    description: 'fails for its first calls, then observes x at 3 with precision 2',
    ports: [{ name: 'x', accepts: ['gaussian'] }],
    support: { ep: 'exact' },
    ep: () => {
      calls++
      if (calls <= failures) throw new M.ImproperMessageError('the cavity has no density yet')
      return { message: [6, 2] }
    },
  }
}

/** An operator that sends a flat message, except a NaN one at its `at`-th call. */
function poisoned(at: number): FactorOperator {
  let calls = 0
  return {
    name: 'poisoned',
    description: 'flat, but NaN once',
    ports: [{ name: 'x', accepts: ['gaussian'] }],
    support: { ep: 'exact' },
    ep: () => {
      calls++
      return { message: calls === at ? [Number.NaN, 1] : [0, 0] }
    },
  }
}

/**
 * The ring with a variable z of its own whose only factor is `op` (so its belief is flat, and a NaN message is taken as it is), or,
 * `linked`, tied to a by a Gaussian factor too (so the residual schedule recomputes the message of `op` whenever z moves).
 */
const ringWith = (name: string, op: FactorOperator, linked = false): M.CompiledGraph =>
  M.compileGraph(
    {
      variables: [...ringVariables, { name: 'z', family: { kind: 'gaussian' } }],
      factors: [
        ...ringFactors,
        { operator: name, args: ['z'] },
        ...(linked ? [{ operator: 'gaussian', args: ['z', 'a'], params: { precision: 1 } }] : []),
      ],
    },
    { ...operators, [name]: op },
  )

/** A Gaussian prior and an operator that cannot compute its first `failures` messages: the beliefs stop moving for want of updates. */
const reluctantGraph = (failures: number): M.CompiledGraph =>
  M.compileGraph(
    {
      variables: [{ name: 'x', family: { kind: 'gaussian' } }],
      factors: [M.gaussianPrior('x', 0, 1), { operator: 'reluctant', args: ['x'] }],
    },
    { ...operators, reluctant: reluctant(failures) },
  )

// The probit pins were retaken after erf and ndtr moved to FDLIBM's rational forms (decided last-bit change, 2026-11-28): the probit
// factor reads ndtr, so its messages differ in the last bits; the other pins did not move.
describe('the trajectory of a run is pinned bit for bit', () => {
  const cases: readonly [string, () => Algorithm<M.MpState>, number, string][] = [
    [
      'probit, serial, one factor per step',
      () => M.epAlgorithm(probitGraph(), { granularity: 'factor' }),
      2000,
      '220 converged d982307ba9c48329',
    ],
    [
      'probit, serial, one message per step',
      () => M.epAlgorithm(probitGraph(), { granularity: 'message' }),
      4000,
      '320 converged a01f1d88e0ef266e',
    ],
    [
      'probit, residual',
      () => M.epAlgorithm(probitGraph(), { schedule: 'residual' }),
      4000,
      '192 converged f90e7eb462a86182',
    ],
    [
      'ring, residual (ties)',
      () => M.epAlgorithm(ringGraph(), { schedule: 'residual', tol: 1e-12 }),
      4000,
      '78 converged 52ce10f166a19c17',
    ],
    [
      'ring, flooding',
      () => M.epAlgorithm(ringGraph(), { schedule: 'flooding', tol: 1e-12 }),
      4000,
      '35 converged c1c27899742f8051',
    ],
    [
      'ring, tree, one factor per step, damped',
      () => M.epAlgorithm(ringGraph(), { schedule: 'tree', granularity: 'factor', damping: 0.3 }),
      4000,
      '240 converged 923d17539d19a8a5',
    ],
    [
      'sum under VMP, residual (pulled edges)',
      () => M.vmpAlgorithm(sumGraph(), { schedule: 'residual' }),
      2000,
      '103 converged 860247f2a98a819c',
    ],
    [
      'sum under VMP, serial, one factor per step',
      () => M.vmpAlgorithm(sumGraph(), { granularity: 'factor' }),
      2000,
      '212 converged e5981aa19072c213',
    ],
    [
      'a stall recovered by a restart, one factor per step',
      () => M.epAlgorithm(reluctantGraph(2), { granularity: 'factor', tol: 1e-10 }),
      4000,
      '70 converged c387fc57aae2ce55',
    ],
    [
      'a stall recovered by a restart, residual',
      () => M.epAlgorithm(reluctantGraph(2), { schedule: 'residual', tol: 1e-10 }),
      4000,
      '67 converged 0d48f49240f48c26',
    ],
    [
      'a NaN message restarts the run',
      () => M.epAlgorithm(ringWith('poisoned', poisoned(3)), { granularity: 'factor' }),
      4000,
      '459 failed 171c499e0bd4ff4c',
    ],
    [
      'a NaN message ends the run as diverged',
      () => M.epAlgorithm(ringWith('poisoned', poisoned(3)), { granularity: 'factor', restarts: 0 }),
      4000,
      '27 diverged c610ca249646c828',
    ],
    [
      'a NaN residual is never chosen',
      () => M.epAlgorithm(ringWith('poisoned', poisoned(3), true), { schedule: 'residual', maxSweeps: 4 }),
      4000,
      '60 completed d8dbeb0b3538c169',
    ],
  ]
  for (const [name, make, maxSteps, pin] of cases) {
    it(name, () => {
      expect(trajectoryPin(make(), maxSteps)).toBe(pin)
    })
  }
})

describe('the pinned cases reach what they are named for', () => {
  const states = (alg: Algorithm<M.MpState>, maxSteps: number): M.MpState[] =>
    Array.from(iterate(alg, { maxSteps }), (s) => s.state)
  it('the ring starts with tied residuals', () => {
    const [first] = states(M.epAlgorithm(ringGraph(), { schedule: 'residual' }), 1)
    const positive = (first?.residuals ?? []).filter((r) => r > 0)
    expect(new Set(positive).size).toBeLessThan(positive.length)
  })
  it('the VMP sum has edges with no candidate', () => {
    const [first] = states(M.vmpAlgorithm(sumGraph(), { schedule: 'residual' }), 1)
    expect(first?.candidates.some((c) => c === null)).toBe(true)
  })
  it('the stalls are recovered by one restart, the NaN restarts once, and a NaN residual appears', () => {
    expect(states(M.epAlgorithm(reluctantGraph(2), { granularity: 'factor', tol: 1e-10 }), 4000).at(-1)?.restarts).toBe(
      1,
    )
    expect(states(M.epAlgorithm(reluctantGraph(2), { schedule: 'residual', tol: 1e-10 }), 4000).at(-1)?.restarts).toBe(
      1,
    )
    expect(
      states(M.epAlgorithm(ringWith('poisoned', poisoned(3)), { granularity: 'factor' }), 4000).at(-1)?.restarts,
    ).toBe(1)
    const residual = states(
      M.epAlgorithm(ringWith('poisoned', poisoned(3), true), { schedule: 'residual', maxSweeps: 4 }),
      4000,
    )
    expect(residual.some((s) => s.residuals.some((r) => Number.isNaN(r)))).toBe(true)
  })
})

describe('the tape of a run is pinned bit for bit', () => {
  it('probit, serial, one factor per step', () => {
    expect(tapePin(M.epAlgorithm(probitGraph(), { granularity: 'factor' }), 2000)).toBe(
      '220 converged 33f97cad86c33319',
    )
  })
  it('ring, residual', () => {
    expect(tapePin(M.epAlgorithm(ringGraph(), { schedule: 'residual', tol: 1e-12 }), 4000)).toBe(
      '78 converged b98f1f1a6e050ccc',
    )
  })
  it('a NaN message ends the run as diverged', () => {
    expect(
      tapePin(M.epAlgorithm(ringWith('poisoned', poisoned(3)), { granularity: 'factor', restarts: 0 }), 4000),
    ).toBe('27 diverged 7097a83ec880b3a2')
  })
})
