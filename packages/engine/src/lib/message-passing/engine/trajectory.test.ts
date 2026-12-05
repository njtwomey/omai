// Every state and every tape entry of a run, pinned bit for bit. The engine reads the finiteness of the messages and the largest
// residual from what each step changed, and keeps the edges of the residual schedule in a priority queue; none of that may move
// a number, the order in which messages are chosen (ties to the lower edge), or the step at which a run restarts, diverges or
// stops. The pins were taken from the engine before that work (the scans of every message and residual at every step).

import { describe, expect, it } from 'vitest'
import { bitExact, tapePin, trajectoryPin } from '../../../testing/pins.ts'
import { type Algorithm, iterate, runAlgorithm } from '../../trace/index.ts'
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

// Variables with many edges: from 64 edges (`TRACKED_DEGREE`) the engine keeps the belief of a variable as a running sum, changed by each
// message it writes, instead of adding every message up again at every update. `STAR` factors on one variable put it above that.
// The pins of these runs were first taken from the engine that added the messages up twice per update, and held when one pass took
// both sums. The running sum adds in another order, so they were retaken (2026-12-04, the decided last-bit change of the EP sums): the
// messages of the serial, tree and residual runs moved by at most 1.4e-15 relative over every step of the run (the values test below
// holds them to 1e-12); the flooding, improper-update and VMP runs did not move at all, and their hashes changed only because the state
// now holds the sums (`MpState.sums`).
const STAR = 70

/** One Gaussian `x` with `n` probit observations of it (a degree of `n + 1`: the engine keeps a running sum of its belief above 64 edges). */
function probitStar(n: number): M.CompiledGraph {
  const variables: M.VariableSpec[] = [{ name: 'x', family: { kind: 'gaussian' } }]
  const factors: M.FactorSpec[] = [M.gaussianPrior('x', 0, 4)]
  for (let i = 0; i < n; i++) {
    variables.push({ name: `y${i}`, family: { kind: 'bernoulli' }, observed: (i * 7) % 5 < 3 ? 1 : 0 })
    factors.push({ operator: 'probit', args: [`y${i}`, 'x'] })
  }
  return M.compileGraph({ variables, factors }, operators)
}

/** Two Gaussians, each with `n` probit observations, tied by a Gaussian coupling: two variables above the degree where a running sum is kept. */
function pairStar(n: number): M.CompiledGraph {
  const variables: M.VariableSpec[] = [
    { name: 'a', family: { kind: 'gaussian' } },
    { name: 'b', family: { kind: 'gaussian' } },
  ]
  const factors: M.FactorSpec[] = [
    M.gaussianPrior('a', 0, 4),
    M.gaussianPrior('b', 1, 4),
    { operator: 'gaussian', args: ['a', 'b'], params: { precision: 3 } },
  ]
  for (let i = 0; i < n; i++) {
    for (const name of ['a', 'b']) {
      variables.push({
        name: `${name}${i}`,
        family: { kind: 'bernoulli' },
        observed: (i * 3 + name.length) % 4 < 2 ? 1 : 0,
      })
      factors.push({ operator: 'probit', args: [`${name}${i}`, name] })
    }
  }
  return M.compileGraph({ variables, factors }, operators)
}

/** An operator whose message is mild, but very improper now and then (a negative precision), so the repair of an update is used. */
function unstable(): FactorOperator {
  let calls = 0
  return {
    name: 'unstable',
    description: 'a mild message, and a very improper one every 17th call',
    ports: [{ name: 'x', accepts: ['gaussian'] }],
    support: { ep: 'exact' },
    ep: () => {
      calls++
      return { message: calls % 17 === 3 ? [1, -1000] : [0.2, 0.3] }
    },
  }
}

/** One Gaussian `x` with `n` factors that are now and then improper. */
function unstableStar(n: number): M.CompiledGraph {
  const factors: M.FactorSpec[] = [M.gaussianPrior('x', 0, 1)]
  for (let i = 0; i < n; i++) factors.push({ operator: 'unstable', args: ['x'] })
  return M.compileGraph(
    { variables: [{ name: 'x', family: { kind: 'gaussian' } }], factors },
    { ...operators, unstable: unstable() },
  )
}

/** One Gaussian `x` with `n` Gaussian observations of it. */
function gaussianStar(n: number): M.CompiledGraph {
  const variables: M.VariableSpec[] = [{ name: 'x', family: { kind: 'gaussian' } }]
  const factors: M.FactorSpec[] = [M.gaussianPrior('x', 0, 4)]
  for (let i = 0; i < n; i++) {
    variables.push({ name: `y${i}`, family: { kind: 'gaussian' }, observed: Math.sin(i + 1) * 2 })
    factors.push({ operator: 'gaussian', args: [`y${i}`, 'x'], params: { precision: 1 + (i % 3) } })
  }
  return M.compileGraph({ variables, factors }, operators)
}

// The probit pins were retaken after erf and ndtr moved to FDLIBM's rational forms (decided last-bit change, 2026-11-28): the probit
// factor reads ndtr, so its messages differ in the last bits; the other pins did not move.
describe.skipIf(!bitExact)('the trajectory of a run is pinned bit for bit', () => {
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

describe.skipIf(!bitExact)('the trajectory of a run with a variable of many edges is pinned bit for bit', () => {
  const cases: readonly [string, () => Algorithm<M.MpState>, number, string][] = [
    [
      'probit star, serial, one factor per step',
      () => M.epAlgorithm(probitStar(STAR), { granularity: 'factor', tol: 1e-12 }),
      3000,
      '426 converged 71162ad6b7f3c8b2',
    ],
    [
      'probit star, serial, one message per step, damped',
      () => M.epAlgorithm(probitStar(STAR), { granularity: 'message', damping: 0.3, tol: 1e-12 }),
      3000,
      '1704 converged 1be90c482961bc3e',
    ],
    [
      'probit star, residual',
      () => M.epAlgorithm(probitStar(STAR), { schedule: 'residual', tol: 1e-10 }),
      3000,
      '401 converged 763e0fc07ca1d9ac',
    ],
    [
      'probit star, flooding',
      () => M.epAlgorithm(probitStar(STAR), { schedule: 'flooding', tol: 1e-12 }),
      3000,
      '10 converged 24a3267492e5f4e6',
    ],
    [
      'two probit stars tied, tree, one factor per step',
      () => M.epAlgorithm(pairStar(STAR), { schedule: 'tree', granularity: 'factor', tol: 1e-12 }),
      3000,
      '1425 converged 25c12362894e30d4',
    ],
    [
      'improper updates repaired by halving, one message per step',
      () => M.epAlgorithm(unstableStar(STAR), { granularity: 'message', improper: 'damp', tol: 1e-12, maxSweeps: 30 }),
      3000,
      '284 converged c6bac5ecbe7d06ae',
    ],
    [
      'improper updates skipped, one message per step',
      () => M.epAlgorithm(unstableStar(STAR), { granularity: 'message', improper: 'skip', tol: 1e-12, maxSweeps: 30 }),
      3000,
      '2343 completed 1d076c344c3e1580',
    ],
    [
      'improper updates reset, one factor per step',
      () => M.epAlgorithm(unstableStar(STAR), { granularity: 'factor', improper: 'reset', tol: 1e-12, maxSweeps: 30 }),
      3000,
      '2414 completed df20819ba1b5c561',
    ],
    [
      'Gaussian star under VMP, one factor per step',
      () => M.vmpAlgorithm(gaussianStar(STAR), { granularity: 'factor' }),
      1000,
      '142 converged fec164d7e5d0f6ef',
    ],
  ]
  for (const [name, make, maxSteps, pin] of cases) {
    it(name, () => {
      expect(trajectoryPin(make(), maxSteps)).toBe(pin)
    })
  }
  it('the repairs of the improper cases happen (the cases reach what they are named for)', () => {
    const counts = (improper: M.EngineSettings['improper']): M.MpState['improper'] | undefined =>
      Array.from(
        iterate(M.epAlgorithm(unstableStar(STAR), { granularity: 'message', improper, tol: 1e-12, maxSweeps: 30 }), {
          maxSteps: 3000,
        }),
        (s) => s.state,
      ).at(-1)?.improper
    expect(counts('damp')?.damped).toBeGreaterThan(0)
    expect(counts('skip')?.skipped).toBeGreaterThan(0)
  })
})

describe('a variable of many edges ends where the engine that added its messages up at every update ended', () => {
  // The marginals and the evidence of the runs of the pins above, taken from the engine before the running sums (the two sums of an update
  // each added up in the order of the edges), to 1e-12 relative.
  const close = (a: number | undefined, b: number): void => {
    expect(Math.abs((a as number) / b - 1)).toBeLessThan(1e-12)
  }
  const marginal = (g: M.CompiledGraph, state: M.MpState, name: string): { mean: number; variance: number } =>
    M.marginalsOf(g, state)[name] as unknown as { mean: number; variance: number }
  it('probit star, serial, one factor per step: marginal and evidence', () => {
    const g = probitStar(STAR)
    const settings: M.EngineSettings = {
      projection: M.momentProjection,
      schedule: 'serial',
      granularity: 'factor',
      damping: 0,
      improper: 'skip',
      tol: 1e-12,
      maxSweeps: 200,
    }
    const r = runAlgorithm(M.epAlgorithm(g, { granularity: 'factor', tol: 1e-12 }), { maxSteps: 3000 })
    close(marginal(g, r.state, 'x').mean, 0.2532172570463197)
    close(marginal(g, r.state, 'x').variance, 0.022884807807041482)
    close(M.evidenceOf(g, settings, r.state), -49.70112316686827)
  })
  it('probit star, residual', () => {
    const g = probitStar(STAR)
    const r = runAlgorithm(M.epAlgorithm(g, { schedule: 'residual', tol: 1e-10 }), { maxSteps: 3000 })
    close(marginal(g, r.state, 'x').mean, 0.2532172570464999)
    close(marginal(g, r.state, 'x').variance, 0.022884807807095963)
  })
  it('two probit stars tied, tree, one factor per step', () => {
    const g = pairStar(STAR)
    const r = runAlgorithm(M.epAlgorithm(g, { schedule: 'tree', granularity: 'factor', tol: 1e-12 }), {
      maxSteps: 3000,
    })
    close(marginal(g, r.state, 'a').mean, 0.03611701694718261)
    close(marginal(g, r.state, 'a').variance, 0.021044155477947274)
    close(marginal(g, r.state, 'b').mean, 0.04104734200041455)
    close(marginal(g, r.state, 'b').variance, 0.021045770963957596)
  })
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

describe.skipIf(!bitExact)('the tape of a run is pinned bit for bit', () => {
  it('probit star, serial, one factor per step', () => {
    expect(tapePin(M.epAlgorithm(probitStar(STAR), { granularity: 'factor', tol: 1e-12 }), 3000)).toBe(
      '426 converged f868a006be7aaca6',
    )
  })
  it('probit star, residual', () => {
    expect(tapePin(M.epAlgorithm(probitStar(STAR), { schedule: 'residual', tol: 1e-10 }), 3000)).toBe(
      '401 converged 5c08a1b70020a15b',
    )
  })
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
