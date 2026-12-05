// How the runs of the message-passing engine end and what they agree on: the status of each schedule, granularity and graph (converged,
// completed, diverged), the restarts of the stalls and of the NaN, the order of ties, the edges of a variable with many incident factors,
// the agreement of the schedules on one fixed point, and the tape. The engine reads the finiteness of the messages and the largest
// residual from what each step changed, and keeps the edges of the residual schedule in a priority queue.

import { describe, expect, it } from 'vitest'
import { type Algorithm, iterate, policies, recorder, runAlgorithm } from '../../trace/index.ts'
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
// The running sum adds in another order than the sums it replaced; the marginals and evidence below hold the runs to 1e-12 relative.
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

describe('how every run of the engine ends: the status of each schedule, granularity and graph', () => {
  const cases: readonly [
    string,
    () => Algorithm<M.MpState>,
    number,
    'converged' | 'completed' | 'diverged' | 'failed',
  ][] = [
    [
      'probit, serial, one factor per step',
      () => M.epAlgorithm(probitGraph(), { granularity: 'factor' }),
      2000,
      'converged',
    ],
    [
      'probit, serial, one message per step',
      () => M.epAlgorithm(probitGraph(), { granularity: 'message' }),
      4000,
      'converged',
    ],
    ['probit, residual', () => M.epAlgorithm(probitGraph(), { schedule: 'residual' }), 4000, 'converged'],
    [
      'ring, residual (ties)',
      () => M.epAlgorithm(ringGraph(), { schedule: 'residual', tol: 1e-12 }),
      4000,
      'converged',
    ],
    ['ring, flooding', () => M.epAlgorithm(ringGraph(), { schedule: 'flooding', tol: 1e-12 }), 4000, 'converged'],
    [
      'ring, tree, one factor per step, damped',
      () => M.epAlgorithm(ringGraph(), { schedule: 'tree', granularity: 'factor', damping: 0.3 }),
      4000,
      'converged',
    ],
    [
      'sum under VMP, residual (pulled edges)',
      () => M.vmpAlgorithm(sumGraph(), { schedule: 'residual' }),
      2000,
      'converged',
    ],
    [
      'sum under VMP, serial, one factor per step',
      () => M.vmpAlgorithm(sumGraph(), { granularity: 'factor' }),
      2000,
      'converged',
    ],
    [
      'a stall recovered by a restart, one factor per step',
      () => M.epAlgorithm(reluctantGraph(2), { granularity: 'factor', tol: 1e-10 }),
      4000,
      'converged',
    ],
    [
      'a stall recovered by a restart, residual',
      () => M.epAlgorithm(reluctantGraph(2), { schedule: 'residual', tol: 1e-10 }),
      4000,
      'converged',
    ],
    [
      'a NaN message restarts the run',
      () => M.epAlgorithm(ringWith('poisoned', poisoned(3)), { granularity: 'factor' }),
      4000,
      'failed',
    ],
    [
      'a NaN message ends the run as diverged',
      () => M.epAlgorithm(ringWith('poisoned', poisoned(3)), { granularity: 'factor', restarts: 0 }),
      4000,
      'diverged',
    ],
    [
      'a NaN residual is never chosen',
      () => M.epAlgorithm(ringWith('poisoned', poisoned(3), true), { schedule: 'residual', maxSweeps: 4 }),
      4000,
      'completed',
    ],
  ]
  for (const [name, make, maxSteps, status] of cases) {
    it(name, () => {
      const r = runAlgorithm(make(), { maxSteps })
      expect(r.status).toBe(status)
      expect(r.steps).toBeGreaterThan(0)
      // A run that converged did so before it ran out of steps.
      if (status === 'converged') expect(r.steps).toBeLessThan(maxSteps)
    })
  }
})

describe('how a run with a variable of many edges ends', () => {
  const cases: readonly [
    string,
    () => Algorithm<M.MpState>,
    number,
    'converged' | 'completed' | 'diverged' | 'failed',
  ][] = [
    [
      'probit star, serial, one factor per step',
      () => M.epAlgorithm(probitStar(STAR), { granularity: 'factor', tol: 1e-12 }),
      3000,
      'converged',
    ],
    [
      'probit star, serial, one message per step, damped',
      () => M.epAlgorithm(probitStar(STAR), { granularity: 'message', damping: 0.3, tol: 1e-12 }),
      3000,
      'converged',
    ],
    [
      'probit star, residual',
      () => M.epAlgorithm(probitStar(STAR), { schedule: 'residual', tol: 1e-10 }),
      3000,
      'converged',
    ],
    [
      'probit star, flooding',
      () => M.epAlgorithm(probitStar(STAR), { schedule: 'flooding', tol: 1e-12 }),
      3000,
      'converged',
    ],
    [
      'two probit stars tied, tree, one factor per step',
      () => M.epAlgorithm(pairStar(STAR), { schedule: 'tree', granularity: 'factor', tol: 1e-12 }),
      3000,
      'converged',
    ],
    [
      'improper updates repaired by halving, one message per step',
      () => M.epAlgorithm(unstableStar(STAR), { granularity: 'message', improper: 'damp', tol: 1e-12, maxSweeps: 30 }),
      3000,
      'converged',
    ],
    [
      'improper updates skipped, one message per step',
      () => M.epAlgorithm(unstableStar(STAR), { granularity: 'message', improper: 'skip', tol: 1e-12, maxSweeps: 30 }),
      3000,
      'completed',
    ],
    [
      'improper updates reset, one factor per step',
      () => M.epAlgorithm(unstableStar(STAR), { granularity: 'factor', improper: 'reset', tol: 1e-12, maxSweeps: 30 }),
      3000,
      'completed',
    ],
    [
      'Gaussian star under VMP, one factor per step',
      () => M.vmpAlgorithm(gaussianStar(STAR), { granularity: 'factor' }),
      1000,
      'converged',
    ],
  ]
  for (const [name, make, maxSteps, status] of cases) {
    it(name, () => {
      const r = runAlgorithm(make(), { maxSteps })
      expect(r.status).toBe(status)
      expect(r.steps).toBeGreaterThan(0)
      // A run that converged did so before it ran out of steps.
      if (status === 'converged') expect(r.steps).toBeLessThan(maxSteps)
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
  // The marginals and the evidence of the runs above, taken from the engine before the running sums (the two sums of an update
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

describe('the cases reach what they are named for', () => {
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

describe('the tape of a run under the teaching policy', () => {
  const tape = <S>(alg: Algorithm<S>, maxSteps: number): { status: string; steps: number; events: number } => {
    const rec = recorder()
    const r = runAlgorithm(alg, { maxSteps, tracer: rec, policy: policies.teaching })
    return { status: r.status, steps: r.steps, events: rec.run().events.length }
  }

  it.each([
    [
      'probit star, serial, one factor per step',
      () => M.epAlgorithm(probitStar(STAR), { granularity: 'factor', tol: 1e-12 }),
      3000,
      'converged',
    ],
    [
      'probit star, residual',
      () => M.epAlgorithm(probitStar(STAR), { schedule: 'residual', tol: 1e-10 }),
      3000,
      'converged',
    ],
    [
      'probit, serial, one factor per step',
      () => M.epAlgorithm(probitGraph(), { granularity: 'factor' }),
      2000,
      'converged',
    ],
    ['ring, residual', () => M.epAlgorithm(ringGraph(), { schedule: 'residual', tol: 1e-12 }), 4000, 'converged'],
    [
      'a NaN message ends the run as diverged',
      () => M.epAlgorithm(ringWith('poisoned', poisoned(3)), { granularity: 'factor', restarts: 0 }),
      4000,
      'diverged',
    ],
  ] as const)(
    '%s: the tape has an event for every step and the run ends with its status',
    (_name, make, maxSteps, status) => {
      const t = tape(make() as Algorithm<M.MpState>, maxSteps)
      expect(t.status).toBe(status)
      expect(t.events).toBeGreaterThanOrEqual(t.steps)
    },
  )
})

describe('the schedules reach one fixed point', () => {
  const settle = (alg: Algorithm<M.MpState>): M.MpState => runAlgorithm(alg, { maxSteps: 6000 }).state
  const mean = (g: M.CompiledGraph, s: M.MpState, name: string): number =>
    (M.marginalsOf(g, s)[name] as unknown as { mean: number }).mean

  it('serial, per message, damped and residual EP on the probit regression agree on every marginal', () => {
    const g = probitGraph()
    const variants: Record<string, M.EpOptions> = {
      factor: { granularity: 'factor', tol: 1e-12 },
      message: { granularity: 'message', tol: 1e-12 },
      damped: { granularity: 'message', damping: 0.3, tol: 1e-12 },
      residual: { schedule: 'residual', tol: 1e-12 },
    }
    const reference = settle(M.epAlgorithm(g, variants['factor'] as M.EpOptions))
    for (const [name, options] of Object.entries(variants)) {
      const s = settle(M.epAlgorithm(g, options))
      for (const v of ['s0', 's1', 's2', 's3', 's4']) {
        expect(Math.abs(mean(g, s, v) - mean(g, reference, v)), `${name} ${v}`).toBeLessThan(1e-6)
      }
    }
  })

  it('the loopy Gaussian ring finds the exact means (by symmetry every mean is the prior mean 1)', () => {
    const g = ringGraph()
    const s = settle(M.epAlgorithm(g, { schedule: 'residual', tol: 1e-12 }))
    for (const n of ring) expect(mean(g, s, n)).toBeCloseTo(1, 8)
  })
})
