/** The minimiser's own records through the solver slot: written only when asked for, and each minimiser's by name. */

import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import type { SpaceValue } from '../space/index.ts'
import { square, sub, sum, type Value } from '../tensor/index.ts'
import { modes, recorder, runAlgorithm, type TraceEvent, tracePolicy } from '../trace/index.ts'
import { exactHessian, newtonCgAlgorithm, trustRegionAlgorithm } from './index.ts'
import { slotAlgorithm } from './slot.ts'
import {
  loggedSolver,
  type SmoothProblem,
  type SolverReached,
  smoothSolverConfig,
  smoothSolvers,
  solverRecordChannels,
  type VectorParams,
} from './solvers.ts'

const objective = (x: Value): Value => sum(square(square(sub(x, 1))))
const problem: SmoothProblem = { objective, x0: [3, -2] }

/** The names on a tape, each with how many events it holds. */
const counts = (events: readonly TraceEvent[]): Record<string, number> => {
  const out: Record<string, number> = {}
  for (const e of events) {
    const name = e.type === 'metric' || e.type === 'tensor' ? e.name : e.type === 'message' ? e.kind : undefined
    if (name !== undefined) out[name] = (out[name] ?? 0) + 1
  }
  return out
}

const RECORDS = Object.keys(solverRecordChannels)

/** What each solver keeps beside the objective, the gradient norm and the step. */
const KEPT: Readonly<Record<string, readonly string[]>> = {
  gradientDescent: ['evaluations', 'stepFraction', 'lineSearch'],
  conjugateGradient: ['evaluations', 'conjugacy', 'lineSearch'],
  newton: ['evaluations', 'hessianShift', 'lineSearch'],
  bfgs: ['evaluations', 'stepFraction', 'lineSearch', 'curvature'],
  lbfgs: ['evaluations', 'stepFraction', 'pairs', 'lineSearch', 'curvature'],
  coordinateDescent: ['evaluations', 'maxChange'],
  gradient: ['evaluations'],
}

const policy = tracePolicy({ messages: true })

const logged = (config: SpaceValue, records: boolean): readonly TraceEvent[] => {
  const rec = recorder()
  const algorithm = loggedSolver(problem, config, key(0), undefined, { records })
  runAlgorithm(algorithm, { seed: 0, maxSteps: 4, tracer: rec, policy })
  return rec.events
}

/** The values and messages of a tape, those of the records apart. */
const own = (events: readonly TraceEvent[]): TraceEvent[] =>
  events.filter(
    (e) => (e.type === 'metric' && !RECORDS.includes(e.name)) || (e.type === 'message' && !RECORDS.includes(e.kind)),
  )

describe.each(smoothSolvers.names)('the records of %s', (kind) => {
  const config = smoothSolverConfig({ kind })

  it('are its own, one value a step', () => {
    const seen = counts(logged(config, true))
    const kept = (KEPT[kind] as readonly string[]).map((name) => `solver/${name}`)
    expect(RECORDS.filter((path) => seen[path] !== undefined).sort()).toEqual(kept.sort())
    for (const path of kept.filter((p) => p !== 'solver/curvature')) expect(seen[path]).toBe(seen['solver/objective'])
  })

  it('leave the tape as it was when off', () => {
    const off = logged(config, false)
    expect(Object.keys(counts(off)).filter((name) => RECORDS.includes(name))).toEqual([])
    expect(own(off)).toEqual(own(logged(config, true)))
  })
})

/** A table with the two minimisers that are not generic modes, as a model might add them. */
const extra = modes<SmoothProblem, VectorParams>(
  {
    trustRegion: {
      description: 'trust region on the exact Hessian',
      space: smoothSolvers.modeOf({ kind: 'bfgs' }).space,
      make: (p) => trustRegionAlgorithm(p.objective, p.x0, exactHessian()),
      params: (s: SolverReached) => ({ x: Array.from(s.x) }),
    },
    newtonCg: {
      description: 'Newton-CG',
      space: smoothSolvers.modeOf({ kind: 'bfgs' }).space,
      make: (p) => newtonCgAlgorithm(p.objective, p.x0),
      params: (s: SolverReached) => ({ x: Array.from(s.x) }),
    },
  },
  { label: 'solver', description: 'two more minimisers' },
)

describe('a model on the slot', () => {
  const configured = (kind: string): SpaceValue => ({ kind, damped: false, gradTol: 1e-5 })
  const run = (kind: string, records: boolean) => {
    const algorithm = slotAlgorithm({
      name: 'bowl',
      config: {},
      schema: { metrics: {}, tensors: {} },
      problem,
      table: extra,
      solver: configured(kind),
      records,
      tol: 1e-6,
      view: () => ({}),
      observe: () => ({ metrics: {} }),
    })
    const rec = recorder()
    runAlgorithm(algorithm, { seed: 0, maxSteps: 4, tracer: rec, policy })
    return { algorithm, seen: counts(rec.events) }
  }
  it('passes on the trust radius and whether each step was taken', () => {
    const { algorithm, seen } = run('trustRegion', true)
    expect(Object.keys(algorithm.schema?.metrics ?? {})).toContain('trustRadius')
    expect(seen['trustRadius']).toBe(seen['gradNorm'])
    expect(seen['stepOutcome']).toBeGreaterThan(0)
  })

  it('passes on the conjugate gradient iterations', () => {
    const { seen } = run('newtonCg', true)
    expect(seen['cgIterations']).toBe(seen['gradNorm'])
    expect(seen['lineSearch']).toBeGreaterThan(0)
  })

  it('records none of them unless asked to', () => {
    expect(Object.keys(run('trustRegion', false).seen).sort()).toEqual(['gradNorm', 'step'])
  })
})
