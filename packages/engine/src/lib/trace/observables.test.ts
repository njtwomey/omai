import { describe, expect, it } from 'vitest'
import { uniform } from '../random/index.ts'
import { dict } from '../space/index.ts'
import type { Algorithm } from './algorithm.ts'
import { derived, scalar } from './contract.ts'
import {
  bayesianCase,
  checkObservables,
  completenessProblems,
  contractCase,
  estimatorCase,
  exportOf,
  failureFixture,
  inspectObservables,
  methodCase,
  observableRules,
  onlineCase,
  pathCase,
  ruleOf,
  simulationCase,
  solverCase,
  trainerCase,
} from './observables.ts'
import { channels, type MetricChannel } from './schema.ts'
import { defineMethod, session } from './session.ts'

const loss: MetricChannel = { description: 'the loss', direction: 'lower', quantity: 'objective' }
const size: MetricChannel = { description: 'the size of the state', direction: 'lower', quantity: 'stationarity' }

/** Halves 8 until it is below one: declares and emits a loss and a size and a described, shaped tensor, and ends converged. */
function halving(
  change: Partial<Algorithm<number>> = {},
  metrics: Record<string, MetricChannel> = {},
): Algorithm<number> {
  return {
    name: 'halving',
    config: {},
    schema: channels({
      metrics: { loss, size, ...metrics },
      tensors: { x: { role: 'param', description: 'the state', shape: [1] } },
    }),
    init: () => 8,
    step: (x) => x / 2,
    done: (x) => (x < 1 ? 'converged' : undefined),
    observe: (x) => ({
      metrics: { loss: x * x, size: x },
      tensors: { x: { role: 'param', value: [x], shape: [1] } },
    }),
    ...change,
  }
}

/** The rule keys a case fails, in order and without repeats. */
const failing = (c: Parameters<typeof checkObservables>[0]): string[] => [...new Set(checkObservables(c).map(ruleOf))]

describe('the observability check', () => {
  it('passes an algorithm that declares what it emits, describes it, ends with a reason and watches nothing unasked', () => {
    expect(checkObservables(solverCase('halving', () => halving()))).toEqual([])
  })

  it('R1 finds a metric emitted and not declared', () => {
    const c = solverCase('halving', () =>
      halving({ observe: (x) => ({ metrics: { loss: x * x, size: x, extra: 1 } }) }),
    )
    expect(checkObservables(c)).toContain('R1.undeclared: undeclared metric extra')
  })

  it('R1 finds a metric declared and never emitted, and a tensor that is declared and emitted differently', () => {
    const ghost = solverCase('halving', () => halving({}, { ghost: { description: 'never logged' } }))
    expect(checkObservables(ghost)).toContain('R1.never-emitted: metric ghost is declared and never emitted')
    const reshaped = solverCase('halving', () =>
      halving({
        observe: (x) => ({
          metrics: { loss: x, size: x },
          tensors: { x: { role: 'param', value: [x, x], shape: [2] } },
        }),
      }),
    )
    expect(failing(reshaped)).toEqual(['R1.schema'])
  })

  it('R1 finds an algorithm that emits with no declaration at all', () => {
    const c = solverCase('halving', () => {
      const { schema: _schema, ...bare } = halving()
      return bare
    })
    expect(failing(c)).toEqual(['R1.schema', 'R3.objective', 'R3.stop'])
  })

  it('R2 finds an objective with no direction, an undescribed path and a tensor with no shape', () => {
    const noDirection = solverCase('halving', () =>
      halving({}, { loss: { description: 'the loss', quantity: 'objective' } }),
    )
    expect(failing(noDirection)).toEqual(['R2.direction'])
    const undescribed = solverCase('halving', () => halving({}, { note: { description: '' } }))
    expect(failing(undescribed)).toEqual(['R1.never-emitted', 'R2.description'])
    const shapeless = solverCase('halving', () =>
      halving({
        schema: channels({ metrics: { loss, size }, tensors: { x: { role: 'param', description: 'the state' } } }),
      }),
    )
    expect(failing(shapeless)).toEqual(['R2.shape'])
  })

  it('R2 holds a method to the metadata it had: a fall below the floor is a problem', () => {
    const c = solverCase('halving', () => halving())
    expect(checkObservables(c, { directions: 2, units: 0, shapes: 1, payloads: 0 })).toEqual([])
    expect(checkObservables(c, { directions: 3, units: 1, shapes: 1, payloads: 0 })).toEqual([
      'R2.floor: the method lost metadata: directions fell from 3 to 2',
      'R2.floor: the method lost metadata: units fell from 1 to 0',
    ])
  })

  it('R4 wants a run that counts to end completed: converged needs a stop quantity or a reason', () => {
    // A run that counts rows and declares no stop test: converged with no reason is what the end-status rule refuses.
    const counting = (end: Partial<Algorithm<number>>): Algorithm<number> => ({
      name: 'counting',
      config: {},
      schema: channels({
        metrics: {
          loss: { description: 'the loss', direction: 'lower', quantity: 'objective' },
          rows: { description: 'rows read so far', direction: 'higher', quantity: 'progress' },
        },
      }),
      init: () => 0,
      step: (n) => n + 1,
      observe: (n) => ({ metrics: { loss: 1 / (n + 1), rows: n } }),
      ...end,
    })
    const skip = { skip: { 'R3.stop': 'it reads rows' } }
    const converged = solverCase('counting', () => counting({ done: (n) => (n >= 3 ? 'converged' : undefined) }), skip)
    expect(failing(converged)).toEqual(['R4.converged'])
    const completed = solverCase(
      'counting',
      () => counting({ done: (n) => (n >= 3 ? 'completed' : undefined), reason: () => 'every row is read (3)' }),
      skip,
    )
    expect(failing(completed)).toEqual([])
    const explained = solverCase(
      'counting',
      () => counting({ done: (n) => (n >= 3 ? 'converged' : undefined), reason: () => 'every member converged (3)' }),
      skip,
    )
    expect(failing(explained)).toEqual([])
    // Nothing stops the checker's run from outside: a run of its own that ends stopped names the wrong actor.
    const stopped = solverCase(
      'counting',
      () => counting({ done: (n) => (n >= 3 ? 'stopped' : undefined), reason: () => 'the held-out loss rose' }),
      skip,
    )
    expect(failing(stopped)).toEqual(['R4.stopped'])
  })

  it('R3 wants an objective and a stop test, accepts evidence from a Bayesian method, and a case can say why not', () => {
    const none = solverCase('halving', () =>
      halving({
        schema: channels({ metrics: { loss: { description: 'the loss' } } }),
        observe: (x) => ({ metrics: { loss: x } }),
      }),
    )
    expect(failing(none)).toEqual(['R3.objective', 'R3.stop'])
    const evidence = (): Algorithm<number> =>
      halving({
        schema: channels({ metrics: { logEvidence: { description: 'the evidence', quantity: 'evidence' }, size } }),
        observe: (x) => ({ metrics: { logEvidence: x, size: x } }),
      })
    expect(failing(solverCase('halving', evidence))).toEqual(['R3.objective'])
    expect(failing(bayesianCase('halving', evidence))).toEqual([])
    const why = { skip: { 'R3.objective': 'it minimises nothing' } }
    expect(failing(solverCase('halving', evidence, why))).toEqual([])
    expect(
      failing(
        onlineCase('halving', () =>
          halving({
            schema: channels({ metrics: { loss: { description: 'the loss' } } }),
            observe: (x) => ({ metrics: { loss: x } }),
          }),
        ),
      ),
    ).toEqual([])
  })

  it('R3 wants a gradient norm of a trainer: a change of the weights is the stop test of a solver, not of a trainer', () => {
    const changing = (): Algorithm<number> =>
      halving({
        schema: channels({ metrics: { loss, delta: { description: 'the change', quantity: 'change' } } }),
        observe: (x) => ({ metrics: { loss: x, delta: x } }),
      })
    expect(failing(solverCase('halving', changing))).toEqual([])
    expect(failing(trainerCase('halving', changing))).toEqual(['R3.stop'])
    expect(failing(trainerCase('halving', () => halving()))).toEqual([])
    expect(failing(trainerCase('halving', changing, { skip: { 'R3.stop': 'it has no gradient' } }))).toEqual([])
  })

  it('R3 does not apply to a simulation, and a simulation that ends completed with a non-finite state is a failure it must report', () => {
    const march = (change: Partial<Algorithm<number>> = {}): Algorithm<number> => ({
      name: 'march',
      config: {},
      schema: channels({ metrics: { t: { description: 'the time reached' } } }),
      init: () => 1,
      step: (x) => x * 2,
      done: (_x, t) => (t >= 5 ? 'completed' : undefined),
      reason: () => 'the end time was reached',
      observe: (_x, t) => ({ metrics: { t } }),
      ...change,
    })
    expect(failing(solverCase('march', () => march()))).toEqual(['R3.objective', 'R3.stop'])
    expect(failing(simulationCase('march', () => march()))).toEqual([])
    const blows = failureFixture(() => march({ init: () => Number.NaN }))
    expect(failing(simulationCase('march', () => march(), { failure: blows }))).toEqual(['R7.failure'])
    const guarded = failureFixture(() =>
      march({ init: () => Number.NaN, done: (x) => (Number.isFinite(x) ? undefined : 'diverged') }),
    )
    expect(failing(simulationCase('march', () => march(), { failure: guarded }))).toEqual([])
  })

  it('R4 finds a run that ends without a reason, R7 the same at a budget of two steps', () => {
    const quits = solverCase('quits', () => halving({ done: (_x, t) => (t >= 1 ? 'failed' : undefined) }))
    expect(checkObservables(quits)).toEqual([
      'R4.reason: the run ended failed with no reason',
      'R7.budget: the run ended failed with no reason',
    ])
    const says = solverCase('quits', () =>
      halving({ done: (_x, t) => (t >= 1 ? 'failed' : undefined), reason: () => 'it gave up' }),
    )
    expect(checkObservables(says)).toEqual([])
  })

  it('R4 words a run that ran out of its budget itself, so only a verdict of the algorithm can lack a reason', () => {
    const slow = solverCase('slow', () => halving({ done: () => undefined }), { steps: 3 })
    expect(checkObservables(slow)).toEqual([])
  })

  it('R5 finds an observe that runs with no tracer', () => {
    const eager = solverCase('eager', () =>
      halving({
        step(x) {
          this.observe?.(x, 0)
          return x / 2
        },
      }),
    )
    expect(checkObservables(eager).map(ruleOf)).toEqual(['R5'])
  })

  it('R7 checks a failure fixture: it must end diverged or failed, with a reason', () => {
    const ends = (status: 'diverged' | 'completed', reason?: string): Algorithm<number> =>
      halving({ done: () => status, ...(reason === undefined ? {} : { reason: () => reason }) })
    const fine = solverCase('halving', () => halving(), {
      failure: failureFixture(() => ends('diverged', 'not finite')),
    })
    expect(checkObservables(fine)).toEqual([])
    const wrongStatus = solverCase('halving', () => halving(), {
      failure: failureFixture(() => ends('completed', 'finished')),
    })
    expect(checkObservables(wrongStatus)).toEqual([
      'R7.failure: the failure fixture ended completed, expected diverged or failed',
    ])
    const silent = solverCase('halving', () => halving(), { failure: failureFixture(() => ends('diverged')) })
    expect(checkObservables(silent).map(ruleOf)).toEqual([])
  })

  it('R7 takes a failure fixture whose step throws, as the runner leaves it: a tape ended failed with the message', () => {
    const guard = (): Algorithm<number> =>
      halving({
        step: () => {
          throw new Error('the guard fired')
        },
      })
    const guarded = solverCase('halving', () => halving(), { failure: failureFixture(guard) })
    expect(checkObservables(guarded)).toEqual([])
    const wrong = solverCase('halving', () => halving(), { failure: failureFixture(guard, ['diverged']) })
    expect(checkObservables(wrong)).toEqual(['R7.failure: the failure fixture ended failed, expected diverged'])
    // A fixture that cannot be built did not run, and a main run that throws is still a case that did not run.
    const unbuilt = solverCase('halving', () => halving(), {
      failure: failureFixture(() => {
        throw new Error('cannot build')
      }),
    })
    expect(checkObservables(unbuilt)).toEqual(['R0.case: R7 (the failure fixture) threw: cannot build'])
  })

  it('R10 finds a path with two events at one step', () => {
    // Two writers of one tensor: observe and a second source that logs the same path at the same step.
    const twice = solverCase('halving', () =>
      halving({
        observe: (x) => ({
          metrics: { loss: x * x, size: x },
          tensors: { x: { role: 'param', value: [x], shape: [1] } },
        }),
        step: (x, ctx) => {
          ctx.run.tensor(ctx.t + 1, 'x', 'param', [x / 2], [1])
          return x / 2
        },
      }),
    )
    const found = checkObservables(twice).filter((p) => ruleOf(p) === 'R10.duplicate')
    expect(found.length).toBeGreaterThan(0)
    expect(found[0]).toContain('tensor x has two events at step 1')
  })

  it('R10 finds series recorded once per step at labels that are not those of the objective', () => {
    // The per-layer series is labelled with the step before the update, the global one with the step after.
    const offset = solverCase('halving', () =>
      halving({
        observe: (x, t) => (t === 0 ? {} : { metrics: { loss: x * x, size: x } }),
        step: (x, ctx) => {
          ctx.run.metric(ctx.t, 'perLayer', x)
          return x / 2
        },
      }),
    )
    const problems = checkObservables(offset)
    expect(problems.map(ruleOf)).toContain('R10.labels')
    expect(problems.find((p) => ruleOf(p) === 'R10.labels')).toContain('metric perLayer')
  })

  it('R10 passes series on the steps of the objective, and a series that is not recorded once per step', () => {
    const r10 = (c: Parameters<typeof checkObservables>[0]): string[] =>
      checkObservables(c).filter((p) => ruleOf(p).startsWith('R10'))
    // The objective is recorded after each step, and so is the other series, at the same labels.
    const aligned = solverCase('halving', () =>
      halving({
        observe: (x, t) => (t === 0 ? {} : { metrics: { loss: x * x, size: x } }),
        step: (x, ctx) => {
          ctx.run.metric(ctx.t + 1, 'aligned', x)
          return x / 2
        },
      }),
    )
    expect(r10(aligned)).toEqual([])
    // The objective also has the initial state (step 0): a series that starts at step 1 has fewer events, so it is not compared.
    const later = solverCase('halving', () =>
      halving({
        step: (x, ctx) => {
          ctx.run.metric(ctx.t + 1, 'later', x)
          return x / 2
        },
      }),
    )
    expect(r10(later)).toEqual([])
    expect(r10(solverCase('halving', () => halving()))).toEqual([])
  })

  it('R11 finds two runs on one seed that record different tapes', () => {
    let calls = 0
    const c = solverCase('halving', () => halving({ step: (x) => x / 2 + (calls++ % 3) * 1e-3 }))
    expect(failing(c)).toContain('R11')
  })

  it('R12 to R14 pass a random walk that draws from the step key, which a fork on another seed leaves', () => {
    const walk = halving({ step: (x, ctx) => x / 2 + (uniform(ctx.key, [1]).data[0] ?? 0) * 1e-3 })
    expect(checkObservables(solverCase('halving', () => walk, { randomSteps: true }))).toEqual([])
  })

  it('R13 finds a step that leans on what init left behind, which a run resumed from a checkpoint never ran', () => {
    const c = solverCase('halving', () => {
      let factor = 1
      return halving({
        init: () => {
          factor = 0.5
          return 8
        },
        step: (x) => x * factor,
      })
    })
    expect(failing(c)).toEqual(['R13'])
  })

  it('R14 finds steps said to be random that a fork on another seed repeats, and is not asked otherwise', () => {
    expect(failing(solverCase('halving', () => halving(), { randomSteps: true }))).toEqual(['R14'])
    expect(failing(solverCase('halving', () => halving()))).toEqual([])
  })

  it('R14 holds a case whose randomness is at the start only to forks that continue exactly', () => {
    // The start draws from the init key and the steps draw nothing: a fork on another seed continues as the run did.
    const start = halving({ init: (key) => 8 + (uniform(key, [1]).data[0] ?? 0), step: (x) => x / 2 })
    expect(failing(solverCase('halving', () => start, { startOnly: true }))).toEqual([])
    // A step that draws is seen: the fork on seed 1 leaves the run.
    const walk = halving({ step: (x, ctx) => x / 2 + (uniform(ctx.key, [1]).data[0] ?? 0) * 1e-3 })
    expect(failing(solverCase('halving', () => walk, { startOnly: true }))).toEqual(['R14'])
    // The two marks say opposite things.
    expect(failing(solverCase('halving', () => walk, { startOnly: true, randomSteps: true }))).toEqual(['R0.case'])
  })

  it('R12 to R14 seek and fork a method as a session', () => {
    const method = defineMethod({
      name: 'walk',
      config: dict({}),
      make: () => halving({ step: (x, ctx) => x / 2 + (uniform(ctx.key, [1]).data[0] ?? 0) * 1e-3 }),
      contract: {},
    })
    expect(failing(methodCase('simulation', 'walk', () => method, { randomSteps: true }))).toEqual([])
  })

  it('reports a case that throws as R0 and runs nothing else', () => {
    const c = solverCase('boom', () =>
      halving({
        init: () => {
          throw new Error('no data')
        },
      }),
    )
    expect(checkObservables(c)).toEqual(['R0.case: the run threw: no data'])
  })

  it('runs a method as a session over its contract (R1 and R3 read the contract)', () => {
    const contract = {
      'solver/objective': scalar({ description: 'the loss', direction: 'lower', quantity: 'objective' }),
      'solver/gradNorm': scalar({ description: 'the gradient', direction: 'lower', quantity: 'stationarity' }),
      'solver/unused': scalar({ description: 'never logged' }),
    }
    const method = () =>
      defineMethod({
        name: 'halving',
        config: dict({}),
        make: () => ({
          name: 'halving',
          config: {},
          init: () => 8,
          step: (x: number, ctx) => {
            ctx.log('solver/objective', x * x)
            ctx.log('solver/gradNorm', x)
            return x / 2
          },
          done: (x: number) => (x < 1 ? ('converged' as const) : undefined),
        }),
        contract,
      })
    expect(checkObservables(methodCase('solver', 'halving', method))).toEqual([
      'R1.never-emitted: metric solver/unused is declared and never emitted',
    ])
  })

  it('checks an estimator: its method, the description of its derived paths, its cheap probes (R8)', () => {
    const make = (probe: () => number) => {
      const method = defineMethod({
        name: 'fake',
        config: dict({}),
        make: () => ({
          name: 'fake',
          config: {},
          init: () => 8,
          step: (x: number, ctx) => {
            ctx.log('solver/objective', x * x)
            ctx.log('solver/gradNorm', x)
            return x / 2
          },
          done: (x: number) => (x < 1 ? ('converged' as const) : undefined),
        }),
        contract: {
          'solver/objective': scalar({ description: 'the loss', direction: 'lower', quantity: 'objective' }),
          'solver/gradNorm': scalar({ description: 'the gradient', direction: 'lower', quantity: 'stationarity' }),
          'model/summary': derived({ compute: (s: number) => probe() + s }),
          'model/surface': derived({ description: 'a big picture', cost: 'dear', compute: (s: number) => s }),
        },
      })
      return {
        fit: () => ({}),
        method: () => method,
        session: (_data: unknown, options?: Parameters<typeof session<number, Record<string, never>, string>>[1]) =>
          session(method, options),
      }
    }
    expect(checkObservables(estimatorCase('fake', () => make(() => 1), null))).toEqual([
      'R8.described: derived path model/summary has no description',
    ])
    // a cheap probe is computed at every step of a session that records everything, so one that throws fails the run
    const throws = estimatorCase(
      'fake',
      () =>
        make(() => {
          throw new Error('no fit yet')
        }),
      null,
    )
    expect(checkObservables(throws)).toEqual(['R0.case: the run threw: no fit yet'])
    const silent = estimatorCase('fake', () => make(() => Number.NaN), null)
    expect(checkObservables(silent)).toEqual(['R8.described: derived path model/summary has no description'])
  })

  it('wraps an algorithm that logs by a contract and runs it as a session; a dear derived path stays uncomputed (R6)', () => {
    type Path = 'solver/objective' | 'solver/gradNorm' | 'model/surface'
    const algorithm: Algorithm<number, Path> = {
      name: 'fake',
      config: {},
      init: () => 8,
      step: (x, ctx) => {
        ctx.log('solver/objective', x * x)
        ctx.log('solver/gradNorm', x)
        return x / 2
      },
      done: (x) => (x < 1 ? 'converged' : undefined),
    }
    const contract = {
      'solver/objective': scalar({ description: 'the loss', direction: 'lower', quantity: 'objective' }),
      'solver/gradNorm': scalar({ description: 'the size', direction: 'lower', quantity: 'stationarity' }),
      'model/surface': derived({ description: 'a big picture', cost: 'dear', compute: (s: number) => s }),
    }
    expect(checkObservables(contractCase('solver', 'fake', () => algorithm, contract, { steps: 20 }))).toEqual([])
    // the same contract with no description on the objective is found through the session's contract
    const bare = { ...contract, 'solver/objective': scalar({ direction: 'lower', quantity: 'objective' }) }
    expect(failing(contractCase('solver', 'fake', () => algorithm, bare, { steps: 20 }))).toEqual(['R2.description'])
  })

  it('wants every estimator to have a method and a session: one with only fit fails R8', () => {
    const plain = { fit: () => ({}) }
    const problems = checkObservables(estimatorCase('plain', () => plain, null))
    expect(problems).toContain('R8.method: the estimator has no method and session')
    expect(problems).toContain('R4.end: the root run has no end event on the tape')
  })

  it('wants a path function to leave a tape: with no tracer taken, R4 reports the empty tape', () => {
    expect(checkObservables(pathCase('path', () => 1))).toEqual(['R4.end: the root run has no end event on the tape'])
  })

  it('rejects a case whose subject does not fit its kind', () => {
    const wrong = estimatorCase('plain', () => ({ fit: () => ({}) }), null)
    expect(inspectObservables({ ...wrong, kind: 'solver', subject: { type: 'call', call: () => 1 } }).problems).toEqual(
      ['R0.case: only a case of kind path takes a call subject'],
    )
  })
})

describe('the table of rules', () => {
  it('has a cell for every rule and kind, and gives a reason for every one that does not apply', () => {
    for (const [id, rule] of Object.entries(observableRules)) {
      expect(Object.keys(rule.kinds).sort(), id).toEqual([
        'bayesian',
        'estimator',
        'online',
        'path',
        'simulation',
        'solver',
        'trainer',
      ])
      for (const cell of Object.values(rule.kinds))
        if (typeof cell === 'object') expect(cell.na.length).toBeGreaterThan(10)
    }
  })
})

describe('completeness against an index', () => {
  const cases = [solverCase('a', () => halving()), solverCase('b:variant', () => halving())]
  const exports = { a: 1, b: 1, c: 1, d: 1 }

  it('reports what the index has and the table lacks, and what the table names that does not exist', () => {
    expect(completenessProblems(['a', 'b', 'c', 'd'], cases, { c: 'results only' }, exports)).toEqual([
      'R9.index: d is in the agent index and has no case and no notCovered entry',
    ])
    expect(completenessProblems([], [solverCase('missing', () => halving())], {}, exports)).toEqual([
      'R9.export: the case missing names missing, which the domain does not export',
    ])
    expect(completenessProblems(['a'], cases, { a: 'both', gone: 'no such export', c: ' ' }, exports)).toEqual([
      'R9.case: a has a case and is also listed as not covered',
      'R9.export: notCovered names gone, which the domain does not export',
      'R9.case: notCovered c has no reason',
    ])
  })

  it('names the export of a case by its id up to the first colon', () => {
    expect(exportOf('loggedSolver:lbfgs')).toBe('loggedSolver')
    expect(exportOf('bfgsAlgorithm')).toBe('bfgsAlgorithm')
  })
})
