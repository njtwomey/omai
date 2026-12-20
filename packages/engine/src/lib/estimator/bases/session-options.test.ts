// The options of trace's session reach the session of every base: the interval of checkpoints (seek and fork match a
// straight run at a fine and a coarse one, and the tape holds what was asked for), none at all, and the interval's
// default over the steps the session runs.
import { describe, expect, it } from 'vitest'
import { agentSession } from '../../agents/agent-base.ts'
import { qLearning } from '../../agents/tabular.ts'
import { generate } from '../../data/index.ts'
import { moons } from '../../datasets/index.ts'
import { frozenLake } from '../../environments/index.ts'
import { mlpClassifier } from '../../networks/mlp.ts'
import { semiSupervisedClassifier } from '../../networks/semi-supervised-network.ts'
import { key } from '../../random/index.ts'
import { make } from '../../rl/index.ts'
import { arange, asTensor, equal, mod, where } from '../../tensor/index.ts'
import type { Run } from '../../trace/index.ts'

const { data } = generate(moons, { knobs: { n: 60, noise: 0.1 }, key: key(1) })
const labelled = { x: data.x, y: data.y ?? [] }
// Every tenth row keeps its label, the rest are unlabelled.
const partial = { x: data.x, y: where(equal(mod(arange(60), 10), 0), asTensor(data.y ?? []), -1) }

/** The steps at which the tape holds a checkpoint. */
const checkpointed = (run: Run): number[] => run.events.flatMap((e) => (e.type === 'checkpoint' ? [e.step] : []))

/** A session made with some options, the parameters at a step, and its step count when stepped to its end. */
interface Subject {
  readonly name: string
  readonly steps: number
  readonly open: (options: { checkpointEvery?: number; past?: boolean }) => {
    advance(budget?: { steps: number }): unknown
    readonly t: number
    run(): Run
    paramsAt(t: number): unknown
    fork(t: number): { advance(): unknown; readonly t: number; paramsAt(t: number): unknown }
  }
}

const iterativeSubject: Subject = {
  name: 'the iterative base (semiSupervisedClassifier)',
  steps: 40,
  open: (options) => {
    const estimator = semiSupervisedClassifier({ hidden: [4], steps: 40, batchSize: 8 })
    const wrap = (s: ReturnType<typeof estimator.session>) => ({
      advance: (budget?: { steps: number }) => s.advance(budget),
      get t() {
        return s.t
      },
      run: () => s.run(),
      paramsAt: (t: number) => s.fittedAt(t).params,
      fork: (t: number) => wrap(s.fork(t)),
    })
    return wrap(estimator.session(partial, { key: key(2), ...options }))
  },
}

const trainerSubject: Subject = {
  name: 'the trainer base (mlpClassifier)',
  steps: 30,
  open: (options) => {
    const estimator = mlpClassifier({ hidden: [4], steps: 30, batchSize: 10 })
    const wrap = (s: ReturnType<typeof estimator.session>) => ({
      advance: (budget?: { steps: number }) => s.advance(budget),
      get t() {
        return s.t
      },
      run: () => s.run(),
      paramsAt: (t: number) => s.fittedAt(t).params,
      fork: (t: number) => wrap(s.fork(t)),
    })
    return wrap(estimator.session(labelled, { key: key(3), ...options }))
  },
}

const agentSubject: Subject = {
  name: 'the agent base (Q-learning on the frozen lake)',
  steps: 120,
  open: (options) => {
    const env = make(frozenLake)
    const s0 = agentSession(env, qLearning(env, { gamma: 0.95 }), { maxSteps: 120, seed: 4, ...options })
    const wrap = (s: typeof s0) => ({
      advance: (budget?: { steps: number }) => s.advance(budget),
      get t() {
        return s.t
      },
      run: () => s.run(),
      paramsAt: (t: number) => s.agentAt(t),
      fork: (t: number) => wrap(s.fork(t)),
    })
    return wrap(s0)
  },
}

describe.each([iterativeSubject, trainerSubject, agentSubject])('$name', (subject) => {
  // The parameters at every step of a run stepped one at a time, keeping no checkpoints.
  const straight = subject.open({ past: false })
  const reference: unknown[] = [structuredCloneOf(straight.paramsAt(0))]
  while (straight.t < subject.steps) {
    straight.advance({ steps: 1 })
    reference.push(structuredCloneOf(straight.paramsAt(straight.t)))
  }

  it.each([1, 7])('seeks and forks as a straight run, with a checkpoint every %i steps', (every) => {
    const s = subject.open({ checkpointEvery: every })
    s.advance()
    expect(s.t).toBe(subject.steps)
    const kept = checkpointed(s.run())
    expect(kept.length).toBeGreaterThan(1)
    expect(kept.every((t) => t % every === 0)).toBe(true)
    for (const t of [3, 13, 22, subject.steps]) expect(structuredCloneOf(s.paramsAt(t))).toEqual(reference[t])
    const fork = s.fork(13)
    fork.advance()
    expect(fork.t).toBe(subject.steps)
    expect(structuredCloneOf(fork.paramsAt(fork.t))).toEqual(reference[subject.steps])
  })

  it('keeps no checkpoint with past: false, and replays from the start', () => {
    const s = subject.open({ past: false })
    s.advance()
    expect(checkpointed(s.run())).toEqual([])
    expect(structuredCloneOf(s.paramsAt(13))).toEqual(reference[13])
  })

  it('refuses an interval that is not a positive whole number of steps', () => {
    expect(() => subject.open({ checkpointEvery: 0 })).toThrow(/checkpointEvery/)
    expect(() => subject.open({ checkpointEvery: 2.5 })).toThrow(/checkpointEvery/)
  })
})

describe('the default interval of checkpoints', () => {
  it('is about a hundred over the steps the session runs, not over the estimator budget', () => {
    // A budget of 1000 steps, of which the session runs 200: a checkpoint every 2 steps, not every 10.
    const s = semiSupervisedClassifier({ hidden: [4], steps: 1000, batchSize: 8 }).session(partial, {
      key: key(2),
      steps: 200,
    })
    s.advance()
    const kept = checkpointed(s.run())
    expect(kept.slice(0, 3)).toEqual([0, 2, 4])
  })
})

/** A plain copy of parameters, to compare by value (tensors as their entries). */
function structuredCloneOf(value: unknown): unknown {
  return JSON.parse(
    JSON.stringify(value, (_k, v) =>
      v instanceof Float64Array || v instanceof Float32Array || v instanceof Int32Array ? Array.from(v) : v,
    ),
  )
}
