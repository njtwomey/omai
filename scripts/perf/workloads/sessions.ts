/**
 * The session and message-passing workloads: a toy session that logs every 100 steps, expectation propagation on the radon model with
 * the logs off, a factor-granularity sweep over a chain of 10,000 factors, and TrueSkill through time (which only the newer tree has).
 */
import type { Workload } from './types.ts'

const g = 'sessions'

export const sessionWorkloads: readonly Workload[] = [
  {
    id: 'sessions/toy-session',
    group: g,
    title: 'a session of 100,000 steps of a counting method, logging every 100 steps',
    setup: async (use) => {
      const { defineMethod, Log, metricSeries, scalar, session } = await use('trace')
      const { dict } = await use('space')
      const count = defineMethod({
        name: 'count',
        config: dict({}),
        make: () => ({
          name: 'count',
          config: {},
          init: () => 0,
          step: (s: number, ctx) => {
            ctx.log('n', s)
            return s + 1
          },
          serialise: (s: number) => s,
          deserialise: (j) => j as number,
        }),
        contract: { n: scalar() },
      })
      return () => {
        const s = session(count, { mode: 'eager', steps: 100000, logs: { n: Log({ every: 100 }) } })
        return metricSeries(s.run(), 'n').values
      }
    },
  },
  {
    id: 'sessions/ep-radon-logs-off',
    group: g,
    title: 'expectation propagation on the radon model, session with the logs off',
    setup: async (use) => {
      const { session } = await use('trace')
      const { benchmarkModels } = await use('probprog/models')
      const { epSpecMethod } = await use('probprog/inference')
      const radon = benchmarkModels().find((m) => m.name === 'radon')
      if (radon === undefined) throw new Error('no radon model')
      const method = epSpecMethod(radon.bound())
      return () => {
        const s = session(method as never, { seed: 1, steps: 202, mode: 'eager', config: { tol: 1e-9 }, logs: 'off' })
        const post = (
          method.posterior as undefined | ((state: unknown, config: unknown) => { logEvidence?: { value: number } })
        )?.(s.state, s.config)
        return { sweeps: s.t, status: String(s.status ?? ''), evidence: post?.logEvidence?.value }
      }
    },
  },
  {
    id: 'sessions/ep-sweep-10000',
    group: g,
    title: 'one factor-granularity EP sweep over a chain of 10,000 factors',
    setup: async (use) => {
      const M = await use('message-passing')
      const { runAlgorithm } = await use('trace')
      const { toFlat } = await use('tensor')
      const { key, normal } = await use('random')
      const n = 5000
      const obs = toFlat(normal(key(1), [n]))
      const variables = [
        ...obs.map((_, i) => ({ name: `x${i}`, family: { kind: 'gaussian' as const } })),
        ...obs.map((y, i) => ({ name: `y${i}`, family: { kind: 'gaussian' as const }, observed: y })),
      ]
      const factors = [
        M.gaussianPrior('x0', 0, 4),
        ...obs
          .slice(1)
          .map((_, i) => ({ operator: 'gaussian', args: [`x${i + 1}`, `x${i}`], params: { precision: 4 } })),
        ...obs.map((_, i) => ({ operator: 'gaussian', args: [`y${i}`, `x${i}`], params: { precision: 2 } })),
      ]
      const graph = M.compileGraph({ variables, factors }, M.defaultOperators())
      return () => {
        const alg = M.epAlgorithm(graph, { granularity: 'factor', schedule: 'serial', maxSweeps: 1 })
        const r = runAlgorithm(alg, { maxSteps: 20000 })
        return { steps: r.steps, marginals: M.mpSnapshot(graph, r.state).marginals }
      }
    },
  },
  {
    id: 'sessions/trueskill-through-time-1000',
    group: g,
    title: 'TrueSkill through time on 1,000 matches among 40 players, 4 sweeps',
    setup: async (use) => {
      const M = await use('message-passing')
      const { add, floor, mod, mul, toFlat } = await use('tensor')
      const { key, uniform } = await use('random')
      const first = floor(mul(uniform(key(1), [1000]), 40))
      const second = mod(add(first, add(1, floor(mul(uniform(key(2), [1000]), 39)))), 40)
      const a = toFlat(first)
      const b = toFlat(second)
      const matches = a.map((p, i) => ({ teams: [p, b[i] as number] }))
      return () => M.trueskillThroughTime(matches, { maxSweeps: 4 }).skills
    },
  },
]
