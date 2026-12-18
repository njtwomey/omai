// The running sums of the beliefs of variables with many edges: against the exact sum of the messages (how far they drift, when they are added
// up again), and in a run (the sums at the end of a sweep, a resume in the middle of one, messages the sums were not made with).
import { describe, expect, it } from 'vitest'
import { key, normal } from '../../random/index.ts'
import { toArray, toFlat } from '../../tensor/index.ts'
import { decodeState, encodeState, runAlgorithm } from '../../trace/index.ts'
import * as M from '../index.ts'
import { DRIFT_BOUND, RunningSums, TRACKED_DEGREE, trackedOf } from './_sums.ts'

const operators = M.defaultOperators()

/** A graph of one variable of a family with `n` flat priors on it (so `n` edges). */
function variableWith(kind: M.FamilySpec, n: number): M.CompiledGraph {
  const family = M.familyOf(kind)
  const prior = (): M.FactorSpec => ({ operator: 'prior', args: ['x'], params: { eta: [...family.flat] } })
  return M.compileGraph(
    { variables: [{ name: 'x', family: kind }], factors: Array.from({ length: n }, prior) },
    operators,
  )
}

/** The sum of values with a running compensation (Neumaier): the true sum to a few ulps, whatever the order and the cancellation. */
function compensatedSum(values: readonly number[]): number {
  let sum = 0
  let lost = 0
  for (const v of values) {
    const t = sum + v
    lost += Math.abs(sum) >= Math.abs(v) ? sum - t + v : v - t + sum
    sum = t
  }
  return sum + lost
}

/** The largest relative difference of two messages, entry by entry. */
function relative(a: readonly number[], b: readonly number[]): number {
  return Math.max(...a.map((v, i) => Math.abs(v - (b[i] as number)) / Math.abs(b[i] as number)))
}

/** The sums of a step that starts from messages `start` and writes into a copy of them. */
function stepOver(g: M.CompiledGraph, start: number[][]): { sums: RunningSums; messages: number[][] } {
  const messages = start.map((m) => [...m])
  const sums = RunningSums.of(g, { messages: start }, messages)
  if (sums === undefined) throw new Error('the graph keeps no running sum')
  return { sums, messages }
}

describe('the variables that keep a running sum', () => {
  it('are those of an additive family with TRACKED_DEGREE edges or more', () => {
    expect(trackedOf(variableWith({ kind: 'gaussian' }, TRACKED_DEGREE - 1)).variables).toEqual([])
    expect(trackedOf(variableWith({ kind: 'gaussian' }, TRACKED_DEGREE)).variables).toEqual([0])
    expect(trackedOf(variableWith({ kind: 'gamma' }, TRACKED_DEGREE)).variables).toEqual([0])
    // A discrete family renormalises after every product, so its belief is not a sum.
    expect(trackedOf(variableWith({ kind: 'discrete', size: 3 }, TRACKED_DEGREE)).variables).toEqual([])
  })
})

describe('a running sum against the exact sum of the messages', () => {
  const n = 4000
  const updates = 200_000
  const g = variableWith({ kind: 'gaussian' }, n)
  const start = (toArray(normal(key(1), [n, 2])) as number[][]).map((row) => [
    row[0] as number,
    0.5 + Math.abs(row[1] as number),
  ])

  it('stays within 1e-12 of the exact sum through 200,000 updates of a variable of 4,000 edges, by being added up again every few hundred', () => {
    const { sums, messages } = stepOver(g, start)
    const draws = toFlat(normal(key(2), [updates, 3]))
    sums.belief(0)
    let worst = 0
    let againstTruth = 0
    let refreshes = 0
    let bound = 0
    for (let t = 0; t < updates; t++) {
      const e = Math.floor(Math.abs(draws[3 * t] as number) * 1e6) % n
      const next = [2 * (draws[3 * t + 1] as number), 0.5 + 0.8 * Math.abs(draws[3 * t + 2] as number)]
      const old = messages[e] as number[]
      messages[e] = next
      sums.moved(e, old, next)
      const row = sums.seal(messages)[0] as readonly number[]
      // A bound that fell was reset: the sum was added up again.
      if ((row[2] as number) < bound) refreshes++
      bound = row[2] as number
      expect(bound).toBeLessThanOrEqual(DRIFT_BOUND * Math.abs(row[0] as number) + 1e-300)
      if (t % 500 === 499) {
        const sum = sums.belief(0) as number[]
        worst = Math.max(worst, relative(sum, M.beliefOf(g, messages, 0)))
        // Against the true sum, in units of the sum of the absolute values of the terms (what a sum of 4,000 terms can be asked for even
        // when they cancel): the left-to-right sum is a few 1e-15 away, and the running sum no further.
        for (const i of [0, 1]) {
          const terms = messages.map((m) => m[i] as number)
          const scale = terms.reduce((a, v) => a + Math.abs(v), 0)
          againstTruth = Math.max(againstTruth, Math.abs((sum[i] as number) - compensatedSum(terms)) / scale)
        }
      }
    }
    expect(worst).toBeLessThan(1e-12)
    expect(againstTruth).toBeLessThan(2e-14)
    expect(refreshes).toBeGreaterThan(updates / 3000)
    expect(refreshes).toBeLessThan(updates / 100)
  })

  it('is added up again when a very large message leaves it, which a sum that is never added up again would not recover from', () => {
    const { sums, messages } = stepOver(g, start)
    const big = [0, 1e12]
    const small = [...(messages[7] as number[])]
    let naive = (sums.belief(0) as number[]).slice()
    for (const [from, to] of [
      [small, big],
      [big, small],
    ] as const) {
      messages[7] = [...to]
      sums.moved(7, from, to)
      naive = naive.map((v, i) => v + ((to[i] as number) - (from[i] as number)))
    }
    const exact = M.beliefOf(g, messages, 0)
    expect(sums.belief(0)).toEqual(exact)
    expect(relative(naive, exact)).toBeGreaterThan(1e-9)
  })

  it('is added up again when a message is not finite, and when it is replaced', () => {
    const { sums, messages } = stepOver(g, start)
    sums.belief(0)
    const old = messages[11] as number[]
    messages[11] = [Number.NaN, 1]
    sums.moved(11, old, messages[11])
    expect(sums.belief(0)).toEqual(M.beliefOf(g, messages, 0))
    expect(Number.isNaN((sums.belief(0) as number[])[0])).toBe(true)
    const bad = messages[11] as number[]
    messages[11] = [0.5, 2]
    sums.moved(11, bad, messages[11])
    expect(sums.belief(0)).toEqual(M.beliefOf(g, messages, 0))
    expect(Number.isFinite((sums.belief(0) as number[])[0])).toBe(true)
  })

  it('gives the belief without an edge as the sum less its message', () => {
    const { sums, messages } = stepOver(g, start)
    const exact = M.beliefOf(g, messages, 0)
    const without = sums.without(0, 5) as number[]
    const own = messages[5] as number[]
    expect(without).toEqual(exact.map((v, i) => v - (own[i] as number)))
  })
})

/** One Gaussian `x` with `n` probit observations: a variable above the degree where the sums are kept. */
function probitStar(n: number): M.CompiledGraph {
  const variables: M.VariableSpec[] = [{ name: 'x', family: { kind: 'gaussian' } }]
  const factors: M.FactorSpec[] = [M.gaussianPrior('x', 0, 4)]
  for (let i = 0; i < n; i++) {
    variables.push({ name: `y${i}`, family: { kind: 'bernoulli' }, observed: (i * 7) % 5 < 3 ? 1 : 0 })
    factors.push({ operator: 'probit', args: [`y${i}`, 'x'] })
  }
  return M.compileGraph({ variables, factors }, operators)
}

describe('the sums in a run', () => {
  const g = probitStar(70)
  const alg = M.epAlgorithm(g, { granularity: 'message', tol: 1e-12 })
  const states = (steps: number): M.MpState[] => {
    const out: M.MpState[] = []
    let s = alg.init({} as never)
    out.push(s)
    for (let t = 0; t < steps; t++) {
      s = alg.step(s, {} as never)
      out.push(s)
    }
    return out
  }

  it('are the exact beliefs at the end of every sweep, with no error left', () => {
    const run = states(300)
    const ends = run.filter((s) => s.cursor === 0 && s.sweeps > 0)
    expect(ends.length).toBeGreaterThan(2)
    for (const s of ends) {
      const row = (s.sums as readonly (readonly number[])[])[0] as readonly number[]
      expect(row.slice(0, 2)).toEqual(M.beliefOf(g, s.messages, 0))
      expect(row.slice(2)).toEqual([0, 0])
    }
  })

  it('carry a bound on their error in the middle of a sweep, and a run resumed there takes the steps of the original', () => {
    const run = states(40)
    const middle = run[40] as M.MpState
    expect(middle.cursor).toBeGreaterThan(0)
    const row = (middle.sums as readonly (readonly number[])[])[0] as readonly number[]
    expect(row[2]).toBeGreaterThan(0)
    const json = encodeState(alg, middle) as never
    let straight = middle
    let resumed = decodeState(alg, json) as M.MpState
    for (let t = 0; t < 120; t++) {
      straight = alg.step(straight, {} as never)
      resumed = alg.step(resumed, {} as never)
      expect(encodeState(alg, resumed)).toEqual(encodeState(alg, straight))
    }
  })

  it('are made when read in a state saved without them, which then ends in the same beliefs to the last few bits', () => {
    const run = states(40)
    const middle = run[40] as M.MpState
    const json = encodeState(alg, middle) as Record<string, unknown>
    const { sums: _sums, ...without } = json
    let a = middle
    let b = decodeState(alg, without as never) as M.MpState
    expect(b.sums).toBeUndefined()
    for (let t = 0; t < 400; t++) {
      a = alg.step(a, {} as never)
      b = alg.step(b, {} as never)
    }
    expect(relative(M.beliefOf(g, a.messages, 0), M.beliefOf(g, b.messages, 0))).toBeLessThan(1e-12)
  })

  it('are not used with messages they were not made with', () => {
    const run = states(40)
    const middle = run[40] as M.MpState
    const messages = middle.messages.map((m) => [...m])
    const [h, j] = messages[3] as number[]
    messages[3] = [(h as number) + 1, j as number]
    const { sums: _sums, ...rest } = middle
    const foreign: M.MpState = { ...middle, messages }
    const plain: M.MpState = { ...rest, messages }
    expect(foreign.sums).toBeDefined()
    expect(encodeState(alg, alg.step(foreign, {} as never))).toEqual(encodeState(alg, alg.step(plain, {} as never)))
  })
})

describe('a variable of many edges converges to the exact answer', () => {
  it('on Gaussian observations the posterior is the conjugate one (EP is exact on a tree)', () => {
    const n = 200
    const ys = (i: number): number => Math.sin(i + 1) * 2
    const ps = (i: number): number => 1 + (i % 3)
    const variables: M.VariableSpec[] = [{ name: 'x', family: { kind: 'gaussian' } }]
    const factors: M.FactorSpec[] = [M.gaussianPrior('x', 0, 4)]
    let precision = 0.25
    let information = 0
    for (let i = 0; i < n; i++) {
      variables.push({ name: `y${i}`, family: { kind: 'gaussian' }, observed: ys(i) })
      factors.push({ operator: 'gaussian', args: [`y${i}`, 'x'], params: { precision: ps(i) } })
      precision += ps(i)
      information += ps(i) * ys(i)
    }
    const g = M.compileGraph({ variables, factors }, operators)
    let s = M.epAlgorithm(g, { granularity: 'factor', tol: 1e-14 }).init({} as never)
    const alg = M.epAlgorithm(g, { granularity: 'factor', tol: 1e-14 })
    for (let t = 0; t < 3 * (n + 1); t++) s = alg.step(s, {} as never)
    const x = M.marginalsOf(g, s)['x'] as Record<string, number>
    expect(Math.abs((x['mean'] as number) / (information / precision) - 1)).toBeLessThan(1e-12)
    expect(Math.abs((x['variance'] as number) * precision - 1)).toBeLessThan(1e-12)
  })
})

describe('a variable defined by a deterministic factor, under variational message passing', () => {
  it('keeps the beliefs of a variable of many edges and of a defined one right: the means are those of the joint Gaussian', () => {
    const n = 80
    // x ~ N(0, 4) and y ~ N(0.5, 2); s = x + y; n noisy readings of x and n of s. The joint posterior of (x, y) is Gaussian and the
    // mean-field means of VMP are its means.
    const variables: M.VariableSpec[] = [
      { name: 'x', family: { kind: 'gaussian' } },
      { name: 'y', family: { kind: 'gaussian' } },
      { name: 's', family: { kind: 'gaussian' } },
    ]
    const factors: M.FactorSpec[] = [
      M.gaussianPrior('x', 0, 4),
      M.gaussianPrior('y', 0.5, 2),
      { operator: 'sum', args: ['s', 'x', 'y'], params: { n: 2 } },
    ]
    let px = 0.25
    let hx = 0
    let q = 0
    let qo = 0
    for (let i = 0; i < n; i++) {
      const p = 1 + (i % 3)
      const z = Math.sin(i + 1)
      const w = 2 + (i % 2)
      const o = 0.5 + Math.cos(i + 2)
      variables.push({ name: `z${i}`, family: { kind: 'gaussian' }, observed: z })
      variables.push({ name: `o${i}`, family: { kind: 'gaussian' }, observed: o })
      factors.push({ operator: 'gaussian', args: [`z${i}`, 'x'], params: { precision: p } })
      factors.push({ operator: 'gaussian', args: [`o${i}`, 's'], params: { precision: w } })
      px += p
      hx += p * z
      q += w
      qo += w * o
    }
    const g = M.compileGraph({ variables, factors }, operators)
    expect(trackedOf(g).variables).toEqual([0, 2])
    const r = runAlgorithm(M.vmpAlgorithm(g, { tol: 1e-14, maxSweeps: 2000 }), { maxSteps: 2000 })
    expect(r.status).toBe('converged')
    // The precision matrix of (x, y) and its information vector.
    const a = px + q
    const b = q
    const c = 0.5 + q
    const det = a * c - b * b
    const h = [hx + qo, 0.25 + qo]
    const mx = (c * (h[0] as number) - b * (h[1] as number)) / det
    const my = (a * (h[1] as number) - b * (h[0] as number)) / det
    const mean = (name: string): number => (M.marginalsOf(g, r.state)[name] as unknown as { mean: number }).mean
    expect(Math.abs(mean('x') - mx)).toBeLessThan(1e-9)
    expect(Math.abs(mean('y') - my)).toBeLessThan(1e-9)
    expect(Math.abs(mean('s') - (mx + my))).toBeLessThan(1e-9)
  })
})
