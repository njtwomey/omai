// The wrapper around every distribution function: it steps aside for a finite concrete argument and guards the family's expression
// otherwise. Tested on about forty families, on events, dtypes and gradients against what the guards must do (a NaN in gives a NaN out,
// an infinity is outside the support or at the end of the distribution function, the shape of the argument is kept, an argument given
// as a tensor, a nested array or a typed array gives the same numbers) and against a copy of the previous always-on guards on
// specifications built for the edges: a result that is not as wide as the argument, other dtypes, event shapes, traced arguments
// and parameters.
import { describe, expect, it } from 'vitest'
import { grad, jvp, vmap } from '../autodiff/index.ts'
import {
  add,
  any,
  asTensor,
  cast,
  div,
  exp,
  greater,
  isfinite,
  isnan,
  log,
  log1p,
  mul,
  neg,
  ones,
  reshape,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  tensor,
  toFlat,
  type Value,
  where,
} from '../tensor/index.ts'
import { type DistributionSpec, defineDistribution, unavailable } from './distribution.ts'
import * as D from './index.ts'

const view = new DataView(new ArrayBuffer(8))

const finite = [-3, -1, -0.5, 0, 0.25, 0.5, 1, 2, 3, 7, 20]
const special = [...finite, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]
// Probabilities for the quantile functions: some families search for a root and take long over an argument outside [0, 1].
const probs = [0, 0.001, 0.3, 0.5, 0.9, 1]
const specialProbs = [...probs, Number.NaN]

// The same numbers as a finite vector, a vector with NaN and infinities, a matrix, a scalar and a nested array.
function _argumentsFrom(values: readonly number[], withSpecials: readonly number[]): Record<string, TensorLike> {
  return {
    vector: tensor(values),
    specials: tensor(withSpecials),
    matrix: reshape(tensor(values.slice(0, 6)), [2, 3]),
    scalar: tensor(values[2] ?? 0),
    nested: [...values],
    typed: Float64Array.from(values),
  }
}

type Method = 'logProb' | 'prob' | 'cdf' | 'sf' | 'logCdf' | 'logSf' | 'ppf' | 'isf'
const xMethods: readonly Method[] = ['logProb', 'prob', 'cdf', 'sf', 'logCdf', 'logSf']
const qMethods: readonly Method[] = ['ppf', 'isf']

const _allMethods: readonly Method[] = [...xMethods, ...qMethods]

const families: readonly (readonly [string, () => D.Distribution])[] = [
  ['normal', () => D.normal(1, 2)],
  ['halfNormal', () => D.halfNormal(2)],
  ['logNormal', () => D.logNormal(0, 1)],
  ['truncatedNormal', () => D.truncatedNormal(0, 1, -1, 2)],
  ['skewNormal', () => D.skewNormal(0, 1, 3)],
  ['uniform', () => D.uniform(-1, 3)],
  ['beta', () => D.beta(2, 3)],
  ['kumaraswamy', () => D.kumaraswamy(2, 3)],
  ['logitNormal', () => D.logitNormal(0, 1)],
  ['triangular', () => D.triangular(0, 1, 3)],
  ['studentT', () => D.studentT(3, 0, 1)],
  ['cauchy', () => D.cauchy(0, 1)],
  ['halfCauchy', () => D.halfCauchy(1)],
  ['laplace', () => D.laplace(0, 1)],
  ['logistic', () => D.logistic(0, 1)],
  ['pareto', () => D.pareto(3, 1)],
  ['gamma', () => D.gamma(2, 1.5)],
  ['exponential', () => D.exponential(2)],
  ['inverseGamma', () => D.inverseGamma(3, 2)],
  ['chi2', () => D.chi2(4)],
  ['weibull', () => D.weibull(1.5, 2)],
  ['fDistribution', () => D.fDistribution(5, 7)],
  ['gumbel', () => D.gumbel(0, 1)],
  ['generalisedExtremeValue', () => D.generalisedExtremeValue(0, 1, 0.2)],
  ['vonMises', () => D.vonMises(0, 2)],
  ['poisson', () => D.poisson(3)],
  ['binomial', () => D.binomial(20, 0.3)],
  ['geometric', () => D.geometric(0.2)],
  ['negativeBinomial', () => D.negativeBinomial(3, 0.4)],
  ['betaBinomial', () => D.betaBinomial(10, 2, 3)],
  ['discreteUniform', () => D.discreteUniform(2, 7)],
  ['categorical', () => D.categorical({ probs: [0.2, 0.5, 0.3] })],
  ['bernoulli', () => D.bernoulli({ probs: 0.3 })],
  ['zeroInflatedPoisson', () => D.zeroInflatedPoisson(3, 0.2)],
  ['normal (batch of three)', () => D.normal([0, 1, 2], [1, 2, 3])],
  ['gamma (batch of three)', () => D.gamma([1, 2, 3], 2)],
  ['poisson (batch of three)', () => D.poisson([1, 2, 3])],
]

// Event distributions: the last one or two axes of the argument are the event.
const events: readonly (readonly [string, () => D.Distribution, Record<string, TensorLike>])[] = [
  [
    'multivariateNormal',
    () =>
      D.multivariateNormal([0.5, -1], {
        covariance: [
          [1, 0.3],
          [0.3, 2],
        ],
      }),
    {
      point: tensor([0.2, 0.1]),
      rows: tensor([
        [0.2, 0.1],
        [1, -2],
        [3, 3],
      ]),
      nan: tensor([
        [0.2, 0.1],
        [Number.NaN, 1],
        [1, 2],
      ]),
      infinite: tensor([
        [0.2, 0.1],
        [Number.POSITIVE_INFINITY, 1],
        [1, 2],
      ]),
      cube: tensor([
        [
          [0.2, 0.1],
          [1, -2],
        ],
        [
          [0, 0],
          [3, 3],
        ],
        [
          [1, 1],
          [2, 2],
        ],
      ]),
      scalar: tensor(0.5),
      float32: tensor(
        [
          [0.2, 0.1],
          [1, -2],
        ],
        { dtype: 'float32' },
      ),
    },
  ],
  [
    'multivariateNormal (batch of three)',
    () =>
      D.multivariateNormal(
        [
          [0, 0],
          [1, 1],
          [2, 2],
        ],
        {
          covariance: [
            [1, 0],
            [0, 1],
          ],
        },
      ),
    {
      point: tensor([0.2, 0.1]),
      rows: tensor([[[0.2, 0.1]], [[1, -2]], [[3, 3]], [[0, 0]]]),
      nan: tensor([[Number.NaN, 0.1]]),
    },
  ],
  [
    'dirichlet',
    () => D.dirichlet([0.5, 3, 2]),
    {
      point: tensor([0.2, 0.3, 0.5]),
      rows: tensor([
        [0.2, 0.3, 0.5],
        [0.1, 0.1, 0.8],
      ]),
      outside: tensor([
        [0.5, 0.5, 0.5],
        [-0.1, 0.5, 0.6],
      ]),
      nan: tensor([
        [0.2, Number.NaN, 0.5],
        [0.1, 0.1, 0.8],
      ]),
    },
  ],
  [
    'multinomial',
    () => D.multinomial(5, [0.2, 0.3, 0.5]),
    {
      point: tensor([1, 2, 2]),
      rows: tensor([
        [1, 2, 2],
        [5, 0, 0],
        [0, 0, 5],
      ]),
      wrongTotal: tensor([1, 1, 1]),
      nan: tensor([
        [1, 2, 2],
        [Number.NaN, 0, 0],
      ]),
    },
  ],
  [
    'wishart',
    () =>
      D.wishart(4, {
        covariance: [
          [1, 0.2],
          [0.2, 2],
        ],
      }),
    {
      matrix: tensor([
        [2, 0.3],
        [0.3, 1],
      ]),
      stack: tensor([
        [
          [2, 0.3],
          [0.3, 1],
        ],
        [
          [1, 0],
          [0, 1],
        ],
      ]),
      nan: tensor([
        [
          [2, 0.3],
          [0.3, 1],
        ],
        [
          [1, Number.NaN],
          [0, 1],
        ],
      ]),
    },
  ],
]

// Parameters that differ in dtype from the argument, and arguments of other dtypes.
const dtypes: readonly (readonly [string, () => D.Distribution, Record<string, TensorLike>])[] = [
  ['poisson on int32', () => D.poisson(3), { int32: tensor([0, 1, 2, 5, 9], { dtype: 'int32' }) }],
  ['binomial on int32', () => D.binomial(20, 0.3), { int32: tensor([0, 1, 2, 5, 25], { dtype: 'int32' }) }],
  ['bernoulli on int32', () => D.bernoulli({ probs: 0.3 }), { int32: tensor([0, 1, 2], { dtype: 'int32' }) }],
  ['bernoulli on bool', () => D.bernoulli({ probs: 0.3 }), { bool: tensor([true, false, true]) }],
  ['normal on float32', () => D.normal(1, 2), { float32: tensor([-1, 0.5, 3, Number.NaN], { dtype: 'float32' }) }],
  [
    'normal of float32 parameters on float32',
    () => D.normal(tensor(1, { dtype: 'float32' }), tensor(2, { dtype: 'float32' })),
    { float32: tensor([-1, 0.5, 3], { dtype: 'float32' }), float64: tensor([-1, 0.5, 3]) },
  ],
  ['normal on int32', () => D.normal(1, 2), { int32: tensor([-1, 0, 3], { dtype: 'int32' }) }],
]

type Functions = Pick<D.Distribution, 'logProb' | 'cdf' | 'sf' | 'logCdf' | 'logSf' | 'ppf' | 'isf'>
const functionNames: readonly (keyof Functions)[] = ['logProb', 'cdf', 'sf', 'logCdf', 'logSf', 'ppf', 'isf']

// The guards as defineDistribution had them before the fast path: four operations around the family's expression
// (an infinity test and a selection, a NaN test and a selection), always. The reference for the specifications below.
function legacy(spec: DistributionSpec): Functions {
  const value = (x: TensorLike): Value => asTensor(x)
  const eventRank = (spec.eventShape ?? []).length
  const nanIn = (x: Value, rank: number): Value =>
    rank === 0
      ? isnan(x)
      : any(
          isnan(x),
          Array.from({ length: rank }, (_, i) => -1 - i),
        )
  const keep = (x: Value, out: Value, rank = eventRank): Value => where(nanIn(x, rank), Number.NaN, out)
  const limit = (x: Value, out: Value, atMinus: number, atPlus: number): Value =>
    eventRank === 0 ? where(isfinite(x), out, where(greater(x, 0), atPlus, atMinus)) : out
  const logProb = (x: Value): Value =>
    keep(x, eventRank === 0 ? where(isfinite(x), spec.logProb(x), Number.NEGATIVE_INFINITY) : spec.logProb(x))
  const cdf = (x: Value): Value => keep(x, limit(x, spec.cdf ? spec.cdf(x) : unavailable(spec.name, 'cdf'), 0, 1))
  const ppf = (q: Value): Value => keep(q, spec.ppf ? spec.ppf(q) : unavailable(spec.name, 'ppf'), 0)
  return {
    logProb: (x) => logProb(value(x)),
    cdf: (x) => cdf(value(x)),
    logCdf: (x) =>
      spec.logCdf
        ? keep(value(x), limit(value(x), spec.logCdf(value(x)), Number.NEGATIVE_INFINITY, 0))
        : log(cdf(value(x))),
    sf: (x) => (spec.sf ? keep(value(x), limit(value(x), spec.sf(value(x)), 1, 0)) : sub(1, cdf(value(x)))),
    logSf: (x) => {
      if (spec.logSf) return keep(value(x), limit(value(x), spec.logSf(value(x)), 0, Number.NEGATIVE_INFINITY))
      return spec.sf ? log(keep(value(x), limit(value(x), spec.sf(value(x)), 1, 0))) : log1p(neg(cdf(value(x))))
    },
    ppf: (q) => ppf(value(q)),
    isf: (q) => (spec.isf ? keep(value(q), spec.isf(value(q)), 0) : ppf(sub(1, value(q)))),
  }
}

type Kind = 'logistic' | 'batch' | 'constant' | 'event' | 'integer' | 'single' | 'bare'
const kinds: readonly Kind[] = ['logistic', 'batch', 'constant', 'event', 'integer', 'single', 'bare']

// Specifications of the shapes the wrapper has to meet. A logistic law in a location; the same in a batch of three; a
// result that does not depend on the argument (so narrower than it); an event of two coordinates; results of an integer
// dtype; float32 parameters; and a law with a density and a distribution function only.
function specOf(kind: Kind, loc: Value): DistributionSpec {
  const z = (x: Value): Value => sub(x, loc)
  const base = {
    name: kind,
    params: { loc },
    support: { kind: 'real' } as const,
    batchShape: kind === 'batch' ? [3] : [],
    mean: () => loc,
    variance: () => loc,
    mode: () => loc,
    entropy: () => loc,
  }
  const logProb = (x: Value): Value => sub(neg(z(x)), mul(2, log1p(exp(neg(z(x))))))
  const cdf = (x: Value): Value => div(1, add(1, exp(neg(z(x)))))
  const odds = (q: Value): Value => log(div(q, sub(1, q)))
  const logistic = {
    ...base,
    logProb,
    cdf,
    sf: (x: Value): Value => div(1, add(1, exp(z(x)))),
    logCdf: (x: Value): Value => neg(log1p(exp(neg(z(x))))),
    logSf: (x: Value): Value => neg(log1p(exp(z(x)))),
    ppf: (q: Value): Value => add(loc, odds(q)),
    isf: (q: Value): Value => sub(loc, odds(q)),
  }
  switch (kind) {
    case 'constant': {
      const c = (): Value => tensor(-1.5)
      return { ...base, logProb: c, cdf: c, sf: c, logCdf: c, logSf: c, ppf: c, isf: c }
    }
    case 'event':
      return {
        ...base,
        eventShape: [2],
        logProb: (x) => sum(neg(square(z(x))), -1),
        cdf: (x) => exp(sum(neg(square(z(x))), -1)),
        ppf: (q) => mul(q, 2),
      }
    case 'integer': {
      const i = (x: Value): Value => cast(x, 'int32')
      return { ...base, logProb: i, cdf: i, sf: i, logCdf: i, logSf: i, ppf: i, isf: i }
    }
    case 'bare':
      return { ...base, logProb, cdf }
    default:
      return logistic
  }
}

function locFor(kind: Kind): Value {
  if (kind === 'batch') return tensor([0, 0.5, 1])
  if (kind === 'event') return tensor([0.2, -0.3])
  if (kind === 'single') return tensor(0.5, { dtype: 'float32' })
  return tensor(0.5)
}

const argumentsByName: Record<string, () => TensorLike> = {
  scalar: () => tensor(0.3),
  vector: () => tensor([-1, 0.2, 2]),
  column: () => tensor([[0.1], [0.5], [1], [-2]]),
  matrix: () => reshape(tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), [2, 3]),
  pair: () => tensor([0.3, 0.7]),
  rows: () =>
    tensor([
      [0.1, 0.2],
      [Number.NaN, 1],
      [3, 4],
    ]),
  withNaN: () => tensor([0.1, Number.NaN, 2]),
  infinite: () => tensor([0.1, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]),
  both: () => tensor([Number.NaN, Number.POSITIVE_INFINITY, 1]),
  empty: () => tensor([]),
  float32: () => tensor([-1, 0.2, 2], { dtype: 'float32' }),
  int32: () => tensor([0, 1, 2], { dtype: 'int32' }),
  bool: () => tensor([true, false, true]),
  nested: () => [0.1, 0.2, 0.3],
  typed: () => Float64Array.of(0.1, 0.2, 0.3),
}

function bitsOf(x: number): string {
  view.setFloat64(0, x)
  return `${view.getUint32(0).toString(16)}:${view.getUint32(4).toString(16)}`
}

// What a call returned: dtype, shape and the bits of every entry (so a changed sign of zero or NaN counts), or its error.
function snapshot(call: () => Value | readonly Value[]): string {
  try {
    const out = call()
    return (Array.isArray(out) ? out : [out as Value])
      .map((v) => `${(v as Tensor).dtype}[${(v as Tensor).shape.join(',')}]${toFlat(v).map(bitsOf).join(' ')}`)
      .join(' | ')
  } catch (error) {
    return `throws ${(error as { code?: string }).code}: ${(error as Error).message}`
  }
}

type Which = 'now' | 'before'

function build(which: Which, kind: Kind, loc: Value): Functions {
  const spec = specOf(kind, loc)
  return which === 'now' ? defineDistribution(spec) : legacy(spec)
}

// The ways a distribution function is differentiated: in the parameters, in the argument, forward and under vmap.
const routes: Record<string, (which: Which, kind: Kind, name: keyof Functions, x: Value) => Value | readonly Value[]> =
  {
    'gradient in the location': (which, kind, name, x) =>
      grad((p: Value[]) => sum(build(which, kind, p[0] as Value)[name](x)))([locFor(kind)]),
    'gradient in the argument': (which, kind, name, x) =>
      grad((p: Value[]) => sum(build(which, kind, locFor(kind))[name](p[0] as Value)))([x]),
    'tangent in the location': (which, kind, name, x) => {
      const loc = locFor(kind)
      const r = jvp((p: Value[]) => build(which, kind, p[0] as Value)[name](x), [loc], [ones(loc.shape)])
      return [r.out, r.tangent]
    },
    'batched over the location': (which, kind, name, x) =>
      vmap((m: Value) => build(which, kind, m)[name](x))(tensor([0, 0.5, 1])),
  }

const callOf = (d: D.Distribution, method: Method, x: TensorLike): Tensor => d[method](x) as Tensor
const nan = Number.NaN
// The value of a call, or nothing where the family does not have the function (which it says in its error).
function available<T>(call: () => T): T | undefined {
  try {
    return call()
  } catch (error) {
    if (/not available|unavailable|does not|no /i.test((error as Error).message)) return undefined
    throw error
  }
}
const inf = Number.POSITIVE_INFINITY

describe("the guards around a family's expression", () => {
  const single = families.filter(([name]) => !name.includes('batch'))

  it.each(single)(
    '%s: the shape of the argument is kept, a NaN stays a NaN and an infinity is outside the support',
    (_name, make) => {
      const d = make()
      const x = tensor(special)
      const at = (i: number): boolean => Number.isNaN(special[i] as number)
      for (const method of xMethods) {
        const r = available(() => callOf(d, method, x))
        if (r === undefined) continue
        expect(r.shape).toEqual([special.length])
        const out = toFlat(r)
        for (const [i, v] of special.entries()) {
          if (at(i)) expect(out[i], method).toBeNaN()
          else if (!Number.isFinite(v) && method === 'logProb') expect(out[i], method).toBe(Number.NEGATIVE_INFINITY)
          else if (!Number.isFinite(v) && method === 'prob') expect(out[i], method).toBe(0)
          else if (!Number.isFinite(v) && method === 'cdf') expect(out[i], method).toBe(v > 0 ? 1 : 0)
          else if (!Number.isFinite(v) && method === 'sf') expect(out[i], method).toBe(v > 0 ? 0 : 1)
        }
      }
    },
  )

  it.each(single)(
    '%s: a tensor, a matrix, a nested array and a typed array give the numbers of the vector, element by element',
    (_name, make) => {
      const d = make()
      const values = finite.slice(0, 6)
      const forms: Record<string, TensorLike> = {
        vector: tensor(values),
        matrix: reshape(tensor(values), [2, 3]),
        nested: [...values],
        typed: Float64Array.from(values),
      }
      for (const method of ['logProb', 'cdf'] as const) {
        const want = toFlat(callOf(d, method, forms['vector'] as TensorLike))
        for (const [label, form] of Object.entries(forms)) {
          const got = toFlat(callOf(d, method, form))
          expect(got.length, `${method} ${label}`).toBe(want.length)
          for (const [i, w] of want.entries()) {
            if (Number.isNaN(w)) expect(got[i]).toBeNaN()
            else expect(got[i] as number, `${method} ${label} ${i}`).toBeCloseTo(w, 12)
          }
        }
        // And one element at a time as a scalar.
        for (const [i, v] of values.entries()) {
          const w = toFlat(callOf(d, method, tensor(v)))[0] as number
          const g = want[i] as number
          if (Number.isNaN(w)) expect(g).toBeNaN()
          else expect(g).toBeCloseTo(w, 12)
        }
      }
    },
  )

  it.each(single)(
    '%s: the distribution function and the survival function add to one, and the logarithms are theirs',
    (_name, make) => {
      const d = make()
      const x = tensor(finite)
      const cdf = available(() => toFlat(callOf(d, 'cdf', x)))
      const sf = available(() => toFlat(callOf(d, 'sf', x)))
      const logCdf = available(() => toFlat(callOf(d, 'logCdf', x)))
      const logSf = available(() => toFlat(callOf(d, 'logSf', x)))
      if (cdf === undefined || sf === undefined || logCdf === undefined || logSf === undefined) return
      for (const [i, c] of cdf.entries()) {
        expect(c + (sf[i] as number)).toBeCloseTo(1, 9)
        if (c > 1e-300) expect(Math.exp(logCdf[i] as number)).toBeCloseTo(c, 9)
        if ((sf[i] as number) > 1e-300) expect(Math.exp(logSf[i] as number)).toBeCloseTo(sf[i] as number, 9)
      }
    },
  )

  it.each(single)(
    '%s: the quantile function is increasing on [0, 1], NaN stays NaN, and the survival quantile mirrors it',
    (_name, make) => {
      const d = make()
      const q = available(() => toFlat(callOf(d, 'ppf', tensor(specialProbs))))
      if (q === undefined) return
      const increasing = q.slice(0, probs.length)
      for (let i = 1; i < increasing.length; i++)
        expect(increasing[i] as number).toBeGreaterThanOrEqual((increasing[i - 1] as number) - 1e-9)
      expect(q[probs.length]).toBeNaN()
      const middle = [0.1, 0.3, 0.5, 0.9]
      const isf = available(() => toFlat(callOf(d, 'isf', tensor(middle))))
      const mirrored = toFlat(callOf(d, 'ppf', tensor(middle.map((p) => 1 - p))))
      for (const [i, v] of (isf ?? []).entries()) {
        if (Number.isNaN(v)) expect(mirrored[i]).toBeNaN()
        else expect(v).toBeCloseTo(mirrored[i] as number, 9)
      }
    },
  )

  it.each(events)(
    '%s: one value for each event, a NaN in an event makes that value NaN and no other',
    (name, make, args) => {
      const d = make()
      const eventRank = name === 'wishart' ? 2 : 1
      const batched = name.includes('batch')
      for (const [label, a] of Object.entries(args)) {
        const x = a as Tensor
        let lp: Tensor
        try {
          lp = callOf(d, 'logProb', x)
        } catch (error) {
          // An argument that is not an event of the family, or that the family's own routine refuses, is refused with the library's error.
          expect((error as Error).name, label).toBe('OmaiError')
          continue
        }
        if (batched) continue
        expect(lp.shape, label).toEqual(x.shape.slice(0, Math.max(0, x.shape.length - eventRank)))
        const flat = toFlat(x)
        const out = toFlat(lp)
        const per = flat.length / out.length
        for (const [i, v] of out.entries()) {
          if (flat.slice(i * per, (i + 1) * per).some((e) => Number.isNaN(e))) expect(v, label).toBeNaN()
          else if (!['infinite', 'outside', 'wrongTotal'].includes(label)) expect(Number.isNaN(v), label).toBe(false)
        }
      }
    },
  )

  it.each(dtypes)('%s: floating results of the shape of the argument, NaN stays NaN', (_name, make, args) => {
    const d = make()
    for (const [label, a] of Object.entries(args)) {
      const x = a as Tensor
      for (const method of ['logProb', 'cdf'] as const) {
        const r = callOf(d, method, x)
        expect(r.shape, `${method} ${label}`).toEqual(x.shape)
        expect(['float32', 'float64'], `${method} ${label}`).toContain(r.dtype)
        const xs = toFlat(x)
        for (const [i, v] of toFlat(r).entries()) if (Number.isNaN(xs[i] as number)) expect(v).toBeNaN()
      }
    }
  })

  it('refuses invalid parameters where the distribution is made', () => {
    expect(() => D.normal(0, -1)).toThrow()
    expect(() => D.gamma(-1, 1)).toThrow()
    expect(() => D.beta(0, 1)).toThrow()
    expect(() => D.poisson(-1)).toThrow()
    expect(() => D.studentT(0, 0, 1)).toThrow()
    expect(() => D.uniform(2, 1)).toThrow()
    expect(() => D.binomial(5, 2)).toThrow()
    expect(() =>
      D.multivariateNormal([0, 0], {
        covariance: [
          [1, 2],
          [0, 1],
        ],
      }),
    ).toThrow()
  })

  it('the gradients of the normal and gamma densities and the normal distribution function are their closed forms', () => {
    const data: Record<string, readonly number[]> = {
      finite: finite.slice(2),
      withNaN: [0.5, nan, 1],
      withInfinity: [0.5, inf, 1],
    }
    for (const [label, values] of Object.entries(data)) {
      const x = tensor(values)
      const keep = values.map((v) => Number.isFinite(v))
      // In the parameters: d/dmu = sum (x - mu) / s^2 and d/dlog s = sum ((x - mu)^2 / s^2 - 1), over the finite entries.
      const logPdf = (p: Value[]): Value => sum(D.normal(p[0] as Value, exp(p[1] as Value)).logProb(x))
      const mu = 0.3
      const logS = -0.2
      const s = Math.exp(logS)
      const [gMu, gLogS] = grad(logPdf)([tensor(mu), tensor(logS)]) as Value[]
      if (label === 'finite') {
        const fin = values
        expect(toFlat(gMu as Tensor)[0] as number).toBeCloseTo(
          fin.reduce((a, v) => a + (v - mu) / s ** 2, 0),
          10,
        )
        expect(toFlat(gLogS as Tensor)[0] as number).toBeCloseTo(
          fin.reduce((a, v) => a + ((v - mu) / s) ** 2 - 1, 0),
          10,
        )
      } else {
        // A NaN or an infinity in the data makes the summed density NaN or minus infinity; its gradient is not a number to rely on.
        expect(toFlat(logPdf([tensor(mu), tensor(logS)]) as Tensor)[0]).not.toBeGreaterThan(0)
      }
      // In the argument: the derivative of the distribution function is the density, of the gamma log density (a - 1) / x - rate.
      const positive = values.map((v) => (Number.isFinite(v) ? Math.abs(v) + 0.1 : v))
      const gCdf = toFlat(grad((xs: Value[]) => sum(D.normal(1, 2).cdf(xs[0] as Value)))([tensor(values)])[0] as Tensor)
      const gGamma = toFlat(
        grad((xs: Value[]) => sum(D.gamma(2, 1.5).logProb(xs[0] as Value)))([tensor(positive)])[0] as Tensor,
      )
      for (const [i, v] of values.entries()) {
        if (!keep[i]) continue
        const pdf = Math.exp(-0.5 * ((v - 1) / 2) ** 2) / (2 * Math.sqrt(2 * Math.PI))
        expect(gCdf[i] as number, `${label} cdf ${i}`).toBeCloseTo(pdf, 10)
        expect(gGamma[i] as number, `${label} gamma ${i}`).toBeCloseTo(1 / (positive[i] as number) - 1.5, 9)
      }
      // The tangent of the sum of log densities is its gradient dotted with the direction, and vmap is the loop.
      const r = jvp(logPdf, [tensor(mu), tensor(logS)], [tensor(1), tensor(0.5)])
      if (label === 'finite') {
        expect(toFlat(r.tangent as Tensor)[0] as number).toBeCloseTo(
          (toFlat(gMu as Tensor)[0] as number) + 0.5 * (toFlat(gLogS as Tensor)[0] as number),
          10,
        )
      }
      const ms = [0, 0.5, 1]
      const batched = toFlat(vmap((m: Value) => D.normal(m, 1.5).logProb(x))(tensor(ms)) as Tensor)
      for (const [b, m] of ms.entries())
        for (const [i, v] of values.entries()) {
          const want = toFlat(D.normal(m, 1.5).logProb(tensor(v)))[0] as number
          const got = batched[b * values.length + i] as number
          if (Number.isNaN(want)) expect(got).toBeNaN()
          else expect(got).toBeCloseTo(want, 10)
        }
    }
  })

  it('agree bit for bit with the always-on guards on every argument, shape, dtype and event', () => {
    for (const kind of kinds) {
      const spec = specOf(kind, locFor(kind))
      const now = defineDistribution(spec)
      const before = legacy(spec)
      for (const name of functionNames) {
        for (const [label, make] of Object.entries(argumentsByName)) {
          const x = make()
          expect(
            snapshot(() => now[name](x)),
            `${kind}.${name}(${label})`,
          ).toBe(snapshot(() => before[name](x)))
        }
      }
    }
  })

  it('hands back the result of the family itself when the argument is concrete and finite, and guards it otherwise', () => {
    const result = tensor([1, 2, 3])
    const spec: DistributionSpec = {
      name: 'fixed',
      params: {},
      support: { kind: 'real' },
      batchShape: [],
      logProb: () => result,
      cdf: () => result,
      ppf: () => result,
      mean: () => result,
      variance: () => result,
      mode: () => result,
      entropy: () => result,
    }
    const d = defineDistribution(spec)
    const finite = tensor([0.1, 0.2, 0.3])
    expect([d.logProb(finite), d.cdf(finite), d.sf(finite), d.logCdf(finite), d.logSf(finite)]).toEqual([
      result,
      result,
      sub(1, result),
      log(result),
      log1p(neg(result)),
    ])
    expect(d.logProb(finite)).toBe(result)
    expect(d.cdf(finite)).toBe(result)
    expect(d.ppf(finite)).toBe(result)
    expect(d.logProb(tensor([0.1, Number.NaN, 0.3]))).not.toBe(result)
    expect(d.logProb(tensor([0.1, Number.POSITIVE_INFINITY, 0.3]))).not.toBe(result)
    expect(d.ppf(tensor([0.1, Number.NaN, 0.3]))).not.toBe(result)
    // A quantile function is only guarded against NaN, but an infinite argument is rare enough to take the slow road too.
    expect(d.ppf(tensor([0.1, Number.POSITIVE_INFINITY, 0.3]))).not.toBe(result)
  })

  it('give the same values and the same gradients when the parameters or the argument are traced', () => {
    const data = {
      finite: tensor([-1, 0.2, 2]),
      withNaN: tensor([0.1, Number.NaN, 2]),
      infinite: tensor([0.1, Number.POSITIVE_INFINITY, 1]),
    }
    for (const kind of ['logistic', 'batch'] as const) {
      for (const name of functionNames) {
        for (const [label, x] of Object.entries(data)) {
          for (const [route, run] of Object.entries(routes)) {
            if (route === 'batched over the location' && kind !== 'logistic') continue
            expect(
              snapshot(() => run('now', kind, name, x)),
              `${kind}.${name} on ${label}, ${route}`,
            ).toBe(snapshot(() => run('before', kind, name, x)))
          }
        }
      }
    }
  })
})
