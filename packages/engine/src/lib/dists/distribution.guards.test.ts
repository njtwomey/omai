// Pins the values every distribution function gave before the guards around it learned to step aside for a finite concrete
// argument (the answers of about fifty groups of families, argument kinds and transformations, one hash each), and checks the
// shared wrapper against a copy of its previous guards on specifications built for the edges: a result that is not as
// wide as the argument, other dtypes, event shapes, traced arguments and parameters. A pin that moves is a change of
// results: retake it only on evidence (the values below were taken from the wrapper with the guards always on).
import { describe, expect, it } from 'vitest'
import { bitExact } from '../../testing/pins.ts'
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

// FNV-1a over a stream of words: how an outcome (a tensor's dtype, shape and bits, or an error) is folded into one pin.
function fold(state: { h: number }, word: number): void {
  state.h = Math.imul(state.h ^ (word >>> 0), 16777619) >>> 0
}

function foldText(state: { h: number }, text: string): void {
  for (let i = 0; i < text.length; i++) fold(state, text.charCodeAt(i))
  fold(state, 0)
}

const view = new DataView(new ArrayBuffer(8))

function foldValue(state: { h: number }, v: Value): void {
  const t = v as Tensor
  foldText(state, `${t.dtype}[${t.shape.join(',')}]`)
  for (const x of toFlat(t)) {
    view.setFloat64(0, x)
    fold(state, view.getUint32(0))
    fold(state, view.getUint32(4))
  }
}

function outcome(...calls: (() => Value | readonly Value[])[]): string {
  const state = { h: 2166136261 }
  for (const call of calls) {
    try {
      const out = call()
      for (const v of Array.isArray(out) ? out : [out as Value]) foldValue(state, v)
    } catch (error) {
      foldText(state, `throws ${(error as { code?: string }).code} ${(error as Error).message}`)
    }
    fold(state, 4294967295)
  }
  return state.h.toString(16).padStart(8, '0')
}

const finite = [-3, -1, -0.5, 0, 0.25, 0.5, 1, 2, 3, 7, 20]
const special = [...finite, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]
// Probabilities for the quantile functions: some families search for a root and take long over an argument outside [0, 1].
const probs = [0, 0.001, 0.3, 0.5, 0.9, 1]
const specialProbs = [...probs, Number.NaN]

// The same numbers as a finite vector, a vector with NaN and infinities, a matrix, a scalar and a nested array.
function argumentsFrom(values: readonly number[], withSpecials: readonly number[]): Record<string, TensorLike> {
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

const allMethods: readonly Method[] = [...xMethods, ...qMethods]

// One pin per method: the outcomes of every argument folded together.
function pinsOf(d: D.Distribution, xs: Record<string, TensorLike>, qs: Record<string, TensorLike>): string[] {
  return allMethods.map((method) => {
    const args = qMethods.includes(method) ? qs : xs
    return outcome(...Object.values(args).map((a) => () => d[method](a)))
  })
}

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

function allPins(): Record<string, string[]> {
  const pins: Record<string, string[]> = {}
  for (const [name, make] of families) {
    pins[name] = pinsOf(make(), argumentsFrom(finite, special), argumentsFrom(probs, specialProbs))
  }
  for (const [name, make, args] of events) {
    const d = make()
    pins[name] = (['logProb', 'prob', 'cdf'] as const).map((method) =>
      outcome(...Object.values(args).map((x) => () => d[method](x))),
    )
  }
  for (const [name, make, args] of dtypes) {
    pins[name] = pinsOf(make(), args, {
      int32: tensor([0, 1], { dtype: 'int32' }),
      float64: tensor([0.1, 0.5, 1, Number.NaN]),
    })
  }
  // The messages of invalid parameters (they are checked where the distribution is made, not in the wrapper).
  const invalid: readonly (() => unknown)[] = [
    () => D.normal(0, -1),
    () => D.gamma(-1, 1),
    () => D.beta(0, 1),
    () => D.poisson(-1),
    () => D.studentT(0, 0, 1),
    () => D.uniform(2, 1),
    () => D.binomial(5, 2),
    () =>
      D.multivariateNormal([0, 0], {
        covariance: [
          [1, 2],
          [0, 1],
        ],
      }),
  ]
  pins['invalid parameters'] = invalid.map((make) => outcome(() => make() as Value))
  // A value and its gradient with respect to the parameters (the argument concrete) and to the argument (the parameters concrete).
  const data: Record<string, readonly number[]> = {
    finite: finite.slice(2),
    withNaN: [0.5, Number.NaN, 1],
    withInfinity: [0.5, Number.POSITIVE_INFINITY, 1],
  }
  for (const [label, values] of Object.entries(data)) {
    const x = tensor(values)
    const logPdf = (p: Value[]): Value => sum(D.normal(p[0] as Value, exp(p[1] as Value)).logProb(x))
    const gammaAt = (xs: Value[]): Value => sum(D.gamma(2, 1.5).logProb(xs[0] as Value))
    const cdfAt = (xs: Value[]): Value => sum(D.normal(1, 2).cdf(xs[0] as Value))
    const positive = values.map((v) => (Number.isFinite(v) ? Math.abs(v) + 0.1 : v))
    pins[`gradients, argument ${label}`] = [
      outcome(() => grad(logPdf)([tensor(0.3), tensor(-0.2)])),
      outcome(() => grad(gammaAt)([tensor(positive)])),
      outcome(() => grad(cdfAt)([tensor(values)])),
      outcome(() => {
        const r = jvp(logPdf, [tensor(0.3), tensor(-0.2)], [tensor(1), tensor(0.5)])
        return [r.out, r.tangent]
      }),
      outcome(() => vmap((m: Value) => D.normal(m, 1.5).logProb(x))(tensor([0, 0.5, 1]))),
    ]
  }
  return pins
}

// Taken from the wrapper with the guards always on, before the fast path for a finite concrete argument.
const PINNED: Record<string, readonly string[]> = {
  normal: ['ee0cc347', '90cf356a', '3f7d5229', '9e77341f', 'cf21a7d5', 'fd95c44a', 'c696770a', 'c6559697'],
  halfNormal: ['940928f9', 'd472278f', 'cfafef8d', '1313be3b', 'd4b81395', 'c788c18d', '75588a60', 'ef0bc179'],
  logNormal: ['f5400c86', '2a598e40', 'f56e69fa', 'bf66cc50', '4d8e8d82', '6c6bc048', '63d510e1', 'a02c7bfc'],
  truncatedNormal: ['b60aabf9', '5fc67dde', '4b9b455a', 'a7c92af1', '137e88fd', '8e51dc38', '4e8b560d', '1c200eb7'],
  skewNormal: ['5d6d46bf', '9c49b6d4', 'd8143d26', '4daf362e', 'e76aaf5f', '7d96b910', '12da4eac', 'e448ac6d'],
  uniform: ['84068add', '589ae42f', '11a6e42f', '2560e42f', '021ec383', 'e15be661', '1aae6a15', '65c76fb9'],
  beta: ['7042763a', 'c0397d6c', 'd61515b8', '21a3fcbf', '01f9e4e3', 'a2a6f8ca', 'bac41c9f', 'fb1965d0'],
  kumaraswamy: ['dc8ce0e4', 'a7378c2f', '4e275c2f', '1443822f', '5a4ff926', '8b178f2a', 'b18c9835', 'eece973e'],
  logitNormal: ['89ee18e7', '04c73672', '97103ac4', 'd82d2517', '9b98d4ce', 'fa5ef3f4', '75f1b4cc', '494e9b91'],
  triangular: ['d9f992b1', '3fa75ac2', '608fe11b', '9f13b70b', '5bcf5fed', '91430373', 'ed56bdc3', '2f33daac'],
  studentT: ['81042188', 'a8117166', 'cc8d8010', '700de422', '2032ee7f', '43e4f58e', 'f9def5a2', 'f9def5a2'],
  cauchy: ['ad9fa387', '085628a2', '6ab0d118', '19ee392f', '66c5758b', '82d298e6', '6d58b041', '6d58b041'],
  halfCauchy: ['c8458bb6', '79653d28', '2fb4f3a1', '660fa543', '4e22c6c3', 'b2bb8ee7', '22f068eb', '429305cf'],
  laplace: ['2547b74d', 'a44c2220', '10cf6f85', '4f2ea044', '1949c56d', '5dddd7ec', '91c62ff3', '91c62ff3'],
  logistic: ['1edf17a6', '5757c538', '565bf3ff', 'a0e297c9', '5863b0d1', '1b955bfe', 'f6e6e234', 'f6e6e234'],
  pareto: ['a4ff54b7', '2daaaa8f', '587f77d7', '249d08df', '5230c813', 'd4b3f99b', '57bb8c2f', 'b7bea057'],
  gamma: ['d02e4d71', '57467527', 'a3867433', '40747d15', '4b3292ca', '671e63e1', 'e396d6d7', '0e585a51'],
  exponential: ['0ff3ddf7', 'b7dd519d', '706bd0b5', '34cfc0dd', 'cf77fe0a', 'e45ae42f', '2a32c437', '07764b90'],
  inverseGamma: ['574aaff9', 'af8a21e0', '5d1a3c9f', '30a4b87a', 'c55c48c9', 'ed1c1ba0', '535de5fb', '83923aa0'],
  chi2: ['04979d6f', '7e294768', '6bc23bf6', '1deec0e7', '2eab7b18', 'a26f1261', '76ac1347', '6375637d'],
  weibull: ['62076e40', '4975f93b', 'a11ad3f3', 'fb1c555d', 'cc4e49b4', '7b6653ee', 'e290d832', '657b8722'],
  fDistribution: ['abe64377', '44e05df3', 'cf6c5bec', '8a24dfcd', 'c3e4f1a0', '7c7cf1bf', 'a86accba', '9952b9b0'],
  gumbel: ['c3207e4e', 'c60cfc1c', '01f8f366', 'f82e40a1', '594c9239', '310112ff', 'cb5ff33e', '70641dc2'],
  generalisedExtremeValue: [
    '0c9f7814',
    '00bb9cc8',
    '9bf0f29e',
    'ac89f0c7',
    '4f41b5ff',
    'fad8d25a',
    'cab3cee3',
    'ce9ae1e9',
  ],
  vonMises: ['981142ca', 'b8a38796', '0da217c7', 'dd03e7d6', '5f15e976', '77f3fe94', '2fe97f35', '4adeb969'],
  poisson: ['b209e2d7', 'afa10626', '14bb16e7', '282ad920', '63bc9e8c', 'c08d79ab', 'ed087c33', 'f1b07c33'],
  binomial: ['e1ac25ae', '9e2f6240', '6efd2928', '39206cba', '0caeb110', '62d45090', 'b3c67c33', '79ce7c33'],
  geometric: ['593352ef', '745af383', '5641f8b3', '030eaafb', '911a077f', '8ec8130f', 'bdae7c33', '62a57c33'],
  negativeBinomial: ['5b81ebd0', '31e05f05', 'f5ade536', '3ad020ef', '46a7cc61', 'f6df58b5', '5d2a7c33', '27b77c33'],
  betaBinomial: ['402b7d57', '8e251c6e', '26d9b11a', '84783f14', 'dbd9ea4f', 'c057fe9b', 'b3fc7c33', '17147c33'],
  discreteUniform: ['2ba848bf', '3bbe068b', '922f9117', '0ee5e417', '56b09d8b', '582c4397', 'c1c47c33', 'c0ac7c33'],
  categorical: ['82e72144', 'f98ec2f6', '940f4be2', '296ab823', '0d63d564', '15bd566d', 'e92c7c33', '548c7c33'],
  bernoulli: ['c8917b16', 'c9997c3b', 'a86db1d8', '7e1f6579', 'af95bb6b', 'f21fb6f8', 'b15c7c33', 'cbdc7c33'],
  zeroInflatedPoisson: ['52a13027', '4aad26fb', '26f19bce', '4624a9db', '9697d158', 'f436d304', '09607c33', '73e27c33'],
  'normal (batch of three)': [
    'a8b6a65e',
    '92b3764b',
    'df63026b',
    '4da05a69',
    '2b93e147',
    'a8c77095',
    '1254896c',
    '1640cda6',
  ],
  'gamma (batch of three)': [
    '8978f865',
    '47d4f276',
    '5a1d2c2c',
    '60a20e9c',
    '146b04a9',
    '5ea65073',
    '6b5056c9',
    '1c160bb4',
  ],
  'poisson (batch of three)': [
    'a8c81f8c',
    '98752a96',
    '874722f5',
    '4a564d69',
    'ae593c3f',
    'a5585cf0',
    'dfab1040',
    'c0631040',
  ],
  multivariateNormal: ['95f9e60c', '6c9d2604', '36236e45'],
  'multivariateNormal (batch of three)': ['78127d02', 'fbbebc68', '40796c45'],
  dirichlet: ['996992fb', 'a7bc9127', 'f27f9ee5'],
  multinomial: ['d91778cb', 'f1292851', '733d37d5'],
  wishart: ['b05f8e97', '7b33a775', '4fbcbff9'],
  'poisson on int32': ['c9deb9a8', '4f00a865', 'c20bbe0d', '5d12abf1', 'c24888d3', 'b6fe1d2a', '0c19545f', '5165545f'],
  'binomial on int32': ['f40342c5', '11fecec5', '4564839f', '4ee0ad00', 'f7342d0a', 'f82f0276', '3441545f', '27b3545f'],
  'bernoulli on int32': [
    'ef27628f',
    'ed9576e6',
    'c5b56578',
    'dd6fc8db',
    '74ed1221',
    'd0a446d4',
    'e0e1545f',
    '6811545f',
  ],
  'bernoulli on bool': ['4c3cfa0e', 'c90284d9', 'a90cd280', 'e76e7b6b', 'd5aa37c1', 'dd956afc', 'e0e1545f', '6811545f'],
  'normal on float32': ['695aefa2', '3265d5fb', '445840ef', 'b00563d8', '9c15cd53', 'c2a5147e', '3a6175ab', '40f9d22d'],
  'normal of float32 parameters on float32': [
    'c5d326fa',
    '23760fc5',
    'c02eff04',
    'f55d17c0',
    '77de83cf',
    'b827194a',
    '3a6175ab',
    '40f9d22d',
  ],
  'normal on int32': ['2af8ac6d', 'a81f9d5a', 'ebe4d4a2', '452b820d', '2a5db251', '14cb17a4', '3a6175ab', '40f9d22d'],
  'invalid parameters': [
    '65c4fda1',
    'e3b21c72',
    'fcaba8c7',
    '1112226a',
    'd6fb1a6f',
    '4c3c9f85',
    'a904c1bf',
    '89ed3f48',
  ],
  'gradients, argument finite': ['361b5dec', 'bcd34b31', '0e022c01', '4440fe83', '2a3e2ec3'],
  'gradients, argument withNaN': ['7862b71e', '92561be9', 'cbab80b7', '5c877942', '796271cf'],
  'gradients, argument withInfinity': ['7862b71e', '92561be9', 'eef380b7', '665f7942', '262a71cf'],
}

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

describe.skipIf(!bitExact)("the guards around a family's expression", () => {
  it('give the values every family gave before (pinned)', () => {
    expect(allPins()).toEqual(PINNED)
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
