/**
 * The fits of the penalised IRLS and of the outer iteration, pinned to the values the code gave before the Gram product,
 * the influence diagonal and the penalty determinant were cached: coefficients, effective degrees of freedom, smoothing
 * parameters, deviances and the criterion at every step, on eight small models (Gaussian, binomial and Poisson, one and
 * two penalties per term, REML and GCV). The coefficients and smoothing parameters were bit for bit the same; the
 * criterion moves in the last bits (the log determinant of the penalty no longer comes from an eigendecomposition per
 * evaluation), which is why the comparison is to 1e-10.
 *
 * The outer-iteration entries 'outer-gaussian' and 'outer-tensor' were retaken once, when the sums of the tensor library took
 * numpy's pairwise order (tensor review TB-22). The step count is the same. The criterion of the first steps moved by up to
 * 2.3e-9 relative (the Newton steps of the first iterations start from a far point of a nearly flat criterion), the last two
 * by 1e-16; the smoothing parameters, effective degrees of freedom, deviances and scale by up to 1.2e-11, the coefficients of
 * the tensor fit by up to 1.5e-10 (the iteration stops on a gradient tolerance, so its end point is only that determined).
 */

import { describe, expect, it } from 'vitest'
import { binomial, poisson } from '../dists/families/index.ts'
import { iterate } from '../trace/index.ts'
import {
  fitGam,
  fitGamOuter,
  GAM_DEFAULTS,
  type GamHyper,
  type GamState,
  gamAlgorithm,
  gamOuterAlgorithm,
  gamProblem,
  gram,
  s,
  selectLogLambda,
  te,
} from './index.ts'

const frac = (v: number): number => v - Math.floor(v)
/** A deterministic pseudo-random number in [0, 1) for row i and column j. */
const u = (i: number, j: number): number => frac(Math.sin(i * 12.9898 + j * 78.233 + 1.7) * 43758.5453)

function sample(n: number, kind: 'gauss' | 'logit' | 'pois'): { x: number[][]; y: number[] } {
  const x = Array.from({ length: n }, (_, i) => [u(i, 0), u(i, 1)])
  const y = x.map((r, i) => {
    const f = Math.sin(2 * Math.PI * (r[0] ?? 0)) + 3 * ((r[1] ?? 0) - 0.5) ** 2
    if (kind === 'gauss') return f + 0.4 * (u(i, 9) - 0.5)
    if (kind === 'pois') return Math.floor(Math.exp(0.5 * f) * 2 * u(i, 8))
    return u(i, 9) < 1 / (1 + Math.exp(-1.5 * f)) ? 1 : 0
  })
  return { x, y }
}

const two = [s(0, { k: 8 }), s(1, { k: 8 })]
const tensor = [te([0, 1], { k: [5, 5] })]

interface Pinned {
  readonly steps: number
  readonly criteria: readonly number[]
  readonly logLambda: readonly number[]
  readonly edf: number
  readonly edfTerms: readonly number[]
  readonly deviance: number
  readonly penalisedDeviance: number
  readonly scale: number
  readonly beta: readonly number[]
}

const PINS: Record<string, Pinned> = {
  gaussian: {
    steps: 2,
    criteria: [-117.47449889320922, -117.47449889320922],
    logLambda: [-9.217017571784123, -6.45316114814173],
    edf: 13.381622705998065,
    edfTerms: [6.832764045785938, 5.548858660212127],
    deviance: 2.5227221886996882,
    penalisedDeviance: 2.663061604419338,
    scale: 0.013518080187383402,
    beta: [
      0.27137522726121804, 0.7286170328033127, 0.9473950930363088, 0.5977496799474049, -0.3922189549887816,
      -1.0460338947108467, -0.9014695028090922, -0.08436979466256413, -0.037696190312934856, -0.31754836679646803,
      -0.3537035014952326, -0.3348036101967227, -0.2891015915973711, -0.04134188198817321, 0.44724391757225895,
    ],
  },
  'gaussian-gcv': {
    steps: 2,
    criteria: [0.01440900412565542, 0.01440900412565542],
    logLambda: [-7.406540232270093, -5.577348966903276],
    edf: 12.022978706681975,
    edfTerms: [6.218317041176711, 4.8046616655052645],
    deviance: 2.545736778601867,
    penalisedDeviance: 3.138301539435124,
    scale: 0.013542808376719182,
    beta: [
      0.271375227261218, 0.7157113369071197, 0.9385446054527656, 0.5867937821192186, -0.3927619282734091,
      -1.0496534233989272, -0.9019278110169571, -0.10265065885598026, -0.03474687049371799, -0.3084530827304146,
      -0.3582926076595502, -0.33171586346358156, -0.2839474932044523, -0.036945829794579554, 0.43717125162231335,
    ],
  },
  tensor: {
    steps: 2,
    criteria: [-103.9089789493353, -103.9089789493353],
    logLambda: [-10.712981449603568, -6.938672838116407],
    edf: 22.03961029998266,
    edfTerms: [21.03961029998266],
    deviance: 2.39037953536943,
    penalisedDeviance: 2.632688480223584,
    scale: 0.01343208755273476,
    beta: [
      0.27137522726121777, -0.20781254705209243, -0.2532524565647566, -0.08391143773369233, 0.3060703497005332,
      1.3658185019328042, 0.6384906647594261, 0.5758729253417012, 0.6694770225124499, 1.4019243637584526,
      0.6099192571652364, 0.01361210240157175, -0.00211103771119392, 0.09126786400919734, 0.8194914590864976,
      -0.6467218699754957, -1.342980440055165, -1.4408683085003535, -1.3830566886079492, -0.7395772663524646,
      0.242754438696318, -0.3284578392960204, -0.3789448963881791, -0.13677019879258728, 0.34860424309901306,
    ],
  },
  binomial: {
    steps: 5,
    criteria: [131.95447686615069, 154.42011107305237, 153.88706349405152, 153.96306352273191, 153.9635711587443],
    logLambda: [-6.21572878601728, -2.570853614087639],
    edf: 7.092814618231985,
    edfTerms: [4.2517040080568895, 1.8411106101750954],
    deviance: 326.7827654687109,
    penalisedDeviance: 330.8756162613085,
    scale: 1,
    beta: [
      0.6399338873364353, 1.023378986075829, 1.1872638249363754, 0.3423947438913599, -0.9521795306629691,
      -1.5915652177149944, -0.9193148756816991, -0.028490367394966645, 0.11956251716605085, -0.1411827405019457,
      -0.2687789335326891, -0.3750587992539059, -0.3151541124465247, -0.27171741012966694, -0.06688008610020015,
    ],
  },
  poisson: {
    steps: 6,
    criteria: [
      75.54017956622721, 69.05802779963268, 75.89396943822624, 76.43106634733459, 76.43746019921663, 76.4374930129308,
    ],
    logLambda: [-5.105620944791266, -2.558978234564605],
    edf: 7.378668696263598,
    edfTerms: [4.0487268413955695, 2.32994185486803],
    deviance: 162.88597731983805,
    penalisedDeviance: 167.26467371210728,
    scale: 1,
    beta: [
      -0.36633779988507287, 0.5527758077546925, 0.7752694223750769, 0.34295831482564, -0.3973757488128771,
      -0.6465228919429563, -0.5296471500755674, -0.04941092308577723, -0.04482182462593732, -0.09858477352789706,
      -0.14513314925597576, -0.1313321020376588, -0.0352393210981504, 0.28000633548238085, 0.6236397156180689,
    ],
  },
  'outer-gaussian': {
    steps: 5,
    criteria: [-115.8410563987273, -117.30873798193073, -117.47333342916707, -117.47449881262013, -117.4744988933001],
    logLambda: [-9.217011207027399, -6.4531663609656285],
    edf: 13.381625852062204,
    edfTerms: [6.8327630461599185, 5.548862805902283],
    deviance: 2.5227221332431338,
    penalisedDeviance: 2.6630617857174608,
    scale: 0.01351808011810938,
    beta: [
      0.27137522726121804, 0.72861701273704, 0.9473950789635447, 0.5977496640956045, -0.3922189672138161,
      -1.046033906852957, -0.901469506188927, -0.08436982065358076, -0.03769619260580707, -0.31754841041773857,
      -0.35370347020087695, -0.3348036268785222, -0.2891016014358645, -0.0413419049926018, 0.44724395976896936,
    ],
  },
  'outer-poisson': {
    steps: 3,
    criteria: [216.75685202283802, 216.75680738291663, 216.7568073829165],
    logLambda: [-5.12552244635994, -2.528700566921253],
    edf: 7.378491097918516,
    edfTerms: [4.065567973678914, 2.3129231242396022],
    deviance: 162.89206254381668,
    penalisedDeviance: 167.24481024746737,
    scale: 1,
    beta: [
      -0.3664817935564928, 0.5535172738478381, 0.7773099617741852, 0.34373054867379993, -0.3978937426096965,
      -0.6462127567350745, -0.529245771350716, -0.0467746142458792, -0.04592899737530003, -0.09934428169552006,
      -0.14472904862506075, -0.13004924378455782, -0.03370310840285638, 0.2799491411140108, 0.620966801866044,
    ],
  },
  'outer-tensor': {
    steps: 6,
    criteria: [
      -34.65503037680177, -100.63323987984526, -103.90143585621612, -103.90897760031963, -103.90897894963842,
      -103.90897894963845,
    ],
    logLambda: [-10.712967869283831, -6.938676299205303],
    edf: 22.03961531013169,
    edfTerms: [21.03961531013169],
    deviance: 2.3903794488085572,
    penalisedDeviance: 2.6326891626830853,
    scale: 0.01343208744448532,
    beta: [
      0.27137522726121777, -0.20781264967807078, -0.2532524700529098, -0.08391143763944935, 0.3060704004025334,
      1.365818398165285, 0.6384905148131682, 0.5758728326441126, 0.6694768637735594, 1.4019243723319246,
      0.609919319199595, 0.013611988339924923, -0.0021110726435658246, 0.09126773561460298, 0.819491449457472,
      -0.6467218767567751, -1.3429805542844597, -1.4408683730648353, -1.3830568304283177, -0.7395772256581544,
      0.24275448560105037, -0.32845792902896503, -0.3789449711178374, -0.1367702403785915, 0.34860416307302455,
    ],
  },
}

/** What `selectLogLambda` returned on the Gram below, taken from the code before the change. */
const SELECTED = {
  reml: { logLambda: [-9.336756998351207, -6.623923517949272], value: -41.42353099178557, evaluations: 100 },
  gcv: { logLambda: [-7.883331403447048, -5.70622392519469], value: 0.013405198220870771, evaluations: 124 },
} as const

const close = (actual: number, expected: number, what: string): void => {
  expect(Math.abs(actual - expected), what).toBeLessThanOrEqual(1e-10 * Math.abs(expected) + 1e-12)
}

function run(
  n: number,
  kind: 'gauss' | 'logit' | 'pois',
  terms: GamHyper['terms'],
  extra: Partial<GamHyper> = {},
  outer = false,
): { state: GamState; steps: number; criteria: number[] } {
  const { x, y } = sample(n, kind)
  const family = kind === 'logit' ? binomial() : kind === 'pois' ? poisson() : GAM_DEFAULTS.family
  const hyper: GamHyper = {
    ...GAM_DEFAULTS,
    family,
    terms,
    ...(outer ? { iteration: 'outer' as const } : {}),
    ...extra,
  }
  const problem = gamProblem(x, y, hyper)
  const algorithm = outer ? gamOuterAlgorithm(problem, hyper) : gamAlgorithm(problem, hyper)
  // The first state is the start; every later one is the state after a step.
  const states = Array.from(iterate(algorithm, { maxSteps: hyper.maxIter }), (item) => item.state)
  return {
    state: states.at(-1) as GamState,
    steps: states.length - 1,
    criteria: states.slice(1).map((state) => state.criterion),
  }
}

function expectPinned(name: string, fit: { state: GamState; steps: number; criteria: number[] }): void {
  const pin = PINS[name] as Pinned
  expect(fit.steps).toBe(pin.steps)
  expect(fit.criteria.length).toBe(pin.criteria.length)
  pin.criteria.forEach((c, i) => {
    // the criterion is a difference of two nearly equal numbers (about 1e-8): its last digits are rounding noise
    expect(Math.abs((fit.criteria[i] ?? Number.NaN) - c), `criterion at step ${i + 1}`).toBeLessThanOrEqual(1e-6)
  })
  pin.logLambda.forEach((v, i) => {
    close(fit.state.logLambda[i] ?? Number.NaN, v, `logLambda ${i}`)
  })
  close(fit.state.edf, pin.edf, 'edf')
  pin.edfTerms.forEach((v, i) => {
    close(fit.state.edfTerms[i] ?? Number.NaN, v, `edf of term ${i}`)
  })
  close(fit.state.deviance, pin.deviance, 'deviance')
  close(fit.state.penalisedDeviance, pin.penalisedDeviance, 'penalised deviance')
  close(fit.state.scale, pin.scale, 'scale')
  expect(fit.state.beta.length).toBe(pin.beta.length)
  pin.beta.forEach((v, i) => {
    close(fit.state.beta[i] ?? Number.NaN, v, `beta ${i}`)
  })
}

describe('the performance iteration reproduces its earlier fits', () => {
  it('Gaussian with two smooths, REML', () => {
    expectPinned('gaussian', run(200, 'gauss', two))
  })
  it('Gaussian with two smooths, GCV', () => {
    expectPinned('gaussian-gcv', run(200, 'gauss', two, { method: 'gcv' }))
  })
  it('a tensor-product smooth with two penalties', () => {
    expectPinned('tensor', run(200, 'gauss', tensor))
  })
  it('binomial with two smooths', () => {
    expectPinned('binomial', run(300, 'logit', two))
  })
  it('Poisson with two smooths', () => {
    expectPinned('poisson', run(200, 'pois', two))
  })
})

describe('the outer iteration reproduces its earlier fits', () => {
  it('Gaussian with two smooths', () => {
    expectPinned('outer-gaussian', run(200, 'gauss', two, {}, true))
  })
  it('Poisson with two smooths', () => {
    expectPinned('outer-poisson', run(200, 'pois', two, {}, true))
  })
  it('a tensor-product smooth with two penalties', () => {
    expectPinned('outer-tensor', run(200, 'gauss', tensor, {}, true))
  })
})

describe('the fit helpers return the state the algorithms end in', () => {
  it('fitGam and fitGamOuter end where the stepped algorithms do', () => {
    const { x, y } = sample(120, 'gauss')
    const hyper: GamHyper = { ...GAM_DEFAULTS, terms: two }
    const problem = gamProblem(x, y, hyper)
    const direct = fitGam(problem, hyper).state
    const stepped = run(120, 'gauss', two).state
    expect(direct.logLambda).toEqual(stepped.logLambda)
    expect(direct.beta).toEqual(stepped.beta)
    const outerHyper = { ...hyper, iteration: 'outer' as const }
    const outerDirect = fitGamOuter(gamProblem(x, y, outerHyper), outerHyper).state
    const outerStepped = run(120, 'gauss', two, {}, true).state
    expect(outerDirect.logLambda).toEqual(outerStepped.logLambda)
    expect(outerDirect.beta).toEqual(outerStepped.beta)
  })
})

describe('the smoothing parameters chosen on a fixed Gram', () => {
  const { x, y } = sample(80, 'gauss')
  const hyper: GamHyper = { ...GAM_DEFAULTS, terms: two }
  const problem = gamProblem(x, y, hyper)
  const g = gram(problem.design.X, 80, problem.design.p, new Float64Array(80).fill(1), Float64Array.from(y))

  for (const method of ['reml', 'gcv'] as const) {
    it(`selectLogLambda by ${method} lands where it did before`, () => {
      const chosen = selectLogLambda(g, problem.structure, [0, 0], method)
      const pin = SELECTED[method]
      expect(chosen.evaluations).toBe(pin.evaluations)
      close(chosen.value, pin.value, 'criterion')
      pin.logLambda.forEach((v, i) => {
        close(chosen.logLambda[i] ?? Number.NaN, v, `logLambda ${i}`)
      })
    })
  }
})
