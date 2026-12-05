// The linear least-squares solvers with constraints, pinned against what the earlier route gave (a singular value
// decomposition of the passive columns at every step): the same active-set path (iterations, which variables are held)
// and the same solution to 1e-12 relative. The golden tests hold scipy's nnls and lsq_linear on small cases; these are the
// larger and the ill-conditioned ones, where the solver's own choice of route (normal equations with a correction, or the
// SVD) matters.
import { describe, expect, it } from 'vitest'
import { dgesvd } from '../../numerics/linalg/index.ts'
import { toArray } from '../../tensor/index.ts'
import { lstsqSvd, passiveLeastSquares } from './_least-squares.ts'
import { lsqLinear, nnls } from './least-squares-linear.ts'

/** A deterministic uniform generator (a linear congruential one), so the problems are the same everywhere. */
function lcg(seed: number): () => number {
  let s = seed >>> 0
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0
    return s / 4294967296
  }
}

const gauss = (r: () => number): number => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r())

interface Problem {
  readonly a: number[][]
  readonly b: number[]
  readonly lower?: number[] | number
  readonly upper?: number[] | number
}

/** Gaussian columns and a target made from signed weights plus noise: a dense problem of full column rank. */
function random(m: number, n: number, seed: number, scale = 1, signal = 3): Problem {
  const r = lcg(seed)
  const a = Array.from({ length: m }, () => Array.from({ length: n }, () => gauss(r) * scale))
  const truth = Array.from({ length: n }, () => (r() < 0.5 ? gauss(r) * signal : -gauss(r) * signal))
  const b = a.map((row) => row.reduce((s, v, j) => s + v * (truth[j] ?? 0), 0) + 0.1 * gauss(r))
  return { a, b }
}

/** Gaussian columns and mostly non-negative weights, so that most variables end up free. */
function positive(m: number, n: number, seed: number, share: number): Problem {
  const r = lcg(seed)
  const a = Array.from({ length: m }, () => Array.from({ length: n }, () => gauss(r)))
  const truth = Array.from({ length: n }, () => (r() < share ? Math.abs(gauss(r)) * 2 : -Math.abs(gauss(r))))
  const b = a.map((row) => row.reduce((s, v, j) => s + v * (truth[j] ?? 0), 0) + 0.05 * gauss(r))
  return { a, b }
}

/** Overlapping Gaussian bumps as columns (nearly dependent for a small width) and a sparse non-negative mixture. */
function bumps(m: number, n: number, seed: number, width: number, share: number, noise = 0.001): Problem {
  const r = lcg(seed)
  const centres = Array.from({ length: n }, () => r())
  const a = Array.from({ length: m }, (_, i) => centres.map((c) => Math.exp(-((i / m - c) ** 2) / width)))
  const w = Array.from({ length: n }, () => (r() < share ? r() * 4 : 0))
  const b = a.map((row) => row.reduce((s, v, j) => s + v * (w[j] ?? 0), 0) + noise * gauss(r))
  return { a, b }
}

/** Powers of a grid: the columns of a polynomial fit, badly conditioned. */
function vandermonde(m: number, n: number): Problem {
  const a = Array.from({ length: m }, (_, i) => Array.from({ length: n }, (_, j) => ((i + 1) / m) ** j))
  const b = Array.from({ length: m }, (_, i) => Math.sin((3 * (i + 1)) / m))
  return { a, b }
}

/** A dense problem whose last two columns are a repeat and a sum of other columns (rank deficient). */
function duplicated(m: number, n: number, seed: number): Problem {
  const p = random(m, n, seed)
  for (const row of p.a) {
    row[n - 1] = row[0] as number
    row[n - 2] = (row[1] as number) + (row[2] as number)
  }
  return p
}

interface Pinned {
  readonly x: readonly number[]
  readonly iterations: number
  readonly activeMask: readonly number[]
  readonly cost: number
  readonly status: string
}

/** The largest difference of two vectors over the largest entry of the second. */
function relative(x: ArrayLike<number>, y: ArrayLike<number>): number {
  let diff = 0
  let size = 0
  for (let i = 0; i < y.length; i++) {
    diff = Math.max(diff, Math.abs((x[i] ?? 0) - (y[i] ?? 0)))
    size = Math.max(size, Math.abs(y[i] ?? 0))
  }
  return size === 0 ? diff : diff / size
}

// biome-ignore format: the pinned numbers, six to a line
const NNLS: Record<string, Pinned> = {
  'rand-6': {
    x: [
      0.5875293280053662, 0, 0, 0.9316493654704416, 0, 0,
      0.6851235731480705, 0, 4.136932001805471, 0,
    ],
    iterations: 4,
    activeMask: [0, -1, -1, 0, -1, -1, 0, -1, 0, -1],
    cost: 1746.7480215920953,
    status: 'converged',
  },
  'rand-12': {
    x: [
      0.85849260042583, 0.7431272727923588, 3.049672587587879, 4.60828958779132, 1.1210624980914254, 0,
      0, 2.288512956037291, 0, 5.4127944539316495, 0, 2.356497308645109,
      0, 5.68932463757765, 0.9694672591992963, 0,
    ],
    iterations: 10,
    activeMask: [0, 0, 0, 0, 0, -1, -1, 0, -1, 0, -1, 0, -1, 0, 0, -1],
    cost: 1259.9790968416617,
    status: 'converged',
  },
  'rand-large': {
    x: [
      0.6426885530834325, 0, 0, 0, 4.7283837086751745, 0,
      0, 1.7453210107203423, 0, 0.10637547036212486, 2.168675133649021, 4.996965533373941,
      0, 0, 0, 2.5253440970377943, 0, 3.5745805287424357,
      1.8497986260310588, 1.8934420477867542, 0, 0, 0, 3.44658670238989,
      5.294929741547431, 0, 0, 4.981290775910712, 4.683079542318719, 1.2203987879502325,
      0, 0.18645659737498407, 0, 0, 0, 1.7082177567146855,
      5.593434528284678, 0.4766486690822067, 0, 4.148057459112967, 2.2752293300207977, 0,
      1.933771325200976, 1.6160111655741518, 0, 4.707912276045242, 4.62315420748385, 0,
      0.7151661850281967, 0,
    ],
    iterations: 26,
    activeMask: [0, -1, -1, -1, 0, -1, -1, 0, -1, 0, 0, 0, -1, -1, -1, 0, -1, 0, 0, 0, -1, -1, -1, 0, 0, -1, -1, 0, 0, 0, -1, 0, -1, -1, -1, 0, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, -1],
    cost: 50787.880279702935,
    status: 'converged',
  },
  'rand-scaled': {
    x: [
      2.554199293679408, 0, 0, 0, 0, 1.9007430118758513,
      0, 0, 0.7858991490392756, 0, 5.271601742630086, 0,
      0, 0, 0, 2.2462766801043195, 0.9821710141624365, 0.7273075948686063,
      0, 0,
    ],
    iterations: 7,
    activeMask: [0, -1, -1, -1, -1, 0, -1, -1, 0, -1, 0, -1, -1, -1, -1, 0, 0, 0, -1, -1],
    cost: 1373577380157.88,
    status: 'converged',
  },
  'vander-12': {
    x: [
      0.6090427770119309, 0.10883774866934831, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0,
    ],
    iterations: 2,
    activeMask: [0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    cost: 2.4317589354070885,
    status: 'converged',
  },
  'dup': {
    x: [
      1.4154626723383914, 0, 0, 0.6907386515523551, 0, 0,
      0, 0,
    ],
    iterations: 2,
    activeMask: [0, -1, -1, 0, -1, -1, -1, -1],
    cost: 1221.9890408467304,
    status: 'converged',
  },
  'mixture': {
    x: [
      0, 0, 0, 0, 1.227551603535733, 0.8641508019625158,
      0, 0, 0, 0.31182325861994437, 0, 0,
      0, 0, 0.038486661448902885, 0, 1.8342291142061165, 0,
      2.9023477465891965, 0, 2.0259765221649895, 0, 0, 2.1186940935044136,
      0, 0, 1.3372758084737797, 3.230197378726062, 3.0342395518930605, 2.1626592648969205,
    ],
    iterations: 19,
    activeMask: [-1, -1, -1, -1, 0, 0, -1, -1, -1, 0, -1, -1, -1, -1, 0, -1, 0, -1, 0, -1, 0, -1, -1, 0, -1, -1, 0, 0, 0, 0],
    cost: 0.006784515275992635,
    status: 'converged',
  },
  'pos-large': {
    x: [
      0, 2.712205110736266, 2.106163828782245, 0.7081123505871981, 3.1882017474638658, 0.5536388784402329,
      0.48596063015731006, 0, 2.0169860117212273, 1.9714376784038796, 1.8677165695522917, 1.9351338285489599,
      2.077157273756457, 0, 0.05604459540727219, 2.338398662640168, 0, 2.977157913211795,
      1.8357539853227967, 2.776380564316768, 0.8352310338103379, 0.6780512119111186, 1.7377087395602488, 0.37079554522971664,
      2.612498032113295, 2.5295308827547056, 3.128991493276048, 1.4371396172669908, 0.28046441255221977, 1.6727924926277997,
      0, 0.6880802833630923, 0.1615750962144667, 1.4439624477007063, 3.669498267962982, 1.3873916443015697,
      0, 2.339732230971749, 1.8590131167295527, 1.127186119007713, 1.5535946415733248, 3.7807934986901284,
      5.229051454854308, 1.2574377252223157, 2.637261598496504, 2.415656140951791, 1.0089910919529965, 0.5002214913625574,
      2.6040622212029523, 0.43341845740651325,
    ],
    iterations: 44,
    activeMask: [-1, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, -1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    cost: 1147.3141844045526,
    status: 'converged',
  },
  'pos-mid': {
    x: [
      0.17164322151571842, 0, 1.7342723415295151, 0.8361342942027266, 0.19973770073984826, 1.175391586026547,
      4.4672616262050955, 3.1710774221901157, 1.9208866989630706, 0, 0, 1.4804017483071876,
      4.320366173458308, 0.5908168928612076, 0, 1.2621262890469527, 1.4094916466529495, 1.5563936430229615,
      0, 1.1544174208357303, 3.3325479478387967, 0.796470060729459, 0.7987009200689049, 0,
      5.101609766925883, 0, 0.3475136181096985, 0.7608979248226088, 0, 0,
    ],
    iterations: 21,
    activeMask: [0, -1, 0, 0, 0, 0, 0, 0, 0, -1, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0, -1, 0, 0, -1, -1],
    cost: 640.555548351055,
    status: 'converged',
  },
  'pos-square': {
    x: [
      0.09670075985733412, 0.12141630252533847, 2.6425488091068368, 2.94277407191026, 0, 0,
      3.0132357754760775, 0, 2.053543665101225, 0, 3.4142918922306524, 0,
      0, 0, 2.988394524853406, 0, 0, 0,
      0, 2.874262326167776, 0, 0, 0, 2.316818297424177,
      1.9615898790157922, 0.3095822566277269, 0, 0, 0, 0.6405792199411293,
      0, 3.4790156027312005, 0, 0, 2.9091552234161027, 0,
      0.1388642212508185, 0, 1.5863706306827048, 0, 0.27497176338316953, 1.815597147831906,
      1.1895661981618921, 0, 0, 0, 0, 0,
      2.3413872053057374, 3.2510941159480695, 6.006276808929056, 0, 3.869530231462345, 0,
      0, 2.2113736757067866, 1.914456020828714, 1.0148768335764513, 3.331293145057715, 0,
      0, 0, 0, 0.25297016327979865, 2.5843119249018947, 0,
      0, 1.4444896786772816, 0.37796373393406535, 0, 0.3826128654086536, 0.4934279970562663,
      1.836064889153193, 0.3082337530569584, 0.5250643639689114, 0, 4.16995504258469, 0.8244666698215662,
      0, 1.8839770401465787,
    ],
    iterations: 40,
    activeMask: [0, 0, 0, 0, -1, -1, 0, -1, 0, -1, 0, -1, -1, -1, 0, -1, -1, -1, -1, 0, -1, -1, -1, 0, 0, 0, -1, -1, -1, 0, -1, 0, -1, -1, 0, -1, 0, -1, 0, -1, 0, 0, 0, -1, -1, -1, -1, -1, 0, 0, 0, -1, 0, -1, -1, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0, -1, -1, 0, 0, -1, 0, 0, 0, 0, 0, -1, 0, 0, -1, 0],
    cost: 1155.9296896348997,
    status: 'converged',
  },
  'bumps-0.05-0.5': {
    x: [
      0, 0, 0, 1.5800213386994342, 0, 0,
      0, 1.9297824192963593, 10.318752754779114, 0, 0, 2.062651546715408,
      0, 0, 0, 0, 0, 0,
      7.745732452288877, 8.643313725199292, 0, 0.02351478821629671, 0, 4.9955485498625,
      0, 0, 1.3820925254154728, 0, 0, 0,
      0, 0, 0, 0, 0.7797605431589623, 0,
      6.177438579879997, 0, 8.948189152603916, 0,
    ],
    iterations: 22,
    activeMask: [-1, -1, -1, 0, -1, -1, -1, 0, 0, -1, -1, 0, -1, -1, -1, -1, -1, -1, 0, 0, -1, 0, -1, 0, -1, -1, 0, -1, -1, -1, -1, -1, -1, -1, 0, -1, 0, -1, 0, -1],
    cost: 0.00009481430374539154,
    status: 'converged',
  },
  'bumps-0.005-0.5': {
    x: [
      0, 0, 1.686012862937382, 3.3162243028363134, 0, 2.0593213866829436,
      0.40889351772390775, 0, 2.8319356893740637, 0, 1.361349866585223, 0,
      0, 0.4310532647126062, 0.2645855910359442, 2.1080020990136474, 0, 0,
      0, 3.4872933160207187, 0, 0, 0, 0,
      1.6178991965595166, 0.021419394959471996, 2.0460241304248092, 4.238545702385681, 0, 3.0314149872173517,
      3.9804828204060883, 3.8571755940696706, 0.46483010067437464, 5.385810334555755, 0, 3.5442036195979303,
      1.6090219167491913, 3.2786539556508374, 0, 3.551458481126081,
    ],
    iterations: 39,
    activeMask: [-1, -1, 0, 0, -1, 0, 0, -1, 0, -1, 0, -1, -1, 0, 0, 0, -1, -1, -1, 0, -1, -1, -1, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, -1, 0, 0, 0, -1, 0],
    cost: 0.00008593821376079149,
    status: 'converged',
  },
  'tiny-int': {
    x: [
      1.4999999999999998, 0,
    ],
    iterations: 1,
    activeMask: [0, -1],
    cost: 0.75,
    status: 'converged',
  },
  'tiny-3': {
    x: [
      1.5000000000000004, 0, 0,
    ],
    iterations: 1,
    activeMask: [0, -1, -1],
    cost: 3.7499999999999996,
    status: 'converged',
  },
}

// biome-ignore format: the pinned numbers, six to a line
const BVLS: Record<string, Pinned> = {
  'bvls-6': {
    x: [
      -1.5, 2, 2, -1.5, -1.5, 2,
      -1.22490510521888, 2, -1.5, -0.6442767792362464, 0.9360678937098923,
    ],
    iterations: 2,
    activeMask: [-1, 1, 1, -1, -1, 1, 0, 1, -1, 0, 0],
    cost: 2454.0607661742847,
    status: 'converged',
  },
  'bvls-mixed': {
    x: [
      0, 0.6107489708946634, -1, 2.7377121870668697, -1, 0.9777591673624628,
      1.5, -1, 1.5, 3,
    ],
    iterations: 0,
    activeMask: [-1, 0, -1, 0, -1, 0, 1, -1, 1, 1],
    cost: 312.8587635001553,
    status: 'converged',
  },
  'bvls-vander': {
    x: [
      0.11470958331690552, 2, 1.111989747307804, -2, -2, -1.8159473305316234,
      2, 0.7660812806590291,
    ],
    iterations: 4,
    activeMask: [0, 1, 0, -1, -1, 0, 1, 0],
    cost: 0.018105001427171242,
    status: 'converged',
  },
  'bvls-tight-3': {
    x: [
      -0.4, -0.4, -0.4, 0.4620382428728091, -0.3791367338148901, -0.4,
      0.6, 0.5494613602300431, 0.1392311981901336, 0.27154060139427594, -0.30173561567980284, -0.24213956482732432,
      -0.4, 0.6, 0.4479866114852642, -0.4, -0.4, -0.20117583517409476,
      0.1776975406601883, 0.6, -0.4, -0.10846480985151846,
    ],
    iterations: 3,
    activeMask: [-1, -1, -1, 0, 0, -1, 1, 0, 0, 0, 0, 0, -1, 1, 0, -1, -1, 0, 0, 1, -1, 0],
    cost: 371.7901436819484,
    status: 'converged',
  },
  'bvls-tight-large': {
    x: [
      -0.3, -0.3, 0.30887210950238114, 0.5, -0.3, -0.3,
      0.5, -0.3, -0.3, -0.3, -0.3, -0.3,
      0.5, 0.5, 0.5, -0.3, -0.3, 0.5,
      0.5, 0.5, 0.5, 0.5, 0.5, -0.3,
      -0.3, 0.2658575575900022, -0.3, -0.3, 0.5, -0.3,
      -0.3, 0.5, 0.5, -0.3, 0.24452909413374396, 0.5,
      -0.3, -0.3, 0.5, 0.5, -0.3, -0.3,
      0.5, -0.3, -0.3, 0.21675162423878924, 0.5, 0.5,
      0.5, -0.3,
    ],
    iterations: 3,
    activeMask: [-1, -1, 0, 1, -1, -1, 1, -1, -1, -1, -1, -1, 1, 1, 1, -1, -1, 1, 1, 1, 1, 1, 1, -1, -1, 0, -1, -1, 1, -1, -1, 1, 1, -1, 0, 1, -1, -1, 1, 1, -1, -1, 1, -1, -1, 0, 1, 1, 1, -1],
    cost: 81330.1578412172,
    status: 'converged',
  },
  'bvls-pos': {
    x: [
      0.8873402373658352, 0, 0, 0.7808176469526137, 0.3856550855608868, 1.5,
      1.5, 1.5, 0, 1.5, 0.9598765609367899, 1.5,
      1.5, 1.3995208249608122, 0.11947395906557987, 0.8470839333691694, 0.5898047280139864, 0,
      1.5, 0.5089572776543724, 0.3482870147579024, 1.5, 0.13014066839492194, 1.47428846443726,
      -1.734723475976807e-18, 1.5, 1.490020078461057, 0.43116420102309694, 0, 0.9640308564189771,
    ],
    iterations: 3,
    activeMask: [0, -1, -1, 0, 0, 1, 1, 1, -1, 1, 0, 1, 1, 0, 0, 0, 0, -1, 1, 0, 0, 1, 0, 0, -1, 1, 0, 0, -1, 0],
    cost: 1842.0722740684648,
    status: 'converged',
  },
}

const NNLS_PROBLEMS: Record<string, () => Problem> = {
  'rand-6': () => random(82, 10, 6),
  'rand-12': () => random(124, 16, 12),
  'rand-large': () => random(500, 50, 99),
  'rand-scaled': () => random(200, 20, 5, 1e4),
  'pos-mid': () => positive(150, 30, 22, 0.7),
  'pos-large': () => positive(500, 50, 21, 0.85),
  'pos-square': () => positive(80, 80, 23, 0.5),
  mixture: () => bumps(120, 30, 11, 0.02, 0.3, 0.01),
  'bumps-0.05-0.5': () => bumps(200, 40, 31, 0.05, 0.5),
  'bumps-0.005-0.5': () => bumps(200, 40, 31, 0.005, 0.5),
  dup: () => duplicated(50, 8, 3),
  'vander-12': () => vandermonde(60, 12),
  'tiny-3': () => ({
    a: [
      [1, 1, 0],
      [0, 1, 1],
      [1, 0, 1],
      [1, 1, 1],
    ],
    b: [1, -2, 3, 0.5],
  }),
  'tiny-int': () => ({
    a: [
      [1, 0],
      [1, 0],
      [0, 1],
    ],
    b: [2, 1, -1],
  }),
}

const BVLS_PROBLEMS: Record<string, () => Problem> = {
  'bvls-6': () => ({ ...random(80, 11, 106), lower: -1.5, upper: 2 }),
  'bvls-tight-3': () => ({ ...random(120, 22, 303, 1, 1), lower: -0.4, upper: 0.6 }),
  'bvls-tight-large': () => ({ ...random(500, 50, 311), lower: -0.3, upper: 0.5 }),
  'bvls-mixed': () => ({
    ...random(80, 10, 55),
    lower: Array.from({ length: 10 }, (_, j) => (j % 3 === 0 ? 0 : -1)),
    upper: Array.from({ length: 10 }, (_, j) => (j % 2 === 0 ? 1.5 : 3)),
  }),
  'bvls-pos': () => ({ ...positive(200, 30, 313, 0.8), lower: 0, upper: 1.5 }),
  'bvls-vander': () => ({ ...vandermonde(40, 8), lower: -2, upper: 2 }),
}

describe('nnls against the earlier route', () => {
  for (const [name, expected] of Object.entries(NNLS)) {
    it(`${name}: the same path and the same solution to 1e-12`, () => {
      const p = (NNLS_PROBLEMS[name] as () => Problem)()
      const r = nnls(p.a, p.b)
      expect(r.status).toBe(expected.status)
      expect(r.iterations).toBe(expected.iterations)
      expect(Array.from(r.activeMask)).toEqual(expected.activeMask)
      expect(relative(toArray(r.x) as number[], expected.x)).toBeLessThan(1e-12)
      expect(Math.abs(r.cost - expected.cost)).toBeLessThanOrEqual(1e-12 * Math.max(1, expected.cost))
      // The answer is feasible and the optimality measure is at the tolerance the run stopped on.
      for (const v of toArray(r.x) as number[]) expect(v).toBeGreaterThanOrEqual(0)
      expect(r.converged).toBe(true)
    })
  }
})

describe('lsqLinear against the earlier route', () => {
  for (const [name, expected] of Object.entries(BVLS)) {
    it(`${name}: the same path and the same solution to 1e-12`, () => {
      const p = (BVLS_PROBLEMS[name] as () => Problem)()
      const bounds = { lower: p.lower, upper: p.upper } as { lower?: number[] | number; upper?: number[] | number }
      const r = lsqLinear(p.a, p.b, { bounds })
      expect(r.status).toBe(expected.status)
      expect(r.iterations).toBe(expected.iterations)
      expect(Array.from(r.activeMask)).toEqual(expected.activeMask)
      expect(relative(toArray(r.x) as number[], expected.x)).toBeLessThan(1e-12)
      expect(Math.abs(r.cost - expected.cost)).toBeLessThanOrEqual(1e-12 * Math.max(1, expected.cost))
    })
  }
})

describe('passiveLeastSquares', () => {
  const flat = (rows: number[][]): Float64Array => Float64Array.from(rows.flat())

  it('agrees with the SVD solution on well-conditioned columns, in the order of the list it is given', () => {
    const { a, b } = random(90, 14, 4)
    const m = 90
    const n = 14
    const solve = passiveLeastSquares(flat(a), m, n)
    for (const cols of [[0, 1, 2, 3, 4, 5, 6, 7], [13, 2, 5, 9], [4], [0, 3, 7, 8, 10, 11, 12, 13]]) {
      const Af = new Float64Array(m * cols.length)
      for (let i = 0; i < m; i++) for (const [c, j] of cols.entries()) Af[i * cols.length + c] = a[i]?.[j] ?? 0
      const reference = lstsqSvd(Af, m, cols.length, Float64Array.from(b))
      expect(relative(solve(cols, Float64Array.from(b)), reference)).toBeLessThan(1e-13)
    }
  })

  it('returns an empty solution for no columns', () => {
    const solve = passiveLeastSquares(Float64Array.from([1, 2, 3, 4]), 2, 2)
    expect(solve([], Float64Array.from([1, 1])).length).toBe(0)
  })

  it('hands dependent columns to the SVD, which gives the minimum-norm solution', () => {
    // Columns 0 and 2 are equal: the normal equations are singular, the answer is the SVD's, bit for bit.
    const a = [
      [1, 0, 1],
      [0, 1, 0],
      [1, 1, 1],
      [2, 0, 2],
    ]
    const b = Float64Array.from([1, 2, 3, 4])
    const solve = passiveLeastSquares(flat(a), 4, 3)
    const z = solve([0, 1, 2], b)
    const svd = lstsqSvd(flat(a), 4, 3, b)
    expect(Array.from(z)).toEqual(Array.from(svd))
    // Minimum norm: the two equal columns share their weight.
    expect(z[0]).toBeCloseTo(z[2] ?? 0, 12)
    // And the SVD of the same matrix is what the route above used.
    expect(dgesvd(flat(a), 4, 3).s.length).toBe(3)
  })

  it('hands nearly dependent columns to the SVD as well, so their answer is the SVD answer bit for bit', () => {
    const { a, b } = bumps(200, 40, 31, 0.005, 0.5)
    const cols = Array.from({ length: 40 }, (_, j) => j)
    const solve = passiveLeastSquares(flat(a), 200, 40)
    expect(Array.from(solve(cols, Float64Array.from(b)))).toEqual(
      Array.from(lstsqSvd(flat(a), 200, 40, Float64Array.from(b))),
    )
  })
})
