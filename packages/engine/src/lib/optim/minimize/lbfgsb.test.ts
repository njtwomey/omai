import { describe, expect, it } from 'vitest'
import { rosen } from '../../../testing/optim-problems.ts'
import { key } from '../../random/index.ts'
import { add, arange, linspace, mul, sin, square, sub, sum, type Value, zeros } from '../../tensor/index.ts'
import { nullTracer, startRun, stepContext } from '../../trace/index.ts'
import { lbfgsbAlgorithm } from './lbfgsb.ts'

// The compact matrix of L-BFGS-B is inverted by one factorisation with k right-hand sides, and its subspace matrix is
// accumulated on one triangle. Neither may move a bit: the trajectories below were taken from the code that factorised
// the matrix once for each of the k unit vectors and accumulated the full square, and each is pinned as its first values
// in full and an FNV-1a hash of the bytes of every iterate's value, theta, projected gradient norm and the final point.
// Retaken once, when the sums of the objectives (Rosenbrock's terms, the weighted squares) took numpy's pairwise order (tensor
// review TB-22): the values moved by a unit in the last place and the two longest runs ended two iterations apart (115 to 117
// and 159 to 157), converged all the same.

function weightedQuadratic(x: Value): Value {
  const n = x.shape[0] ?? 0
  const w = add(arange(n), 1)
  const c = sin(add(arange(n), 1))
  return sum(mul(w, square(sub(x, c))))
}

// FNV-1a over the 32-bit words of the doubles' bytes: equal exactly when every number is equal bit for bit.
function bitsHash(xs: readonly number[]): string {
  const words = new Uint32Array(Float64Array.from(xs).buffer)
  let h = 0x811c9dc5
  for (const w of words) {
    h ^= w
    h = Math.imul(h, 0x01000193) >>> 0
  }
  return h.toString(16)
}

const cases = [
  {
    name: 'free, n = 20',
    f: rosen,
    x0: () => linspace(-1.2, -0.2, 20),
    options: {},
    iterations: 117,
    nfev: 144,
    early: [1521.8012504982576, 435.781157584941, 122.26696507381976, 38.55403625641276, 21.643676426694597],
    value: 1.473319378674483e-11,
    hashes: { values: 'd6698853', theta: '57bebcc4', projectedGradient: '84622f8c', x: '4e418456' },
  },
  {
    name: 'boxed, n = 20',
    f: rosen,
    x0: () => linspace(-1.2, -0.2, 20),
    options: { bounds: { lower: -2, upper: 0.5 } },
    iterations: 32,
    nfev: 38,
    early: [123.5, 120.47652513879021, 112.73485221237294, 108.8561624312045, 104.82033200870495],
    value: 17.493781689937364,
    hashes: { values: 'de1396ee', theta: '585a6f2a', projectedGradient: '9cc4d4fa', x: 'ebb7ab21' },
  },
  {
    name: 'memory 3 and two bounds, n = 12',
    f: rosen,
    x0: () => linspace(0.3, -0.25, 12),
    options: { memory: 3, bounds: { lower: -0.5, upper: 0.8 } },
    iterations: 26,
    nfev: 31,
    early: [15.65164403624093, 10.633765115081129, 10.027779333381392, 9.910426403355057, 9.7799744619767],
    value: 7.980810146528226,
    hashes: { values: '5a51ad15', theta: 'e72edb4d', projectedGradient: '1a616918', x: 'a77a47cf' },
  },
  {
    name: 'weighted quadratic with active bounds, n = 10',
    f: weightedQuadratic,
    x0: () => zeros([10]),
    options: { memory: 5, bounds: { lower: -0.4, upper: 0.7 } },
    iterations: 7,
    nfev: 8,
    early: [4.83920227119904, 3.2919604331365897, 3.1011738740382855, 3.0583454691259324, 3.0562202951830364],
    value: 3.05608503493563,
    hashes: { values: '5889e81d', theta: 'e17359ef', projectedGradient: 'd94d713', x: '6c5a1334' },
  },
  {
    name: 'memory 20 and a lower bound, n = 30',
    f: rosen,
    x0: () => linspace(-1, -0.5, 30),
    options: { memory: 20, bounds: { lower: -1.5 } },
    iterations: 157,
    nfev: 195,
    early: [2621.6706870300777, 635.774399001896, 185.07484498838528, 56.969417361378504, 32.3231430290428],
    value: 6.454451904254508e-10,
    hashes: { values: 'f71b2e0b', theta: 'ad7c6a6', projectedGradient: '870881a2', x: 'f92bd194' },
  },
]

describe('L-BFGS-B keeps its trajectories', () => {
  for (const c of cases) {
    it(c.name, () => {
      const algorithm = lbfgsbAlgorithm(c.f, c.x0(), c.options)
      const run = startRun(nullTracer, { name: 'lbfgsb', seed: 0, config: {} })
      let state = algorithm.init(key(0))
      const values = [state.value]
      const thetas: number[] = []
      const projected: number[] = []
      while (state.stop === undefined && values.length < 400) {
        state = algorithm.step(state, stepContext(values.length - 1, key(0), run))
        values.push(state.value)
        thetas.push(state.theta)
        projected.push(state.projectedGradNorm)
      }
      expect(state.iterations).toBe(c.iterations)
      expect(state.nfev).toBe(c.nfev)
      expect(state.stop?.status).toBe('converged')
      expect(values.slice(1, 6)).toEqual(c.early)
      expect(state.value).toBe(c.value)
      expect(bitsHash(values)).toBe(c.hashes.values)
      expect(bitsHash(thetas)).toBe(c.hashes.theta)
      expect(bitsHash(projected)).toBe(c.hashes.projectedGradient)
      expect(bitsHash(Array.from(state.x))).toBe(c.hashes.x)
    })
  }
})
