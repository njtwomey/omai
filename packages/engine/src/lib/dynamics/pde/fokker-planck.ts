/**
 * The Fokker-Planck equation, which evolves the probability density of a 1-D diffusion process dX = mu dt + sigma dW. A
 * Scharfetter-Gummel finite-volume discretisation that keeps the density positive and its mass conserved, its time
 * evolution by the theta method, and the stationary density both in closed form and from the discrete generator.
 */

import { OmaiError } from '../../base/index.ts'
import { fromStorage, type Tensor } from '../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  channels,
  defineContract,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  tensor,
  withContract,
} from '../../trace/index.ts'
import { sparseLu, sparseLuSolve } from '../ode/_sparse-lu.ts'
import type { PdeTraceOptions } from './finite-difference.ts'

/**
 * A 1-D diffusion process dX = mu(X) dt + sigma(X) dW, described for its Fokker-Planck equation
 * p_t = -(mu p)_x + (D p)_xx with D = sigma^2 / 2.
 */
export interface DiffusionProcess {
  readonly drift: (x: number) => number
  /** sigma(x) (the diffusion coefficient is sigma^2 / 2). */
  readonly sigma: (x: number) => number
}

/** The Bernoulli function B(z) = z / (e^z - 1), with B(0) = 1. */
function bernoulli(z: number): number {
  if (Math.abs(z) < 1e-8) return 1 - z / 2
  return z / Math.expm1(z)
}

/** A finite-volume discretisation on N cells of [a, b]: dp/dt = G p with zero-flux walls. */
export interface FokkerPlanckGrid {
  readonly centres: Float64Array
  readonly dx: number
  /** The generator as rows of (column, value) pairs. */
  readonly rows: readonly (readonly [number, number][])[]
}

/**
 * The Scharfetter-Gummel discretisation of the Fokker-Planck operator p_t = -(mu p)_x + (D p)_xx (the Ito form). The flux
 * mu p - (D p)_x is that of the product q = D p with the drift mu / D, so the flux between cells i and i + 1 is
 * (1/dx) [B(-P) D_i p_i - B(P) D_{i+1} p_{i+1}] with the cell Peclet number P = mu dx / D at the face, D_i the
 * diffusion at the cell centres and the Bernoulli function B. Exponential fitting keeps densities positive and makes the
 * discrete stationary state exact (that of {@link stationaryDensity}, exp(int mu / D) / D) for coefficients that vary
 * with x as well as for constant ones; zero flux at the walls conserves mass exactly. (Taking the flux as
 * mu p - D p_x, which differs by the drift D' and is right only for constant sigma, moved the mean of a driftless
 * geometric Brownian motion from 1 to 1.5.)
 *
 * @param process - Drift and sigma.
 * @param domain - [a, b].
 * @param cells - Number of cells.
 * @returns Cell centres and the generator G (dp/dt = G p).
 * @throws OmaiError with code `value` for fewer than two cells or a vanishing diffusion at a face or a cell centre.
 * @concept fokker-planck
 * @example
 * ```ts
 * import { scharfetterGummel } from 'omai-engine/dynamics/pde'
 * scharfetterGummel({ drift: (x) => -x, sigma: () => 1 }, [-3, 3], 10).centres.length // => 10
 * ```
 */
export function scharfetterGummel(
  process: DiffusionProcess,
  domain: readonly [number, number],
  cells: number,
): FokkerPlanckGrid {
  if (!Number.isInteger(cells) || cells < 2) throw new OmaiError('value', 'scharfetterGummel: at least two cells')
  const [a, b] = domain
  const dx = (b - a) / cells
  const centres = Float64Array.from({ length: cells }, (_, i) => a + (i + 0.5) * dx)
  const diffusion = (x: number): number => 0.5 * process.sigma(x) ** 2
  const rows: [number, number][][] = Array.from({ length: cells }, () => [])
  for (let i = 0; i < cells - 1; i++) {
    const xf = a + (i + 1) * dx
    const D = diffusion(xf)
    if (!(D > 0)) throw new OmaiError('value', `scharfetterGummel: the diffusion vanishes at x = ${xf}`)
    const left = diffusion(centres[i] ?? 0)
    const right = diffusion(centres[i + 1] ?? 0)
    if (!(left > 0 && right > 0))
      throw new OmaiError('value', `scharfetterGummel: the diffusion vanishes at x = ${centres[left > 0 ? i + 1 : i]}`)
    const P = (process.drift(xf) * dx) / D
    // Flux J = c_left p_i - c_right p_{i+1}, of q = D p; cell i loses J / dx, cell i + 1 gains it.
    const cl = (left / dx) * bernoulli(-P)
    const cr = (right / dx) * bernoulli(P)
    rows[i]?.push([i, -cl / dx], [i + 1, cr / dx])
    rows[i + 1]?.push([i, cl / dx], [i + 1, -cr / dx])
  }
  return { centres, dx, rows }
}

/** Options of {@link fokkerPlanck}. */
export interface FokkerPlanckOptions extends PdeTraceOptions {
  readonly dt: number
  readonly tEnd: number
  /** 1 backward Euler (default, positivity preserving), 0.5 Crank-Nicolson. */
  readonly theta?: number
  readonly every?: number
}

/** The result of {@link fokkerPlanck}. */
export interface DensityEvolution {
  readonly t: readonly number[]
  readonly x: Float64Array
  /** Densities `[nt, cells]` (each integrates to the initial mass). */
  readonly p: Tensor
  readonly mean: readonly number[]
  readonly variance: readonly number[]
}

function assemble(grid: FokkerPlanckGrid, alpha: number, beta: number): ReturnType<typeof sparseLu> {
  const n = grid.centres.length
  const r: number[] = []
  const c: number[] = []
  const v: number[] = []
  for (let i = 0; i < n; i++) {
    r.push(i)
    c.push(i)
    v.push(alpha)
    for (const [j, w] of grid.rows[i] ?? []) {
      r.push(i)
      c.push(j)
      v.push(beta * w)
    }
  }
  return sparseLu(n, r, c, v)
}

function applyGenerator(grid: FokkerPlanckGrid, p: Float64Array): Float64Array {
  const out = new Float64Array(p.length)
  grid.rows.forEach((row, i) => {
    let s = 0
    for (const [j, w] of row) s += w * (p[j] ?? 0)
    out[i] = s
  })
  return out
}

function moments(x: Float64Array, p: Float64Array, dx: number): { mean: number; variance: number } {
  let m0 = 0
  let m1 = 0
  let m2 = 0
  for (let i = 0; i < p.length; i++) {
    const w = (p[i] ?? 0) * dx
    m0 += w
    m1 += w * (x[i] ?? 0)
    m2 += w * (x[i] ?? 0) ** 2
  }
  const mean = m1 / m0
  return { mean, variance: m2 / m0 - mean * mean }
}

/** The state of {@link fokkerPlanckAlgorithm}. */
export interface FokkerPlanckState {
  /** Steps taken. */
  readonly step: number
  /** The time reached and the density on the cells there. */
  readonly t: number
  readonly p: Float64Array
  /** The snapshots kept (every n-th step and the last). */
  readonly ts: readonly number[]
  readonly ps: readonly Float64Array[]
}

/** The paths {@link fokkerPlanckAlgorithm} logs, as a type. */
export type FokkerPlanckPath = 'pde/t' | 'pde/density' | 'pde/mean' | 'pde/variance' | 'pde/mass' | 'pde/entropy'

/**
 * What {@link fokkerPlanckAlgorithm} logs, by path: the time, the density on the cells, its mean and variance, its total
 * probability (conserved) and its differential entropy -int p ln p.
 */
export const fokkerPlanckContract: Contract<FokkerPlanckState, FokkerPlanckPath> = defineContract({
  'pde/t': scalar({ description: 'the time reached' }),
  'pde/density': tensor({ role: 'state', shape: ['cell'], description: 'the density on the cells' }),
  'pde/mean': scalar({ description: 'the mean of the density' }),
  'pde/variance': scalar({ description: 'the variance of the density' }),
  'pde/mass': scalar({ description: 'the total probability' }),
  'pde/entropy': scalar({ description: 'the differential entropy -int p ln p' }),
})

function entropy(p: Float64Array, dx: number): number {
  let h = 0
  for (const v of p) if (v > 0) h -= v * Math.log(v) * dx
  return h
}

/** What {@link fokkerPlanckAlgorithm} writes. */
export interface FokkerPlanckChannels {
  readonly t: RealSteps
  readonly mean: RealSteps
  readonly variance: RealSteps
  readonly mass: RealSteps
  readonly 'pde/t': RealSteps
  readonly 'pde/mean': RealSteps
  readonly 'pde/variance': RealSteps
  readonly 'pde/mass': RealSteps
  readonly 'pde/entropy': RealSteps
  readonly p: TensorSteps<'float64'>
  readonly 'pde/density': TensorSteps<'float64'>
}

/**
 * The channels of {@link fokkerPlanckAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { fokkerPlanckChannels } from 'omai-engine/dynamics/pde'
 * Object.keys(fokkerPlanckChannels).length // => 11
 * ```
 */
export const fokkerPlanckChannels: ChannelTable<FokkerPlanckChannels> = {
  t: stepChannels.real('time'),
  mean: stepChannels.real('mean'),
  variance: stepChannels.real('variance'),
  mass: stepChannels.real('total probability'),
  'pde/t': stepChannels.real(fokkerPlanckContract['pde/t'].description),
  'pde/mean': stepChannels.real(fokkerPlanckContract['pde/mean'].description),
  'pde/variance': stepChannels.real(fokkerPlanckContract['pde/variance'].description),
  'pde/mass': stepChannels.real(fokkerPlanckContract['pde/mass'].description),
  'pde/entropy': stepChannels.real(fokkerPlanckContract['pde/entropy'].description),
  p: stepChannels.float64('the density on the cells', 'cell'),
  'pde/density': stepChannels.float64(fokkerPlanckContract['pde/density'].description, 'cell'),
}

/**
 * Evolve a probability density under the Fokker-Planck equation of a 1-D diffusion as a steppable algorithm, with the
 * Scharfetter-Gummel discretisation and the theta method (backward Euler by default: positive and mass conserving). A traced algorithm
 * with the mean, variance and mass per step.
 *
 * @param process - Drift and sigma.
 * @param p0 - The initial density on the cell centres (or a function of x).
 * @param domain - [a, b] (wide enough that the density vanishes at the walls).
 * @param cells - Number of cells.
 * @param options - Step, final time, theta and thinning.
 * @returns The algorithm; it is done after the last step. It logs the paths of {@link fokkerPlanckContract}.
 * @concept fokker-planck
 * @index algorithm Fokker-Planck evolution of a density.
 * @example
 * ```ts
 * import { fokkerPlanckAlgorithm } from 'omai-engine/dynamics/pde'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const alg = fokkerPlanckAlgorithm({ drift: (x) => -x, sigma: () => 1 }, (x) => Math.exp(-((x - 1) ** 2) / 0.02), [-4, 4], 100, { dt: 0.05, tEnd: 0.5 })
 * runAlgorithm(alg, { maxSteps: 10 }).state.step // => 10
 * ```
 */
export function fokkerPlanckAlgorithm(
  process: DiffusionProcess,
  p0: ArrayLike<number> | ((x: number) => number),
  domain: readonly [number, number],
  cells: number,
  options: FokkerPlanckOptions,
): Algorithm<FokkerPlanckState, FokkerPlanckPath> {
  const grid = scharfetterGummel(process, domain, cells)
  const x = grid.centres
  const start = typeof p0 === 'function' ? Float64Array.from(x, (v) => p0(v)) : Float64Array.from(p0)
  if (start.length !== cells) throw new OmaiError('value', `fokkerPlanck: give ${cells} initial densities`)
  // Normalise to a probability density.
  const mass0 = start.reduce((s, v) => s + v * grid.dx, 0)
  if (!(mass0 > 0)) throw new OmaiError('value', 'fokkerPlanck: the initial density has no mass')
  for (let i = 0; i < cells; i++) start[i] = (start[i] ?? 0) / mass0
  const theta = options.theta ?? 1
  const dt = options.dt
  if (!(dt > 0)) throw new OmaiError('value', 'fokkerPlanck: dt must be positive')
  const lu = assemble(grid, 1, -theta * dt)
  const steps = Math.ceil(options.tEnd / dt - 1e-9)
  const every = Math.max(1, options.every ?? 1)
  return {
    name: 'fokker-planck',
    config: { cells, dt, theta, tEnd: options.tEnd, steps },
    schema: withContract(
      channels({
        metrics: {
          t: { description: fokkerPlanckChannels.t.description },
          mean: { description: fokkerPlanckChannels.mean.description },
          variance: { description: fokkerPlanckChannels.variance.description },
          mass: { description: fokkerPlanckChannels.mass.description },
        },
        tensors: { p: { role: 'state', description: fokkerPlanckChannels.p.description, shape: ['cell'] } },
      }),
      fokkerPlanckContract,
    ),
    init: () => ({ step: 0, p: start, t: 0, ts: [0], ps: [start] }),
    step: (s, ctx) => {
      const gp = applyGenerator(grid, s.p)
      const rhs = Float64Array.from(s.p, (v, i) => v + (1 - theta) * dt * (gp[i] ?? 0))
      const p = sparseLuSolve(lu, rhs)
      const t = ctx.t + 1 === steps ? options.tEnd : s.t + dt
      const keep = (ctx.t + 1) % every === 0 || ctx.t + 1 === steps
      if (ctx.wants('pde/t')) ctx.log('pde/t', t)
      if (ctx.wants('pde/density')) ctx.log('pde/density', p)
      if (ctx.wants('pde/mean') || ctx.wants('pde/variance')) {
        const m = moments(x, p, grid.dx)
        if (ctx.wants('pde/mean')) ctx.log('pde/mean', m.mean)
        if (ctx.wants('pde/variance')) ctx.log('pde/variance', m.variance)
      }
      if (ctx.wants('pde/mass'))
        ctx.log(
          'pde/mass',
          p.reduce((acc, v) => acc + v * grid.dx, 0),
        )
      if (ctx.wants('pde/entropy')) ctx.log('pde/entropy', entropy(p, grid.dx))
      return { step: s.step + 1, p, t, ts: keep ? [...s.ts, t] : s.ts, ps: keep ? [...s.ps, p] : s.ps }
    },
    done: (s) => (s.step >= steps ? 'completed' : undefined),
    reason: (_s, _t, status) => (status === 'completed' ? `the end time ${options.tEnd} was reached` : undefined),
    observe: (s): ObservationOf<FokkerPlanckChannels> => {
      const m = moments(x, s.p, grid.dx)
      return {
        metrics: { t: s.t, mean: m.mean, variance: m.variance, mass: s.p.reduce((a, v) => a + v * grid.dx, 0) },
        tensors: { p: { role: 'state', value: s.p } },
      }
    },
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as FokkerPlanckState,
  }
}

/**
 * Evolve a probability density under the Fokker-Planck equation of a 1-D diffusion with the Scharfetter-Gummel
 * discretisation and the theta method (backward Euler by default: positive and mass conserving). A traced algorithm
 * with the mean, variance and mass per step.
 *
 * @param process - Drift and sigma.
 * @param p0 - The initial density on the cell centres (or a function of x).
 * @param domain - [a, b] (wide enough that the density vanishes at the walls).
 * @param cells - Number of cells.
 * @param options - Step, final time, theta and thinning.
 * @returns Densities with their moments.
 * @concept fokker-planck
 * @index function Evolve a density under the Fokker-Planck equation.
 * @example
 * ```ts
 * import { fokkerPlanck } from 'omai-engine/dynamics/pde'
 * // Ornstein-Uhlenbeck dX = -X dt + dW from a point mass near 1: the mean decays as e^{-t}.
 * const ev = fokkerPlanck({ drift: (x) => -x, sigma: () => 1 }, (x) => Math.exp(-((x - 1) ** 2) / 0.02), [-4, 4], 200, { dt: 0.01, tEnd: 1 })
 * Math.abs((ev.mean.at(-1) ?? 0) - Math.exp(-1)) < 1e-2 // => true
 * ```
 */
export function fokkerPlanck(
  process: DiffusionProcess,
  p0: ArrayLike<number> | ((x: number) => number),
  domain: readonly [number, number],
  cells: number,
  options: FokkerPlanckOptions,
): DensityEvolution {
  const { centres: x, dx } = scharfetterGummel(process, domain, cells)
  const steps = Math.ceil(options.tEnd / options.dt - 1e-9)
  const algorithm = fokkerPlanckAlgorithm(process, p0, domain, cells, options)
  const run = runAlgorithm(algorithm, { maxSteps: steps, ...options })
  const flat = new Float64Array(run.state.ps.length * cells)
  run.state.ps.forEach((p, i) => {
    flat.set(p, i * cells)
  })
  const ms = run.state.ps.map((p) => moments(x, p, dx))
  return {
    t: [...run.state.ts],
    x,
    p: fromStorage(flat, [run.state.ps.length, cells], 'float64'),
    mean: ms.map((m) => m.mean),
    variance: ms.map((m) => m.variance),
  }
}

/**
 * The stationary density of a 1-D diffusion with reflecting walls: p(x) proportional to exp(int mu / D) / D with
 * D = sigma^2 / 2, by cumulative trapezoidal quadrature on a fine grid and normalisation (the zero-flux solution).
 *
 * @param process - Drift and sigma.
 * @param domain - [a, b].
 * @param n - Grid points (default 401).
 * @returns The grid and the normalised density.
 * @concept fokker-planck
 * @index function The stationary density of a 1-D diffusion with reflecting walls.
 * @example
 * ```ts
 * import { stationaryDensity } from 'omai-engine/dynamics/pde'
 * // OU with theta = 1, sigma = 1: N(0, 1/2), density 1/sqrt(pi) at 0.
 * const s = stationaryDensity({ drift: (x) => -x, sigma: () => 1 }, [-6, 6], 401)
 * Math.abs((s.p[200] ?? 0) - 1 / Math.sqrt(Math.PI)) < 1e-4 // => true
 * ```
 */
export function stationaryDensity(
  process: DiffusionProcess,
  domain: readonly [number, number],
  n = 401,
): { readonly x: Float64Array; readonly p: Float64Array } {
  const [a, b] = domain
  const x = Float64Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1))
  const ratio = Float64Array.from(x, (v) => process.drift(v) / (0.5 * process.sigma(v) ** 2))
  const phi = new Float64Array(n)
  for (let i = 1; i < n; i++)
    phi[i] = (phi[i - 1] ?? 0) + 0.5 * ((ratio[i] ?? 0) + (ratio[i - 1] ?? 0)) * ((x[i] ?? 0) - (x[i - 1] ?? 0))
  let top = Number.NEGATIVE_INFINITY
  for (const v of phi) top = Math.max(top, v)
  const p = Float64Array.from(x, (v, i) => Math.exp((phi[i] ?? 0) - top) / (0.5 * process.sigma(v) ** 2))
  let mass = 0
  for (let i = 1; i < n; i++) mass += 0.5 * ((p[i] ?? 0) + (p[i - 1] ?? 0)) * ((x[i] ?? 0) - (x[i - 1] ?? 0))
  for (let i = 0; i < n; i++) p[i] = (p[i] ?? 0) / mass
  return { x, p }
}

/**
 * The stationary density of the discrete Scharfetter-Gummel generator: the normalised null vector of G (one equation
 * replaced by the normalisation sum p dx = 1).
 *
 * @param process - Drift and sigma.
 * @param domain - [a, b].
 * @param cells - Number of cells.
 * @returns Cell centres and the density.
 * @concept fokker-planck
 * @example
 * ```ts
 * import { stationaryDensityDiscrete } from 'omai-engine/dynamics/pde'
 * const s = stationaryDensityDiscrete({ drift: (x) => -x, sigma: () => 1 }, [-6, 6], 120)
 * Math.abs(s.p.reduce((a, v) => a + v * 0.1, 0) - 1) < 1e-12 // => true
 * ```
 */
export function stationaryDensityDiscrete(
  process: DiffusionProcess,
  domain: readonly [number, number],
  cells: number,
): { readonly x: Float64Array; readonly p: Float64Array } {
  const grid = scharfetterGummel(process, domain, cells)
  const r: number[] = []
  const c: number[] = []
  const v: number[] = []
  for (let i = 0; i < cells - 1; i++) {
    for (const [j, w] of grid.rows[i] ?? []) {
      r.push(i)
      c.push(j)
      v.push(w)
    }
  }
  for (let j = 0; j < cells; j++) {
    r.push(cells - 1)
    c.push(j)
    v.push(grid.dx)
  }
  const rhs = new Float64Array(cells)
  rhs[cells - 1] = 1
  return { x: grid.centres, p: sparseLuSolve(sparseLu(cells, r, c, v), rhs) }
}
