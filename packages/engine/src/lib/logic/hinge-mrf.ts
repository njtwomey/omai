/**
 * Hinge-loss Markov random fields, the model of probabilistic soft logic: MAP inference over truth values in [0, 1] that
 * minimises a weighted sum of hinge potentials `w max(0, l(y))^p` (p = 1 or 2, l linear in y), optionally with linear
 * equality constraints. It is a linear program for linear hinges and a convex quadratic program for squared ones, solved
 * exactly by the library's interior-point methods (one slack per potential), or by the consensus ADMM of Bach et al.
 * (2017), which gives each potential a local copy of its variables with a closed-form update and so scales to large
 * groundings; the ADMM is a traced `Algorithm`.
 */

import { type Json, OmaiError } from '../base/index.ts'
import { linprog, linprogInteriorPoint, qpInteriorPoint, quadprog } from '../optim/index.ts'
import {
  add,
  concat,
  diag,
  full,
  mul,
  ones,
  reshape,
  scatterAdd,
  sub,
  type TensorLike,
  tensor,
  toFlat,
  toVector,
  type Value,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  type ObservationOf,
  type RealSteps,
  type RunOptions,
  runAlgorithm,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'

/** One ground hinge potential: `weight * max(0, constant + sum coefficient * y[index]) ^ (squared ? 2 : 1)`. */
export interface HingePotential {
  readonly weight: number
  readonly constant: number
  /** The variables of the linear function and their coefficients. */
  readonly terms: readonly (readonly [index: number, coefficient: number])[]
  readonly squared: boolean
  /** A name for readouts, such as the ground rule the potential came from. */
  readonly label?: string
}

/** A linear equality constraint: `constant + sum coefficient * y[index] = 0`. */
export interface HingeEquality {
  readonly terms: readonly (readonly [index: number, coefficient: number])[]
  readonly constant: number
}

/** Options of {@link hingeMrfMap}. */
export interface HingeMrfOptions {
  /** Linear equality constraints on the truth values. */
  readonly equalities?: readonly HingeEquality[]
  /** `'interior'` (default): the library's interior-point LP or QP, exact; `'admm'`: consensus ADMM, for large groundings. */
  readonly solver?: 'interior' | 'admm'
  /** ADMM: the penalty rho (default 1). */
  readonly rho?: number
  /** ADMM: the iteration cap (default 25000). */
  readonly maxIterations?: number
  /** ADMM: the absolute and relative residual tolerances (default 1e-5 and 1e-3). */
  readonly absoluteTolerance?: number
  readonly relativeTolerance?: number
}

/** The MAP state of a hinge-loss MRF. */
export interface HingeMrfSolution {
  /** The MAP truth values, in [0, 1]. */
  readonly y: number[]
  /** The objective at `y`: the weighted sum of the potentials' distances to satisfaction. */
  readonly objective: number
  /** Each potential's distance to satisfaction, `max(0, l(y))`, at `y`. */
  readonly distances: number[]
}

type Terms = readonly (readonly [index: number, coefficient: number])[]

const linear = (constant: number, terms: Terms, y: ArrayLike<number>): number => {
  let s = constant
  for (const [i, a] of terms) s += a * (y[i] ?? 0)
  return s
}

/**
 * The distances to satisfaction and the objective of a truth assignment. A satisfied potential costs nothing, also
 * when its weight is Infinity (a hard constraint).
 *
 * @param potentials - The potentials.
 * @param y - Truth values.
 * @returns Each potential's `max(0, l(y))` and the weighted sum of their powers.
 * @concept probabilistic-soft-logic
 * @example
 * ```ts
 * import { hingeMrfObjective } from 'omai-engine/logic'
 * // 2 max(0, y0 - y1) ^ 2 at y = (0.9, 0.4) is 2 * 0.25.
 * hingeMrfObjective([{ weight: 2, constant: 0, terms: [[0, 1], [1, -1]], squared: true }], [0.9, 0.4]).objective // => 0.5
 * ```
 */
export function hingeMrfObjective(
  potentials: readonly HingePotential[],
  y: TensorLike,
): { readonly distances: number[]; readonly objective: number } {
  const yFlat = toVector(y, 'hingeMrfObjective')
  const distances = potentials.map((p) => Math.max(0, linear(p.constant, p.terms, yFlat)))
  // Infinity times a distance of 0 would be NaN, so a satisfied potential is left out of the sum.
  const objective = potentials.reduce((s, p, r) => {
    const d = distances[r] as number
    return d === 0 ? s : s + p.weight * (p.squared ? d ** 2 : d)
  }, 0)
  return { distances, objective }
}

/** The dense matrix of rows given as sparse terms, with an extra column per row where `slack` is set. */
function denseRows(
  rows: readonly Terms[],
  width: number,
  slack?: { readonly first: number; readonly value: number },
): Value {
  const indices: number[] = []
  const values: number[] = []
  for (const [r, terms] of rows.entries()) {
    for (const [i, a] of terms) {
      indices.push(r * width + i)
      values.push(a)
    }
    if (slack !== undefined) {
      indices.push(r * width + slack.first + r)
      values.push(slack.value)
    }
  }
  return reshape(scatterAdd([rows.length * width], indices, values, 0), [rows.length, width])
}

/** The exact solution through the library's interior-point LP or QP: one slack per potential. */
function solveInterior(
  n: number,
  potentials: readonly HingePotential[],
  equalities: readonly HingeEquality[],
): number[] {
  const m = potentials.length
  const width = n + m
  const aUb = denseRows(
    potentials.map((p) => p.terms),
    width,
    { first: n, value: -1 },
  )
  const bUb = tensor(potentials.map((p) => -p.constant))
  const eq =
    equalities.length > 0
      ? {
          aEq: denseRows(
            equalities.map((e) => e.terms),
            width,
          ),
          bEq: tensor(equalities.map((e) => -e.constant)),
        }
      : {}
  const bounds = [
    ...Array.from({ length: n }, (): [number, number | null] => [0, 1]),
    ...Array.from({ length: m }, (): [number, number | null] => [0, null]),
  ]
  const weight = tensor(potentials.map((p) => p.weight))
  const square = tensor(potentials.map((p) => (p.squared ? 1 : 0)))
  if (potentials.some((p) => p.squared)) {
    // The squared slacks have curvature 2 w; a tiny ridge on the rest keeps the interior-point steps well posed.
    const ridge = 1e-9
    const curvature = add(ridge, mul(square, sub(mul(2, weight), ridge)))
    const P = diag(concat([full([n], ridge), curvature], 0))
    const q = concat([zeros([n]), mul(weight, sub(1, square))], 0)
    const ub = concat([ones([n]), full([m], Number.POSITIVE_INFINITY)], 0)
    return toFlat(
      quadprog(
        { P, q, G: aUb, h: bUb, ...(equalities.length > 0 ? { A: eq.aEq, b: eq.bEq } : {}), lb: zeros([width]), ub },
        { method: qpInteriorPoint },
      ).x,
    )
  }
  return toFlat(
    linprog(
      {
        c: concat([zeros([n]), weight], 0),
        aUb,
        bUb,
        ...(equalities.length > 0 ? { aEq: eq.aEq, bEq: eq.bEq } : {}),
        bounds,
      },
      { method: linprogInteriorPoint },
    ).x,
  )
}

/** A potential or constraint as its local problem: variables, coefficients and the kind of update. */
interface Local {
  readonly index: Int32Array
  readonly coefficient: Float64Array
  readonly constant: number
  readonly weight: number
  readonly kind: 'hinge' | 'squared' | 'equality'
}

function localOf(terms: Terms, constant: number, weight: number, kind: Local['kind']): Local {
  const merged = new Map<number, number>()
  for (const [i, a] of terms) merged.set(i, (merged.get(i) ?? 0) + a)
  const entries = [...merged].filter(([, a]) => a !== 0)
  return {
    index: Int32Array.from(entries, ([i]) => i),
    coefficient: Float64Array.from(entries, ([, a]) => a),
    constant,
    weight,
    kind,
  }
}

/** The state of the consensus ADMM. */
export interface HingeMrfAdmmState {
  /** The consensus truth values. */
  readonly z: readonly number[]
  /** The local copies of each potential's variables. */
  readonly x: readonly (readonly number[])[]
  /** The scaled multipliers of each copy. */
  readonly u: readonly (readonly number[])[]
  readonly iteration: number
  /** The primal residual (the copies' distance from the consensus) and the dual residual. */
  readonly primal: number
  readonly dual: number
  readonly objective: number
  readonly converged: boolean
}

/** What {@link hingeMrfAdmmAlgorithm} writes. */
export interface HingeMrfAdmmChannels {
  readonly objective: RealSteps
  readonly primal: RealSteps
  readonly dual: RealSteps
  readonly truth: TensorSteps<'float64'>
}

/**
 * The channels of {@link hingeMrfAdmmAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { hingeMrfAdmmChannels } from 'omai-engine/logic'
 * Object.keys(hingeMrfAdmmChannels) // => ['objective', 'primal', 'dual', 'truth']
 * ```
 */
export const hingeMrfAdmmChannels: ChannelTable<HingeMrfAdmmChannels> = {
  objective: stepChannels.real('the weighted sum of distances to satisfaction at the consensus', 'lower'),
  primal: stepChannels.real('primal residual: how far the local copies are from the consensus', 'lower'),
  dual: stepChannels.real('dual residual: how far the consensus moved, scaled by rho', 'lower'),
  truth: stepChannels.float64('the consensus truth values', 'atoms'),
}

/**
 * The consensus ADMM of Bach et al. (2017) for a hinge-loss MRF, one iteration per step. Each potential and constraint
 * keeps a copy of its own variables; a step updates every copy in closed form (the proximal step of one hinge, a
 * shift along its gradient or a projection onto its hyperplane), sets the consensus to the clipped average of the copies
 * and their multipliers, and updates the multipliers. It stops when the primal and dual residuals are within the
 * absolute and relative tolerances.
 *
 * @param n - The number of unknown truth values.
 * @param potentials - The hinge potentials.
 * @param options - Equalities, rho, tolerances and the start `y0` (default one half).
 * @returns The algorithm.
 * @throws OmaiError with code `value` for a negative weight or an index outside [0, n).
 * @concept probabilistic-soft-logic
 * @index algorithm Consensus ADMM for hinge-loss MRF MAP inference.
 * @example
 * ```ts
 * import { hingeMrfAdmmAlgorithm } from 'omai-engine/logic'
 * hingeMrfAdmmAlgorithm(1, [{ weight: 1, constant: -0.5, terms: [[0, 1]], squared: false }]).name // => 'hinge-mrf-admm'
 * ```
 */
export function hingeMrfAdmmAlgorithm(
  n: number,
  potentials: readonly HingePotential[],
  options: HingeMrfOptions & { readonly y0?: number } = {},
): Algorithm<HingeMrfAdmmState, keyof HingeMrfAdmmChannels> {
  const rho = options.rho ?? 1
  const absolute = options.absoluteTolerance ?? 1e-5
  const relative = options.relativeTolerance ?? 1e-3
  if (!(rho > 0)) throw new OmaiError('value', 'hingeMrfAdmmAlgorithm: rho must be positive')
  const locals: Local[] = [
    ...potentials.map((p) => {
      if (!(p.weight >= 0))
        throw new OmaiError('value', 'hingeMrfAdmmAlgorithm: potential weights must be non-negative')
      return localOf(p.terms, p.constant, p.weight, p.squared ? 'squared' : 'hinge')
    }),
    ...(options.equalities ?? []).map((e) => localOf(e.terms, e.constant, 0, 'equality')),
  ]
  const copies = new Int32Array(n)
  let total = 0
  for (const l of locals) {
    for (const i of l.index) {
      if (!(i >= 0 && i < n)) throw new OmaiError('value', `hingeMrfAdmmAlgorithm: variable ${i} is outside [0, ${n})`)
      copies[i] = (copies[i] ?? 0) + 1
    }
    total += l.index.length
  }
  const y0 = options.y0 ?? 0.5
  const local = (l: Local, v: Float64Array): Float64Array => {
    let value = l.constant
    let norm2 = 0
    for (const [k, a] of l.coefficient.entries()) {
      value += a * (v[k] as number)
      norm2 += a * a
    }
    if (norm2 === 0) return v
    let t: number
    if (l.kind === 'equality') t = value / norm2
    else if (value <= 0) return v
    else if (l.kind === 'squared') t = (2 * l.weight * value) / (rho + 2 * l.weight * norm2)
    else {
      const step = l.weight / rho
      t = value - step * norm2 >= 0 ? step : value / norm2
    }
    const out = new Float64Array(v)
    for (const [k] of l.index.entries()) out[k] = (v[k] as number) - t * (l.coefficient[k] as number)
    return out
  }
  const objectiveOf = (z: readonly number[]): number => hingeMrfObjective(potentials, z).objective
  const empty = (): number[][] => locals.map((l) => Array.from({ length: l.index.length }, () => 0))
  return {
    name: 'hinge-mrf-admm',
    config: { variables: n, potentials: potentials.length, rho, absolute, relative } as Json,
    schema: channels({
      metrics: {
        objective: {
          description: hingeMrfAdmmChannels.objective.description,
          direction: 'lower',
          quantity: 'objective',
        },
        primal: { description: hingeMrfAdmmChannels.primal.description, direction: 'lower' },
        dual: { description: hingeMrfAdmmChannels.dual.description, direction: 'lower' },
      },
      tensors: { truth: { role: 'param', description: hingeMrfAdmmChannels.truth.description, shape: ['atoms'] } },
    }),
    init: () => {
      const z = Array.from({ length: n }, () => y0)
      return {
        z,
        x: locals.map((l) => Array.from(l.index, (i) => z[i] as number)),
        u: empty(),
        iteration: 0,
        primal: Number.POSITIVE_INFINITY,
        dual: Number.POSITIVE_INFINITY,
        objective: objectiveOf(z),
        converged: false,
      }
    },
    step: (s) => {
      const x = locals.map((l, j) => {
        const v = Float64Array.from(l.index, (i, k) => (s.z[i] as number) - ((s.u[j] as number[])[k] as number))
        return Array.from(local(l, v))
      })
      const sums = new Float64Array(n)
      for (const [j, l] of locals.entries())
        for (const [k, i] of l.index.entries())
          sums[i] = (sums[i] ?? 0) + ((x[j] as number[])[k] as number) + ((s.u[j] as number[])[k] as number)
      const z = Array.from({ length: n }, (_, i) =>
        (copies[i] as number) === 0
          ? (s.z[i] as number)
          : Math.min(1, Math.max(0, (sums[i] as number) / (copies[i] as number))),
      )
      let primal2 = 0
      let xNorm2 = 0
      let zNorm2 = 0
      let uNorm2 = 0
      const u = locals.map((l, j) =>
        Array.from(l.index, (i, k) => {
          const xi = (x[j] as number[])[k] as number
          const r = xi - (z[i] as number)
          primal2 += r * r
          xNorm2 += xi * xi
          zNorm2 += (z[i] as number) ** 2
          const next = ((s.u[j] as number[])[k] as number) + r
          uNorm2 += next * next
          return next
        }),
      )
      let dual2 = 0
      for (let i = 0; i < n; i++) dual2 += (copies[i] as number) * ((z[i] as number) - (s.z[i] as number)) ** 2
      const primal = Math.sqrt(primal2)
      const dual = rho * Math.sqrt(dual2)
      const scale = Math.sqrt(total)
      const converged =
        primal <= scale * absolute + relative * Math.max(Math.sqrt(xNorm2), Math.sqrt(zNorm2)) &&
        dual <= scale * absolute + relative * rho * Math.sqrt(uNorm2)
      return { z, x, u, iteration: s.iteration + 1, primal, dual, objective: objectiveOf(z), converged }
    },
    // A potential with a coefficient that is not a number would otherwise be iterated to the budget.
    done: (s) =>
      Number.isNaN(s.objective) || Number.isNaN(s.primal) ? 'diverged' : s.converged ? 'converged' : undefined,
    observe: (s): ObservationOf<HingeMrfAdmmChannels> => ({
      metrics: {
        objective: s.objective,
        // No residual is measured before the first iteration.
        ...(s.iteration === 0 ? {} : { primal: s.primal, dual: s.dual }),
      },
      tensors: { truth: { role: 'param', value: [...s.z] } },
    }),
    serialise: (s) =>
      ({
        ...s,
        primal: Number.isFinite(s.primal) ? s.primal : -1,
        dual: Number.isFinite(s.dual) ? s.dual : -1,
      }) as unknown as Json,
    deserialise: (j) => {
      const s = j as unknown as HingeMrfAdmmState
      return {
        ...s,
        primal: s.primal < 0 ? Number.POSITIVE_INFINITY : s.primal,
        dual: s.dual < 0 ? Number.POSITIVE_INFINITY : s.dual,
      }
    },
  }
}

/**
 * MAP inference in a hinge-loss Markov random field over `n` unknown truth values in [0, 1]: minimise the weighted sum of
 * the hinge potentials subject to the equalities. By default a linear program (all hinges linear) or a convex quadratic
 * program (some squared) with one slack per potential, solved by the library's interior-point methods; with
 * `solver: 'admm'` the consensus ADMM of {@link hingeMrfAdmmAlgorithm}, for large groundings (accurate to its
 * tolerances, not to machine precision).
 *
 * @param n - The number of unknown truth values.
 * @param potentials - The hinge potentials.
 * @param options - Equalities, the solver and the ADMM settings (plus run options for the ADMM trace).
 * @returns The MAP truth values, the objective and each potential's distance to satisfaction.
 * @throws OmaiError with code `value` for a negative weight or an index outside [0, n).
 * @concept probabilistic-soft-logic
 * @index function MAP inference in a hinge-loss Markov random field by LP, QP or consensus ADMM.
 * @example
 * ```ts
 * import { hingeMrfMap } from 'omai-engine/logic'
 * // Minimise 2 max(0, y0 - 0.2) + max(0, 0.7 - y0): the heavier hinge wins, so y0 = 0.2.
 * const r = hingeMrfMap(1, [
 *   { weight: 2, constant: -0.2, terms: [[0, 1]], squared: false },
 *   { weight: 1, constant: 0.7, terms: [[0, -1]], squared: false },
 * ])
 * [Math.round(r.y[0] * 1e6) / 1e6, Math.round(r.objective * 1e6) / 1e6] // => [0.2, 0.5]
 * ```
 */
export function hingeMrfMap(
  n: number,
  potentials: readonly HingePotential[],
  options: HingeMrfOptions & Partial<Pick<RunOptions, 'tracer' | 'policy' | 'parent' | 'runId'>> = {},
): HingeMrfSolution {
  for (const p of potentials) {
    if (!(p.weight >= 0)) throw new OmaiError('value', 'hingeMrfMap: potential weights must be non-negative')
    for (const [i] of p.terms)
      if (!(Number.isInteger(i) && i >= 0 && i < n))
        throw new OmaiError('value', `hingeMrfMap: variable ${i} is outside [0, ${n})`)
  }
  const equalities = options.equalities ?? []
  let y: number[]
  if (n === 0) y = []
  else if ((options.solver ?? 'interior') === 'admm') {
    const { tracer, policy, parent, runId, maxIterations } = options
    const { state } = runAlgorithm(hingeMrfAdmmAlgorithm(n, potentials, options), {
      ...(tracer === undefined ? {} : { tracer }),
      ...(policy === undefined ? {} : { policy }),
      ...(parent === undefined ? {} : { parent }),
      ...(runId === undefined ? {} : { runId }),
      maxSteps: maxIterations ?? 25000,
    })
    y = [...state.z]
  } else y = solveInterior(n, potentials, equalities).slice(0, n)
  y = y.map((v) => Math.min(1, Math.max(0, v)))
  return { y, ...hingeMrfObjective(potentials, y) }
}
