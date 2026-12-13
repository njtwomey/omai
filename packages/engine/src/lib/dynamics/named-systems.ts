/**
 * Named dynamical systems as vector fields for the ODE solvers and the phase-portrait tools: predator and prey
 * (Lotka-Volterra), the Lorenz, Rossler and Thomas attractors, the Van der Pol oscillator, a damped pendulum, the SIR
 * epidemic and the double pendulum. Each is
 * written in tensor operations, so a field can be differentiated (Jacobians, fixed points) as well as integrated, and
 * comes with a start, a time span that shows its behaviour and the names of its components.
 */

import { add, mul, neg, sin, split, stack, sub, sum, type Value } from '../tensor/index.ts'
import { doublePendulumField } from './mechanics.ts'
import type { OdeVectorField } from './ode/problem.ts'

/** The components of a state vector, as scalars: one split, so a gradient through them is one concatenation. */
const components = (y: Value): Value[] => split(y, y.shape[0] ?? 1).map((c) => sum(c))

/** The parameters of {@link lotkaVolterraField}. */
export interface LotkaVolterraParameters {
  /** The prey's growth rate (default 1). */
  readonly alpha?: number
  /** How fast predators eat prey (default 0.1). */
  readonly beta?: number
  /** How fast eating turns into new predators (default 0.075). */
  readonly delta?: number
  /** The predators' death rate (default 1.5). */
  readonly gamma?: number
}

/**
 * The Lotka-Volterra predator and prey equations on `(prey, predators)`: `x' = alpha x - beta x y` and
 * `y' = delta x y - gamma y`. Solutions circle the equilibrium `(gamma / delta, alpha / beta)` and conserve
 * `delta x - gamma ln x + beta y - alpha ln y`.
 *
 * @param parameters - The four rates.
 * @returns The vector field.
 * @index function Lotka-Volterra predator-prey vector field.
 * @example
 * ```ts
 * import { lotkaVolterraField } from 'omai-engine/dynamics'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * toFlat(lotkaVolterraField()(0, tensor([20, 10]))) // => [0, 0]
 * ```
 */
export function lotkaVolterraField(parameters: LotkaVolterraParameters = {}): OdeVectorField {
  const { alpha = 1, beta = 0.1, delta = 0.075, gamma = 1.5 } = parameters
  return (_t, y) => {
    const [x, p] = components(y) as [Value, Value]
    const eaten = mul(x, p)
    return stack([sub(mul(x, alpha), mul(eaten, beta)), sub(mul(eaten, delta), mul(p, gamma))])
  }
}

/** The parameters of {@link lorenzField}. */
export interface LorenzParameters {
  /** The Prandtl number (default 10). */
  readonly sigma?: number
  /** The Rayleigh number (default 28, where the flow is chaotic). */
  readonly rho?: number
  /** The aspect ratio (default 8/3). */
  readonly beta?: number
}

/**
 * The Lorenz equations on `(x, y, z)`: `x' = sigma (y - x)`, `y' = x (rho - z) - y`, `z' = x y - beta z`. At the
 * classic parameters the flow settles on a strange attractor; its divergence is the constant `-(sigma + 1 + beta)`.
 *
 * @param parameters - sigma, rho and beta.
 * @returns The vector field.
 * @index function Lorenz system vector field.
 * @example
 * ```ts
 * import { lorenzField } from 'omai-engine/dynamics'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * toFlat(lorenzField()(0, tensor([1, 1, 1]))) // => [0, 26, -1.6666666666666665]
 * ```
 */
export function lorenzField(parameters: LorenzParameters = {}): OdeVectorField {
  const { sigma = 10, rho = 28, beta = 8 / 3 } = parameters
  return (_t, s) => {
    const [x, y, z] = components(s) as [Value, Value, Value]
    return stack([mul(sub(y, x), sigma), sub(mul(x, sub(rho, z)), y), sub(mul(x, y), mul(z, beta))])
  }
}

/**
 * The Van der Pol oscillator on `(position, velocity)`: `x' = v`, `v' = mu (1 - x^2) v - x`. For `mu > 0` every
 * orbit but the origin is drawn to one limit cycle, which turns from a sine into a relaxation oscillation as `mu` grows.
 *
 * @param mu - The nonlinearity (default 2).
 * @returns The vector field.
 * @index function Van der Pol oscillator vector field.
 * @example
 * ```ts
 * import { vanDerPolField } from 'omai-engine/dynamics'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * toFlat(vanDerPolField(2)(0, tensor([2, 1]))) // => [1, -8]
 * ```
 */
export function vanDerPolField(mu = 2): OdeVectorField {
  return (_t, y) => {
    const [x, v] = components(y) as [Value, Value]
    return stack([v, sub(mul(mul(sub(1, mul(x, x)), v), mu), x)])
  }
}

/** The parameters of {@link dampedPendulumField}. */
export interface DampedPendulumParameters {
  /** Gravity over the length (default 1). */
  readonly gravityOverLength?: number
  /** The drag on the angular velocity (default 0.25). */
  readonly damping?: number
}

/**
 * A damped pendulum on `(angle, angular velocity)`: `theta' = omega`, `omega' = -(g / L) sin theta - c omega`. The
 * downward equilibria `(2 k pi, 0)` are stable spirals and the upward ones `((2 k + 1) pi, 0)` saddles.
 *
 * @param parameters - g over L, and the damping.
 * @returns The vector field.
 * @index function Damped pendulum vector field.
 * @example
 * ```ts
 * import { dampedPendulumField } from 'omai-engine/dynamics'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * toFlat(dampedPendulumField({ gravityOverLength: 1, damping: 0.5 })(0, tensor([0, 2]))) // => [2, -1]
 * ```
 */
export function dampedPendulumField(parameters: DampedPendulumParameters = {}): OdeVectorField {
  const { gravityOverLength = 1, damping = 0.25 } = parameters
  return (_t, y) => {
    const [theta, omega] = components(y) as [Value, Value]
    return stack([omega, sub(neg(mul(sin(theta), gravityOverLength)), mul(omega, damping))])
  }
}

/** The parameters of {@link rosslerField}. */
export interface RosslerParameters {
  /** The spiral's growth in the plane (default 0.2). */
  readonly a?: number
  /** The constant feeding the vertical excursions (default 0.2). */
  readonly b?: number
  /** The threshold of the vertical excursions: the bifurcation parameter (default 5.7, in the chaotic regime). */
  readonly c?: number
}

/**
 * Rossler's attractor on `(x, y, z)`: `x' = -y - z`, `y' = x + a y`, `z' = b + z (x - c)`. A spiral in the plane
 * stretches outwards until `z` kicks it back: the simplest strange attractor (one fold), reached from a period-doubling
 * cascade as `c` grows (a limit cycle near 3, period doubling to chaos by about 4.2, the classic 5.7).
 *
 * @param parameters - a, b and c.
 * @returns The vector field.
 * @concept rossler-attractor
 * @index function Rössler system vector field.
 * @example
 * ```ts
 * import { rosslerField } from 'omai-engine/dynamics'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * toFlat(rosslerField()(0, tensor([1, 1, 1]))) // => [-2, 1.2, -4.5]
 * ```
 */
export function rosslerField(parameters: RosslerParameters = {}): OdeVectorField {
  const { a = 0.2, b = 0.2, c = 5.7 } = parameters
  return (_t, s) => {
    const [x, y, z] = components(s) as [Value, Value, Value]
    return stack([sub(neg(y), z), add(x, mul(y, a)), add(b, mul(z, sub(x, c)))])
  }
}

/**
 * The two equilibria of Rossler's system, `x = (c +- sqrt(c^2 - 4 a b)) / 2`, `y = -x / a`, `z = x / a`: the near one
 * at the centre of the spiral and the far one that the vertical excursions orbit.
 *
 * @param parameters - a, b and c.
 * @returns The two fixed points (empty when `c^2 < 4 a b`).
 * @concept rossler-attractor
 * @example
 * ```ts
 * import { rosslerFixedPoints } from 'omai-engine/dynamics'
 * rosslerFixedPoints({ a: 0.2, b: 0.2, c: 5.7 })[0]?.map((v) => Math.round(v * 1e4) / 1e4) // => [0.007, -0.0351, 0.0351]
 * ```
 */
export function rosslerFixedPoints(parameters: RosslerParameters = {}): [number, number, number][] {
  const { a = 0.2, b = 0.2, c = 5.7 } = parameters
  const disc = c * c - 4 * a * b
  if (disc < 0) return []
  return [(c - Math.sqrt(disc)) / 2, (c + Math.sqrt(disc)) / 2].map((x): [number, number, number] => [x, -x / a, x / a])
}

/** The parameters of {@link thomasField}. */
export interface ThomasParameters {
  /** The dissipation (default 0.208186, in the chaotic regime; chaos needs b below about 0.21, 0 conserves volume). */
  readonly b?: number
}

/**
 * Thomas' cyclically symmetric attractor on `(x, y, z)`: `x' = sin y - b x`, `y' = sin z - b y`, `z' = sin x - b z`.
 * One parameter: the dissipation `b`. The divergence is the constant `-3 b` (volume shrinks at that rate), the origin
 * is always an equilibrium, and as `b` falls through about 0.208 the motion goes from a stable fixed point through
 * limit cycles to chaos, then, near 0, to a random walk through a lattice of cells.
 *
 * @param parameters - b.
 * @returns The vector field.
 * @concept thomas-attractor
 * @example
 * ```ts
 * import { thomasField } from 'omai-engine/dynamics'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * toFlat(thomasField({ b: 0.2 })(0, tensor([0, 0, 0]))) // => [0, 0, 0]
 * ```
 */
export function thomasField(parameters: ThomasParameters = {}): OdeVectorField {
  const { b = 0.208186 } = parameters
  return (_t, s) => {
    const [x, y, z] = components(s) as [Value, Value, Value]
    return stack([sub(sin(y), mul(x, b)), sub(sin(z), mul(y, b)), sub(sin(x), mul(z, b))])
  }
}

/** The parameters of {@link sirField}. */
export interface SirParameters {
  /** Infections per infectious person per day in a fully susceptible population (default 0.4). */
  readonly beta?: number
  /** One over the mean infectious period, per day (default 0.1). */
  readonly gamma?: number
}

/**
 * The SIR epidemic on the shares `(susceptible, infectious, recovered)`: `S' = -beta S I`, `I' = beta S I - gamma I`,
 * `R' = gamma I`. The shares always sum to one, and the infection grows while `S > gamma / beta`.
 *
 * @param parameters - The transmission and recovery rates, per day.
 * @returns The vector field.
 * @concept compartmental-models
 * @index function SIR epidemic vector field.
 * @example
 * ```ts
 * import { sirField } from 'omai-engine/dynamics'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * toFlat(sirField()(0, tensor([0.5, 0.25, 0.25]))) // => [-0.05, 0.025, 0.025]
 * ```
 */
export function sirField(parameters: SirParameters = {}): OdeVectorField {
  const { beta = 0.4, gamma = 0.1 } = parameters
  return (_t, y) => {
    const [s, i] = components(y) as [Value, Value]
    const infections = mul(mul(s, i), beta)
    const recoveries = mul(i, gamma)
    return stack([neg(infections), sub(infections, recoveries), recoveries])
  }
}

/** The names of the systems in {@link namedSystems}. */
export type NamedSystemName =
  | 'lotka-volterra'
  | 'lorenz'
  | 'van-der-pol'
  | 'damped-pendulum'
  | 'sir'
  | 'rossler'
  | 'thomas'
  | 'double-pendulum'

/** A named system ready to integrate: its field, a start, a span that shows its behaviour and its components. */
export interface NamedSystem {
  readonly label: string
  readonly description: string
  readonly field: OdeVectorField
  /** The initial state. */
  readonly y0: readonly number[]
  /** A time span long enough to show the behaviour (many cycles, or until the epidemic has run its course). */
  readonly span: readonly [number, number]
  /** The names of the state's components. */
  readonly names: readonly string[]
}

/**
 * The named systems at their default parameters, each with a start and a time span that shows it: the field to hand to
 * `solveIvp` or `solveIvpAlgorithm`.
 *
 * @index table Lorenz, Van der Pol, Lotka-Volterra and other systems with start and span.
 * @example
 * ```ts
 * import { namedSystems } from 'omai-engine/dynamics'
 * Object.keys(namedSystems) // => ['lotka-volterra', 'lorenz', 'van-der-pol', 'damped-pendulum', 'sir', 'rossler', 'thomas', 'double-pendulum']
 * ```
 */
export const namedSystems: Readonly<Record<NamedSystemName, NamedSystem>> = {
  'lotka-volterra': {
    label: 'Lotka-Volterra',
    description: 'Predators and prey: each boom feeds the other and the populations circle for ever.',
    field: lotkaVolterraField(),
    y0: [10, 5],
    span: [0, 300],
    names: ['prey', 'predators'],
  },
  lorenz: {
    label: 'Lorenz',
    description: 'Three equations of convection whose flow is chaotic: nearby starts part ways on the attractor.',
    field: lorenzField(),
    y0: [1, 1, 1],
    span: [0, 100],
    names: ['x', 'y', 'z'],
  },
  'van-der-pol': {
    label: 'Van der Pol',
    description: 'A self-sustaining oscillator: every start is drawn to the same limit cycle.',
    field: vanDerPolField(),
    y0: [0.5, 0],
    span: [0, 150],
    names: ['position', 'velocity'],
  },
  'damped-pendulum': {
    label: 'Damped pendulum',
    description: 'A swinging weight losing energy to drag: the swings shrink to the downward rest.',
    field: dampedPendulumField(),
    y0: [2.5, 0],
    span: [0, 60],
    names: ['angle', 'angular velocity'],
  },
  sir: {
    label: 'SIR epidemic',
    description: 'Susceptible, infectious and recovered shares of a population as an infection runs through it.',
    field: sirField(),
    y0: [0.99, 0.01, 0],
    span: [0, 160],
    names: ['susceptible', 'infectious', 'recovered'],
  },
  rossler: {
    label: 'Rossler',
    description: 'A spiral in the plane thrown upwards and folded back: the simplest strange attractor.',
    field: rosslerField(),
    y0: [1, 1, 1],
    span: [0, 250],
    names: ['x', 'y', 'z'],
  },
  thomas: {
    label: 'Thomas',
    description: 'Three sines chasing one another round a cube: a symmetric attractor with a single dissipation knob.',
    field: thomasField(),
    y0: [1.1, 1.1, -0.01],
    span: [0, 400],
    names: ['x', 'y', 'z'],
  },
  'double-pendulum': {
    label: 'Double pendulum',
    description: 'A pendulum hung from a pendulum: regular for small swings, chaotic for large ones.',
    field: doublePendulumField(),
    y0: [2.2, 2.0, 0, 0],
    span: [0, 20],
    names: ['inner angle', 'outer angle', 'inner angular velocity', 'outer angular velocity'],
  },
}
