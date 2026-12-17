/**
 * The numeric operator: a factor given only by its log density over Gaussian variables, whose EP messages are found by
 * a panelled Gauss-Legendre product rule over the arguments (each with its own incoming message as the weight, then
 * zoomed onto where the tilted mass is). The fallback for the factors with no closed form: a robust likelihood, a
 * non-conjugate link, the clutter problem.
 */

import { allProper, gaussianOf, massOf, scalarOf } from '../../core/args.ts'
import { defineOperator, messageRule, tiltedRule } from '../../core/define.ts'
import { ImproperMessageError, ParameterError } from '../../core/errors.ts'
import type { ParamSpecOf } from '../../core/params.ts'
import type {
  Arg,
  FactorOperator,
  GaussianBase,
  OperatorContext,
  Params,
  Port,
  TiltedMoments,
  TiltedRule,
} from '../../core/types.ts'
import { gaussianAxis, integratePair, pointAxis } from '../../numerics/_grid.ts'
import { quadratureRule } from '../../numerics/numeric-rules.ts'
import { numericExpectedLog, numericMessage, quadraturePorts } from '../kernel/variational-numeric.ts'

const isPoint = (b: GaussianBase): boolean => !(b.variance > 0)

/** The rule that integrates a factor of two variables, given by its column form, on the panelled grid of `integratePair` (the power raises the factor). */
function pairGridRule(column: (x1: number) => (x0: number) => number, power: number): TiltedRule {
  const axis = (b: GaussianBase) => (isPoint(b) ? pointAxis(b.mean) : gaussianAxis(b.mean, b.variance))
  return {
    name: 'pair-grid',
    moments: ({ bases, to }) => {
      const [b0, b1] = bases as readonly [GaussianBase, GaussianBase]
      const r = integratePair(
        [axis(b0), axis(b1)],
        power === 1
          ? column
          : (x1) => {
              const f = column(x1)
              return (x0) => power * f(x0)
            },
      )
      return { logMass: r.logMass, mean: r.mean[to] as number, variance: r.variance[to] as number }
    },
  }
}

/** What {@link numericOperator} builds the operator from. */
export interface NumericOperatorOptions {
  readonly name: string
  readonly description?: string
  /** The number of Gaussian arguments (1 to 3: the grid is a product over them). */
  readonly arity: number
  /** log f at a point, one coordinate per argument, and the factor's parameters (its data), so one operator serves every factor of a kind. */
  readonly logDensity: (x: readonly number[], params: Params) => number
  /** The rule that integrates the factor against the cavities (default: the panelled quadrature); a run's `Projection.numeric` overrides it. */
  readonly rule?: TiltedRule
  /**
   * For a factor over two variables (`arity` 2): the same log density as a function of the second coordinate that returns a function of
   * the first, so what depends on the second alone (a gamma function of a shape) is computed once per node of it, not once per point.
   * With it the default rule is the panelled grid of `likelihood-pair` (`integratePair`, split and zoomed onto the mass) instead of the
   * panelled product rule; a rule given by `rule` or by the run's `Projection.numeric` still takes precedence.
   */
  readonly column?: (params: Params) => (x1: number) => (x0: number) => number
  /** The parameters `logDensity` reads (checked at compile: see `FactorOperator.params`); absent: not checked. */
  readonly params?: ParamSpecOf
}

/**
 * An operator for a factor given by its log density over Gaussian variables. EP projects the quadrature moments of the
 * tilted distribution onto a Gaussian (the engine does the projection); the factor's mass under the incoming messages
 * is the same quadrature. Arguments may be observed. The operator supports a power (fractional and power EP, the
 * alpha-divergence projection): the factor raised to `OperatorContext.power` is what is integrated.
 *
 * @param options - The name, arity and log density.
 * @returns The operator, to be put in the registry the graph is compiled against.
 * @throws ParameterError (code `value`) for an arity outside 1 to 3.
 * @concept factor-operators
 * @index function An EP operator for any density over Gaussian variables, by quadrature.
 * @example
 * ```ts
 * import { gaussian, gaussianEta, messageArg, numericOperator } from 'omai-engine/message-passing'
 * // exp(-x^2 / 2) as a factor: the tilted distribution of N(0, 1) is N(0, 1/2).
 * const op = numericOperator({ name: 'bell', arity: 1, logDensity: ([x]) => -0.5 * (x as number) ** 2 })
 * const t = op.tilted?.({ mode: 'ep', to: 0, args: [messageArg(gaussian, gaussianEta(0, 1))], params: {}, power: 1 })
 * t?.moments[1]?.toFixed(6) // => '0.500000'
 * ```
 */
export function numericOperator(options: NumericOperatorOptions): FactorOperator {
  const n = options.arity
  if (!(Number.isInteger(n) && n >= 1 && n <= 3))
    throw new ParameterError('numericOperator: the arity must be 1, 2 or 3')
  const ports: Port[] = Array.from({ length: n }, (_, i) => ({ name: `x${i}`, accepts: ['gaussian'], constant: true }))
  const tilted = (c: OperatorContext): TiltedMoments => {
    const bases = c.args.map(
      (a: Arg): GaussianBase => (a.value === undefined ? gaussianOf(a) : { mean: scalarOf(a), variance: 0 }),
    )
    const rule =
      c.rule ??
      options.rule ??
      (options.column === undefined ? quadratureRule : pairGridRule(options.column(c.params), c.power))
    let t: ReturnType<TiltedRule['moments']>
    // Whether the density was ever not a number, ever one, and ever above minus infinity, at the points the rule asked about.
    let nan = false
    let number = false
    let mass = false
    const logf = (x: readonly number[]): number => {
      const v = c.power * options.logDensity(x, c.params)
      if (Number.isNaN(v)) nan = true
      else {
        number = true
        if (v > Number.NEGATIVE_INFINITY) mass = true
      }
      return v
    }
    try {
      t = rule.moments({ bases, to: c.to, logf })
    } catch (err) {
      // A density that is not a number at every point asked about is a lost factor, not a cavity to wait for, and one
      // that is minus infinity at all of them has no mass: the error says which, and the run ends `diverged` or
      // `failed` instead of coming to rest without the factor.
      if (err instanceof ImproperMessageError)
        throw new ImproperMessageError(`${options.name}: ${err.message}`, nan && !number, number && !mass)
      if (err instanceof ParameterError) throw new ParameterError(`${options.name}: ${err.message}`)
      throw err
    }
    let logZ = t.logMass
    for (const a of c.args) logZ += massOf(a)
    return { moments: [t.mean, t.variance + t.mean * t.mean], centred: { mean: t.mean, variance: t.variance }, logZ }
  }
  return defineOperator({
    name: options.name,
    description: options.description ?? `a factor given by its log density over ${n} Gaussian variable(s)`,
    ports,
    ...(options.params === undefined ? {} : { params: options.params }),
    rules: {
      ep: tiltedRule(tilted),
      // The mean field of a factor given by its log density: the non-conjugate message (natural gradient of the expected log).
      vmp: messageRule(
        (c) => ({
          message: numericMessage(quadraturePorts(c.args), c.to, (x) => options.logDensity(x, c.params)),
        }),
        'numeric',
      ),
    },
    evidence: {
      ep: (c) => (allProper(c.args) ? tilted({ ...c, to: 0 }).logZ : Number.NaN),
      vmp: (c) => numericExpectedLog(quadraturePorts(c.args), (x) => options.logDensity(x, c.params)),
    },
    traits: { readsTarget: true, power: true },
  })
}
