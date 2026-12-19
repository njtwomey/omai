/**
 * Constrained Markov decision processes on a tabular model: the exact optimum by linear programming over discounted
 * state-action occupancy measures (Altman 1999), which also gives the optimal Lagrange multiplier of every cost limit;
 * the primal-dual policy gradient method (Ding et al. 2020) with exact values as a traced algorithm; and the multiplier
 * update (projected ascent or PID control) that the Lagrangian agents share.
 */

import { type Json, OmaiError, toRows } from '../base/index.ts'
import { ddot } from '../numerics/linalg/index.ts'
import { linprog, projectSimplex } from '../optim/index.ts'
import {
  add,
  eye,
  fromStorage,
  kron,
  log,
  mul,
  neg,
  ones,
  reshape,
  softmax,
  stack,
  sub,
  type Tensor,
  type TensorLike,
  tensor,
  toArray,
  toFlat,
  toVector,
  transpose,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  divergedIfNotFinite,
  type ObservationOf,
  type RealSteps,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import { occupancyMeasure, policyEvaluation, qFromV, type TabularMdp } from './mdp.ts'

/** A cost (or reward) table of a tabular MDP: another MDP, whose expected rewards are the costs, or `[s][a]` rows. */
export type CostTable = TabularMdp | readonly (readonly number[])[]

/** The costs of every state-action pair as one flat row `[s * nActions + a]`. */
function costRow(table: CostTable, mdp: TabularMdp, who: string): Float64Array {
  const { nStates: nS, nActions: nA } = mdp
  if ('rewards' in table) {
    if (table.nStates !== nS || table.nActions !== nA)
      throw new OmaiError(
        'shape',
        `${who}: a cost MDP has ${table.nStates} states and ${table.nActions} actions, not ${nS} and ${nA}`,
      )
    return table.rewards
  }
  if (table.length !== nS || table.some((row) => row.length !== nA))
    throw new OmaiError('shape', `${who}: a cost table must be ${nS} by ${nA}`)
  return Float64Array.from(table.flat())
}

/** The solution of {@link solveConstrainedMdp}. */
export interface ConstrainedMdpSolution {
  /** Whether some policy meets every limit; when false the other fields are empty (`NaN` for the numbers). */
  readonly feasible: boolean
  /** The randomised optimal policy `x(s, a) / sum_a x(s, a)` (uniform in the states it never visits). */
  readonly policy: number[][]
  /** Its expected discounted reward from the initial distribution. */
  readonly reward: number
  /** The expected discounted cost of each cost table under it. */
  readonly costs: number[]
  /** The optimal Lagrange multiplier of each limit: the reward one more unit of that limit would buy (0 when slack). */
  readonly multipliers: number[]
  /** The discounted state-action occupancy `x[s][a]` the linear program found. */
  readonly occupancy: number[][]
}

/**
 * The optimal policy of a constrained MDP (Altman 1999): maximise the discounted reward over the discounted state-action
 * occupancy `x` subject to the flow equations `sum_a x(s', a) - gamma sum_{s, a} P(s' | s, a) x(s, a) = mu0(s')`,
 * `x >= 0` and one row `sum c_i(s, a) x(s, a) <= d_i` per cost limit, solved by `linprog`. The optimal policy is
 * randomised in general: a vertex of the polytope mixes two deterministic routes when a limit binds between their
 * costs. Pairs that end the episode leave the flow as `TabularMdp` treats them (their probability is in `terminal`, not
 * in `transitions`), so a terminal state's occupancy is zero. The multiplier of a row is its dual value, the slope of
 * the optimal reward in that limit.
 *
 * @param mdp - The MDP (its rewards are maximised, its discount used).
 * @param costs - One cost table per limit: an MDP over the same states and actions (its expected rewards are the costs)
 *   or `[s][a]` rows.
 * @param limits - The limit on the expected discounted cost of each table.
 * @returns The policy, its reward and costs, the multipliers and the occupancy; `feasible: false` when no policy meets
 *   the limits.
 * @throws OmaiError with code `shape` when a cost table does not match the MDP or `limits` has another length than
 *   `costs`, and with code `value` when the program is unbounded (`gamma = 1` and a policy that never terminates).
 * @concept constrained-mdps
 * @reference Altman (1999), Constrained Markov Decision Processes.
 * @index function Optimal randomised policy of a constrained tabular MDP by linear programming.
 * @example
 * ```ts
 * import { solveConstrainedMdp, tabularMdp } from 'omai-engine/rl'
 * // From state 0 the risky action pays 1 at cost 1 and the safe one pays 0.4 at cost 0; both end the episode.
 * const mdp = tabularMdp({
 *   transitions: [[[0, 1], [0, 1]], [[0, 1], [0, 1]]],
 *   rewards: [[1, 0.4], [0, 0]],
 *   terminalStates: [1],
 *   initial: [1, 0],
 * })
 * const r = solveConstrainedMdp(mdp, [[[1, 0], [0, 0]]], [0.5])
 * r.policy[0]?.map((p) => Number(p.toFixed(9))) // => [0.5, 0.5]
 * Number(r.reward.toFixed(9)) // => 0.7
 * Number((r.multipliers[0] ?? 0).toFixed(9)) // => 0.6
 * ```
 */
export function solveConstrainedMdp(
  mdp: TabularMdp,
  costs: readonly CostTable[],
  limits: TensorLike,
): ConstrainedMdpSolution {
  const limitsFlat = toVector(limits, 'solveConstrainedMdp')
  if (limitsFlat.length !== costs.length)
    throw new OmaiError('shape', `solveConstrainedMdp: ${costs.length} cost tables but ${limitsFlat.length} limits`)
  const { nStates: nS, nActions: nA, gamma } = mdp
  const n = nS * nA
  const rows = costs.map((c) => costRow(c, mdp, 'solveConstrainedMdp'))
  // The flow equations as A x = mu0 with A[s', (s, a)] = 1(s = s') - gamma P(s' | s, a).
  const owner = kron(eye(nS), ones([nA, 1])) as Tensor
  const P = fromStorage(mdp.transitions, [n, nS], 'float64')
  const program = linprog({
    c: neg(fromStorage(mdp.rewards, [n], 'float64')),
    aEq: transpose(sub(owner, mul(gamma, P))),
    bEq: fromStorage(mdp.initial, [nS], 'float64'),
    ...(rows.length === 0
      ? {}
      : { aUb: stack(rows.map((r) => fromStorage(r, [n], 'float64'))), bUb: tensor(Array.from(limitsFlat)) }),
  })
  if (program.status === 'infeasible')
    return { feasible: false, policy: [], reward: Number.NaN, costs: [], multipliers: [], occupancy: [] }
  if (program.status !== 'optimal')
    throw new OmaiError('value', `solveConstrainedMdp: the linear program is ${program.status}`)
  // Round-off can leave an occupancy a few ulps below zero.
  const x = toFlat(program.x).map((v) => Math.max(0, v))
  const occupancy = toRows(x, nS, nA)
  const policy = occupancy.map((row) => {
    const total = row.reduce((a, b) => a + b, 0)
    return total > 1e-12 ? row.map((v) => v / total) : row.map(() => 1 / nA)
  })
  return {
    feasible: true,
    policy,
    reward: -program.fun,
    costs: rows.map((r) => ddot(r, x)),
    multipliers: toFlat(program.marginals.ineqlin).map((v) => (v === 0 ? 0 : -v)),
    occupancy,
  }
}

// -------------------------------------------------------------------------------------------- the multiplier

/** PID gains for the multiplier of a constrained method (Stooke, Achiam and Abbeel 2020). */
export interface PidGains {
  /** Proportional gain on the constraint violation (default 0.1). */
  readonly kp?: number
  /** Integral gain (default 0.01). */
  readonly ki?: number
  /** Derivative gain on the rise of the cost since the previous update (default 0). */
  readonly kd?: number
}

/** What the multiplier update remembers: the multiplier, the integral of the violation and the previous cost. */
export interface LagrangeState {
  readonly lagrange: number
  readonly integral: number
  readonly previousCost: number
}

/**
 * One update of a Lagrange multiplier from the cost just measured: projected gradient ascent
 * `lambda <- max(0, lambda + rate (J_c - d))`, or, with `pid` gains, the PID controller of Stooke et al. (2020), whose
 * proportional term is the violation `J_c - d`, whose integral term is its running sum kept non-negative, and whose
 * derivative term is the positive part of the rise of the cost since the previous update.
 *
 * @param state - The multiplier, the integral term and the cost at the previous update.
 * @param cost - The expected cost measured now.
 * @param limit - The cost limit `d`.
 * @param options - The step `rate` of gradient ascent (ignored with `pid`) and the optional PID gains.
 * @returns The new multiplier and integral term.
 * @concept safe-reinforcement-learning
 * @index function One Lagrange multiplier update from a measured cost.
 * @example
 * ```ts
 * import { lagrangeStep } from 'omai-engine/rl'
 * const start = { lagrange: 0.5, integral: 0, previousCost: 0 }
 * lagrangeStep(start, 3, 2, { rate: 0.25 }).lagrange // => 0.75
 * lagrangeStep(start, 1, 2, { rate: 1 }).lagrange // => 0
 * ```
 */
export function lagrangeStep(
  state: LagrangeState,
  cost: number,
  limit: number,
  options: { readonly rate: number; readonly pid?: PidGains },
): { readonly lagrange: number; readonly integral: number } {
  const error = cost - limit
  const pid = options.pid
  if (pid === undefined)
    return { lagrange: Math.max(0, state.lagrange + options.rate * error), integral: state.integral }
  const integral = Math.max(0, state.integral + error)
  const derivative = Math.max(0, cost - state.previousCost)
  return {
    lagrange: Math.max(0, (pid.kp ?? 0.1) * error + (pid.ki ?? 0.01) * integral + (pid.kd ?? 0) * derivative),
    integral,
  }
}

// ------------------------------------------------------------------------------- primal-dual policy gradient

/** Options of {@link primalDualPolicyGradientAlgorithm}. */
export interface PrimalDualOptions {
  /** The limit `d` on the expected discounted cost from the initial distribution. */
  readonly limit: number
  /** The step of the policy update (scaled by `1 / (1 - gamma)` for the natural update when `gamma < 1`). */
  readonly policyRate: number
  /** The step of the dual ascent on the multiplier (ignored with `pid`). */
  readonly dualRate: number
  /** `'natural'` (default): multiplicative weights, the natural gradient of a softmax policy; `'projected'`: projected gradient ascent on the action probabilities. */
  readonly update?: 'natural' | 'projected'
  /** The starting multiplier (default 0). */
  readonly lambda0?: number
  /** PID control of the multiplier instead of dual ascent. */
  readonly pid?: PidGains
  /** The starting policy as action probabilities per state (default uniform). */
  readonly policy?: readonly (readonly number[])[]
}

/** The state of {@link primalDualPolicyGradientAlgorithm}: the iterate, its exact values and the running averages. */
export interface PrimalDualState {
  /** The policy, `[s][a]` action probabilities. */
  readonly policy: number[][]
  /** The multiplier of the cost constraint. */
  readonly lambda: number
  /** The expected discounted reward of `policy` from the initial distribution. */
  readonly reward: number
  /** The expected discounted cost of `policy`. */
  readonly cost: number
  /** The mean of `reward` over the iterates so far. */
  readonly averageReward: number
  /** The mean of `cost` over the iterates so far (it settles at the limit when the constraint binds). */
  readonly averageCost: number
  /** The state values of `policy` for the reward. */
  readonly rewardValues: number[]
  /** The state values of `policy` for the cost. */
  readonly costValues: number[]
  /** The integral term of PID control. */
  readonly integral: number
  /** The cost at the previous update (PID's derivative term). */
  readonly previousCost: number
  readonly iteration: number
}

const uniformPolicy = (nS: number, nA: number): number[][] => toArray(mul(ones([nS, nA]), 1 / nA)) as number[][]

/** What {@link primalDualPolicyGradientAlgorithm} writes. */
export interface PrimalDualPolicyGradientChannels {
  readonly reward: RealSteps
  readonly cost: RealSteps
  readonly lambda: RealSteps
  readonly averageReward: RealSteps
  readonly averageCost: RealSteps
  readonly violation: RealSteps
  readonly policy: TensorSteps<'float64'>
}

/**
 * The channels of {@link primalDualPolicyGradientAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { primalDualPolicyGradientChannels } from 'omai-engine/rl'
 * Object.keys(primalDualPolicyGradientChannels).length // => 7
 * ```
 */
export const primalDualPolicyGradientChannels: ChannelTable<PrimalDualPolicyGradientChannels> = {
  reward: stepChannels.real('expected discounted reward of the policy', 'higher'),
  cost: stepChannels.real('expected discounted cost of the policy', 'lower'),
  lambda: stepChannels.real('the Lagrange multiplier of the cost constraint'),
  averageReward: stepChannels.real('mean reward over the iterates', 'higher'),
  averageCost: stepChannels.real('mean cost over the iterates', 'lower'),
  violation: stepChannels.real('cost minus the limit', 'lower'),
  policy: stepChannels.float64('action probabilities per state', 'states', 'actions'),
}

/**
 * Primal-dual policy optimisation on a tabular constrained MDP with exact evaluation (Ding et al. 2020), the tabular
 * counterpart of `lagrangianPpo`: each step takes a natural-gradient (multiplicative weights, the default) or projected
 * gradient step on the Lagrangian reward `r - lambda c` of the policy, from the exact action values of the reward and
 * the cost, then the projected dual step `lambda <- max(0, lambda + etaLambda (J_c - d))` (or a PID controller of the
 * multiplier). The state holds the iterate, its exact reward and cost and the running averages of both, which settle at
 * the constrained optimum while the iterate itself oscillates around it. Start values: the uniform policy and `lambda0`.
 *
 * @param mdp - The MDP whose reward is maximised.
 * @param cost - The cost as an MDP over the same states, actions and transitions (its expected rewards are the costs).
 * @param options - The cost limit, the step sizes, the kind of policy step, the starting multiplier and policy.
 * @returns The algorithm; it never stops by itself (give `maxSteps`).
 * @throws OmaiError with code `shape` when the cost MDP has other sizes or the starting policy has another shape.
 * @concept constrained-mdps
 * @reference Ding, Zhang, Basar and Jovanovic (2020), Natural policy gradient primal-dual method for constrained Markov decision processes.
 * @index algorithm Primal-dual policy gradient on a tabular constrained MDP, exact values.
 * @example
 * ```ts
 * import { primalDualPolicyGradientAlgorithm, tabularMdp } from 'omai-engine/rl'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const mdp = tabularMdp({
 *   transitions: [[[0, 1], [0, 1]], [[0, 1], [0, 1]]],
 *   rewards: [[1, 0.4], [0, 0]],
 *   terminalStates: [1],
 *   initial: [1, 0],
 * })
 * const cost = tabularMdp({ transitions: [[[0, 1], [0, 1]], [[0, 1], [0, 1]]], rewards: [[1, 0], [0, 0]], terminalStates: [1], initial: [1, 0] })
 * const alg = primalDualPolicyGradientAlgorithm(mdp, cost, { limit: 0.5, policyRate: 0.5, dualRate: 0.5 })
 * const state = runAlgorithm(alg, { maxSteps: 300 }).state
 * Number(state.averageCost.toFixed(1)) // => 0.5
 * ```
 */
export function primalDualPolicyGradientAlgorithm(
  mdp: TabularMdp,
  cost: TabularMdp,
  options: PrimalDualOptions,
): Algorithm<PrimalDualState, keyof PrimalDualPolicyGradientChannels> {
  const { nStates: nS, nActions: nA, gamma } = mdp
  if (cost.nStates !== nS || cost.nActions !== nA)
    throw new OmaiError('shape', 'primalDualPolicyGradientAlgorithm: the cost MDP has other sizes than the MDP')
  const start = options.policy ?? uniformPolicy(nS, nA)
  if (start.length !== nS || start.some((row) => row.length !== nA))
    throw new OmaiError('shape', `primalDualPolicyGradientAlgorithm: the policy must be ${nS} by ${nA}`)
  const update = options.update ?? 'natural'
  const { limit, policyRate, dualRate } = options
  const scale = gamma < 1 ? policyRate / (1 - gamma) : policyRate
  const evaluate = (policy: number[][], lambda: number, previous: PrimalDualState | undefined): PrimalDualState => {
    const rewardValues = policyEvaluation(mdp, policy)
    const costValues = policyEvaluation(cost, policy)
    const reward = ddot(mdp.initial, rewardValues)
    const spent = ddot(cost.initial, costValues)
    const n = (previous?.iteration ?? -1) + 1
    return {
      policy,
      lambda,
      reward,
      cost: spent,
      averageReward: previous === undefined ? reward : (previous.averageReward * n + reward) / (n + 1),
      averageCost: previous === undefined ? spent : (previous.averageCost * n + spent) / (n + 1),
      rewardValues,
      costValues,
      integral: previous?.integral ?? 0,
      previousCost: previous?.cost ?? spent,
      iteration: n,
    }
  }
  return {
    name: 'primalDualPolicyGradient',
    config: { nStates: nS, nActions: nA, gamma, limit, policyRate, dualRate, update } as Json,
    schema: channels({
      metrics: {
        reward: {
          description: primalDualPolicyGradientChannels.reward.description,
          direction: 'higher',
          quantity: 'objective',
        },
        cost: { description: primalDualPolicyGradientChannels.cost.description, direction: 'lower' },
        lambda: { description: primalDualPolicyGradientChannels.lambda.description },
        averageReward: { description: primalDualPolicyGradientChannels.averageReward.description, direction: 'higher' },
        averageCost: { description: primalDualPolicyGradientChannels.averageCost.description, direction: 'lower' },
        violation: { description: primalDualPolicyGradientChannels.violation.description, direction: 'lower' },
      },
      tensors: {
        policy: { role: 'param', description: primalDualPolicyGradientChannels.policy.description, shape: [nS, nA] },
      },
    }),
    init: () =>
      evaluate(
        start.map((row) => [...row]),
        options.lambda0 ?? 0,
        undefined,
      ),
    step: (s) => {
      // The Lagrangian action values, and the advantage over the Lagrangian state values of the same policy.
      const qr = tensor(qFromV(mdp, s.rewardValues))
      const qc = tensor(qFromV(cost, s.costValues))
      const q = sub(qr, mul(s.lambda, qc))
      const v = reshape(sub(tensor(s.rewardValues), mul(s.lambda, tensor(s.costValues))), [nS, 1])
      const pi = tensor(s.policy)
      let next: number[][]
      if (update === 'natural') next = toArray(softmax(add(log(pi), mul(scale, sub(q, v))), 1)) as number[][]
      else {
        // The policy gradient of state s is the discounted visits to s times the Lagrangian action values.
        const visits = reshape(tensor(occupancyMeasure(mdp, s.policy).state), [nS, 1])
        const moved = toArray(add(pi, mul(policyRate, mul(visits, q)))) as number[][]
        next = moved.map((row) => toFlat(projectSimplex(row)))
      }
      const multiplier = lagrangeStep(
        { lagrange: s.lambda, integral: s.integral, previousCost: s.previousCost },
        s.cost,
        limit,
        { rate: dualRate, ...(options.pid === undefined ? {} : { pid: options.pid }) },
      )
      return { ...evaluate(next, multiplier.lagrange, s), integral: multiplier.integral }
    },
    done: (s) => divergedIfNotFinite(s.reward, s.cost, s.lambda),
    reason: (_s, _t, status) =>
      status === 'diverged' ? 'the reward, the cost or the multiplier is not finite' : undefined,
    observe: (s): ObservationOf<PrimalDualPolicyGradientChannels> => ({
      metrics: {
        reward: s.reward,
        cost: s.cost,
        lambda: s.lambda,
        averageReward: s.averageReward,
        averageCost: s.averageCost,
        violation: s.cost - limit,
      },
      tensors: {
        policy: { role: 'param', value: fromStorage(Float64Array.from(s.policy.flat()), [nS, nA], 'float64') },
      },
    }),
  }
}
