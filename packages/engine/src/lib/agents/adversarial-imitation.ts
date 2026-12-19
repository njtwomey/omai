/**
 * Exact adversarial imitation on a tabular MDP, the occupancy-matching view of GAIL and AIRL (Ho and Ermon 2016; Fu et al.
 * 2018): the discriminator that separates the expert's state-action occupancy from the learner's is set to its optimum
 * at every round (so no network, no sampling noise), the learner is rewarded with a function of it, and its policy takes
 * one mirror-descent step on that reward's advantages. The trace shows the policy, its occupancy, the discriminator, the
 * reward and the Jensen-Shannon divergence between the two occupancies round by round.
 */

import { OmaiError, toRows } from '../base/index.ts'
import { jensenShannonDivergence } from '../information/index.ts'
import { occupancyMeasure, policyEvaluation, qFromV, type TabularMdp, type TabularPolicy } from '../rl/index.ts'
import { full, item, oneHot, type TensorLike, toFlat, toMatrix } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  divergedIfNotFinite,
  type ObservationOf,
  type RealSteps,
  stepChannels,
  type TensorSteps,
  type TraceSchema,
} from '../trace/index.ts'

/** The action probabilities of a tabular policy as a table `[state][action]`. */
function policyTable(mdp: TabularMdp, policy: TabularPolicy): number[][] {
  const rows: number[][] = []
  for (let s = 0; s < mdp.nStates; s++) {
    const p = policy[s]
    rows.push(typeof p === 'number' ? toFlat(oneHot(p, mdp.nActions)) : [...(p ?? [])])
  }
  return rows
}

/** Whether a state is absorbing and terminal: every action stays and ends the episode (it earns nothing, whatever a discriminator says there). */
function absorbing(mdp: TabularMdp, s: number): boolean {
  for (let a = 0; a < mdp.nActions; a++) {
    if ((mdp.terminal[s * mdp.nActions + a] ?? 0) === 0) return false
    if ((mdp.transitions[(s * mdp.nActions + a) * mdp.nStates + s] ?? 0) !== 1) return false
  }
  return true
}

/** The MDP with its expected rewards replaced by `reward[s][a]`. */
function withRewards(mdp: TabularMdp, reward: readonly (readonly number[])[]): TabularMdp {
  return { ...mdp, rewards: new Float64Array(reward.flat()) }
}

/**
 * One mirror-descent step of a policy on a reward: `pi'(a | s) proportional to pi(a | s) exp(eta A(s, a))`, with the advantages `A`
 * of `pi` for that reward (exact policy evaluation). It is the policy-improvement step of natural policy gradient for a
 * softmax policy; the step size `eta` of 0 leaves the policy alone and a large one approaches the greedy improvement.
 *
 * @param mdp - The MDP (its own rewards are ignored).
 * @param policy - The current policy: an action per state or probabilities per state.
 * @param reward - The reward `reward[s][a]` to improve against.
 * @param eta - The step size, non-negative.
 * @returns The new policy `[state][action]`, every row a distribution.
 * @throws OmaiError with code `value` for a negative or non-finite step and `shape` for a reward table of the wrong size.
 * @concept policy-mirror-descent
 * @index function One mirror-descent policy step on the advantages of a reward.
 * @example
 * ```ts
 * import { mirrorDescentPolicyStep } from 'omai-engine/agents'
 * import { tabularMdp } from 'omai-engine/rl'
 * const mdp = tabularMdp({ transitions: [[[0, 1], [0, 1]], [[0, 1], [0, 1]]], rewards: [[0, 0], [0, 0]], terminalStates: [1] })
 * const next = mirrorDescentPolicyStep(mdp, [[0.5, 0.5], [0.5, 0.5]], [[1, 0], [0, 0]], 1)
 * next[0]?.map((p) => Math.round(p * 1e4) / 1e4) // => [0.7311, 0.2689]
 * ```
 */
export function mirrorDescentPolicyStep(
  mdp: TabularMdp,
  policy: TabularPolicy,
  reward: TensorLike,
  eta: number,
): number[][] {
  const rewardRows = toMatrix(reward, 'mirrorDescentPolicyStep')
  if (!(eta >= 0) || !Number.isFinite(eta))
    throw new OmaiError('value', `mirrorDescentPolicyStep: eta must be non-negative, got ${eta}`)
  if (rewardRows.length !== mdp.nStates || rewardRows.some((r) => r.length !== mdp.nActions))
    throw new OmaiError('shape', `mirrorDescentPolicyStep: the reward must be ${mdp.nStates} x ${mdp.nActions}`)
  const pi = policyTable(mdp, policy)
  const shaped = withRewards(mdp, rewardRows)
  const V = policyEvaluation(shaped, pi)
  const Q = qFromV(shaped, V)
  return pi.map((p, s) => {
    const w = p.map((x, a) => x * Math.exp(eta * ((Q[s]?.[a] ?? 0) - (V[s] ?? 0))))
    const z = w.reduce((a, b) => a + b, 0)
    return w.map((x) => x / z)
  })
}

/** What the learner is rewarded with: `'gail'` is `-log(1 - D)`, `'airl'` is `log D - log(1 - D)` for the discriminator `D`. */
export type AdversarialReward = 'gail' | 'airl'

/** Options of {@link tabularAdversarialImitation}. */
export interface AdversarialImitationOptions {
  /** The mirror-descent step size (default 1). */
  readonly step?: number
  /** The number of rounds (default 50). */
  readonly rounds?: number
  /** The reward given to the learner (default `'gail'`). */
  readonly reward?: AdversarialReward
  /** Added to both occupancies so that the discriminator stays inside (0, 1) (default 1e-4). */
  readonly smoothing?: number
}

/** The state of {@link tabularAdversarialImitation} after a round. */
export interface AdversarialImitationState {
  /** Rounds taken. */
  readonly round: number
  /** The learner's policy `[state][action]`. */
  readonly policy: number[][]
  /** Its discounted state occupancy, normalised to sum to one. */
  readonly occupancy: number[]
  /** Its state-action occupancy `[state][action]`, normalised to sum to one. */
  readonly stateAction: number[][]
  /** The optimal discriminator for these occupancies, `rho_E / (rho_E + rho_pi)` (smoothed), the probability that a pair is the expert's. */
  readonly discriminator: number[][]
  /** The reward given to the learner for each pair. */
  readonly reward: number[][]
  /** The Jensen-Shannon divergence (nats) between the learner's and the expert's state-action occupancies. */
  readonly divergence: number
  /** The learner's expected return from the initial distribution under the MDP's own rewards. */
  readonly value: number
}

/** What {@link tabularAdversarialImitation} writes. */
export interface TabularAdversarialImitationChannels {
  readonly divergence: RealSteps
  readonly value: RealSteps
  readonly policy: TensorSteps<'float64'>
  readonly discriminator: TensorSteps<'float64'>
}

/**
 * The channels of {@link tabularAdversarialImitation}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { tabularAdversarialImitationChannels } from 'omai-engine/agents'
 * Object.keys(tabularAdversarialImitationChannels) // => ['divergence', 'value', 'policy', 'discriminator']
 * ```
 */
export const tabularAdversarialImitationChannels: ChannelTable<TabularAdversarialImitationChannels> = {
  divergence: stepChannels.real('Jensen-Shannon divergence between the learner and the expert occupancies', 'lower'),
  value: stepChannels.real("the learner's return under the MDP's own rewards", 'higher'),
  policy: stepChannels.float64('action probabilities per state', 'states', 'actions'),
  discriminator: stepChannels.float64('the optimal discriminator per pair', 'states', 'actions'),
}

/**
 * Adversarial imitation with exact occupancy measures, as a traced algorithm. Each round the discriminator is set to its
 * optimum for the current occupancies, `D = rho_E / (rho_E + rho_pi)`, the reward is `-log(1 - D)` (GAIL) or
 * `log D - log(1 - D)` (AIRL), and the policy takes a {@link mirrorDescentPolicyStep} on it. The divergence between the
 * occupancies falls as the learner is pushed towards the pairs the discriminator thinks are the expert's, which is the
 * mechanism GAIL trains with a network and a policy-gradient step; here nothing is sampled. The MDP's own rewards
 * are used only to report each policy's return, and absorbing terminal states earn nothing. The GAIL reward is positive
 * everywhere, so in a task that ends it rewards staying alive (the survival bias of GAIL): the learner can prefer a loop
 * in which it earns a little to a finish; the AIRL reward is signed and has the opposite bias, and either is exact in a
 * task that never ends.
 *
 * @param mdp - The MDP, with a discount below 1 (the occupancy measure of its absorbing states needs it).
 * @param expert - The expert's policy: an action per state or probabilities per state.
 * @param options - Step size, rounds, reward form and smoothing.
 * @returns The algorithm; its state is {@link AdversarialImitationState}, starting from the uniform policy.
 * @throws OmaiError with code `value` for a discount of 1 or more, a non-positive step or smoothing and `shape` for an expert of the wrong size.
 * @concept adversarial-imitation-learning
 * @index algorithm Exact GAIL or AIRL on a tabular MDP: discriminator, reward, mirror descent.
 * @example
 * ```ts
 * import { tabularAdversarialImitation } from 'omai-engine/agents'
 * import { tabularMdp } from 'omai-engine/rl'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const mdp = tabularMdp({ transitions: [[[0, 1], [0, 1]], [[0, 1], [0, 1]]], rewards: [[0, 0], [0, 0]], terminalStates: [1], gamma: 0.9 })
 * const run = runAlgorithm(tabularAdversarialImitation(mdp, [0, 0], { rounds: 30, step: 2 }), { maxSteps: 30 })
 * run.state.divergence < 1e-3 // => true
 * ```
 */
export function tabularAdversarialImitation(
  mdp: TabularMdp,
  expert: TabularPolicy,
  options: AdversarialImitationOptions = {},
): Algorithm<AdversarialImitationState, keyof TabularAdversarialImitationChannels> {
  if (!(mdp.gamma < 1))
    throw new OmaiError(
      'value',
      'tabularAdversarialImitation: the discount must be below 1 (occupancy measures of absorbing tasks)',
    )
  const eta = options.step ?? 1
  const rounds = options.rounds ?? 50
  const smoothing = options.smoothing ?? 1e-4
  const form = options.reward ?? 'gail'
  if (!(eta > 0) || !(smoothing > 0))
    throw new OmaiError('value', 'tabularAdversarialImitation: step and smoothing must be positive')
  const expertPolicy = policyTable(mdp, expert)
  if (expertPolicy.some((p) => p.length !== mdp.nActions))
    throw new OmaiError(
      'shape',
      `tabularAdversarialImitation: the expert must give ${mdp.nActions} probabilities in each of ${mdp.nStates} states`,
    )
  const rhoE = occupancyMeasure(mdp, expertPolicy, { normalize: true }).stateAction
  const state = (round: number, policy: number[][]): AdversarialImitationState => {
    const occupancy = occupancyMeasure(mdp, policy, { normalize: true })
    const rhoPi = occupancy.stateAction
    const discriminator = rhoE.map((row, s) =>
      row.map((e, a) => (e + smoothing) / (e + (rhoPi[s]?.[a] ?? 0) + 2 * smoothing)),
    )
    const reward = discriminator.map((row, s) =>
      row.map((d) => (absorbing(mdp, s) ? 0 : form === 'gail' ? -Math.log(1 - d) : Math.log(d) - Math.log(1 - d))),
    )
    const V = policyEvaluation(mdp, policy)
    return {
      round,
      policy,
      occupancy: occupancy.state,
      stateAction: rhoPi,
      discriminator,
      reward,
      divergence: item(jensenShannonDivergence(rhoPi.flat(), rhoE.flat())),
      value: V.reduce((acc, v, s) => acc + v * (mdp.initial[s] ?? 0), 0),
    }
  }
  const schema: TraceSchema = channels({
    metrics: {
      divergence: {
        description: tabularAdversarialImitationChannels.divergence.description,
        direction: 'lower',
        quantity: 'objective',
      },
      value: { description: tabularAdversarialImitationChannels.value.description, direction: 'higher' },
    },
    tensors: {
      policy: {
        role: 'state',
        description: tabularAdversarialImitationChannels.policy.description,
        shape: [mdp.nStates, mdp.nActions],
      },
      discriminator: {
        role: 'state',
        description: tabularAdversarialImitationChannels.discriminator.description,
        shape: [mdp.nStates, mdp.nActions],
      },
    },
  })
  return {
    name: 'tabularAdversarialImitation',
    config: { step: eta, rounds, reward: form, smoothing },
    schema,
    init: () =>
      state(0, toRows(toFlat(full([mdp.nStates, mdp.nActions], 1 / mdp.nActions)), mdp.nStates, mdp.nActions)),
    step: (s) => state(s.round + 1, mirrorDescentPolicyStep(mdp, s.policy, s.reward, eta)),
    done: (s) => divergedIfNotFinite(s.divergence, s.value) ?? (s.round >= rounds ? 'completed' : undefined),
    reason: (_s, _t, status) => {
      if (status === 'diverged') return 'the divergence or the return is not finite'
      return status === 'completed' ? `all ${rounds} rounds are done` : undefined
    },
    observe: (s): ObservationOf<TabularAdversarialImitationChannels> => ({
      metrics: { divergence: s.divergence, value: s.value },
      tensors: {
        policy: { role: 'state', value: s.policy.flat(), shape: [mdp.nStates, mdp.nActions] },
        discriminator: { role: 'state', value: s.discriminator.flat(), shape: [mdp.nStates, mdp.nActions] },
      },
    }),
  }
}
