/**
 * Monte Carlo tree search, once, over a simulator: what a search needs of a model (the player to move, the legal
 * actions, a step that pays each player) and nothing else. The environments of this domain, its turn-based games and
 * the games of `search` are simulators through small adapters, so single-agent planning, two-player game search and
 * AlphaZero's PUCT all run this one {@link Algorithm}: one simulation a step, the root's statistics on the tape.
 *
 * Each player's return is backed up for that player (a discounted sum of what each step paid them, then a value or a
 * rollout at the leaf), which is negamax for two-player zero-sum games and plain discounted return for one agent. The
 * tree is persistent: a simulation copies the nodes on its path, so an earlier state of the search is never changed.
 */

import { argmaxOf, type Json, OmaiError } from '../base/index.ts'
import { foldIn, type Key, uniform } from '../random/index.ts'
import {
  type Algorithm,
  type CandidateTally,
  type ChannelTable,
  channels,
  type ObservationOf,
  type RealSteps,
  type Stepped,
  stepChannel,
  stepChannels,
  type TensorSteps,
  tallyOf,
  valueTypes,
} from '../trace/index.ts'

/** One step of a {@link Simulator}: the state reached, what it paid each player and whether play is over. */
export interface SimulatorStep<S> {
  readonly state: S
  /** What the step paid a player (0 to a player it does not concern). */
  readonly reward: (player: string) => number
  /** Play has ended at `state` (a terminal state). */
  readonly terminal: boolean
  /** Play was cut short at `state` without ending it (no future is counted). */
  readonly truncated?: boolean
}

/** What Monte Carlo tree search needs of a model: who moves, the legal actions and a step. */
export interface Simulator<S, A> {
  /** The player to move at a state, or `undefined` when play is over there. */
  mover(state: S): string | undefined
  /** The legal actions at a state where someone moves. */
  actions(state: S): readonly A[]
  /** A step from a state (pure: the same key gives the same step). */
  step(state: S, action: A, key: Key): SimulatorStep<S>
  /** A key per state for a stochastic step, so that its outcomes branch; without it an action has one child. */
  key?(state: S): string
  /** A label of a state for the tape. */
  label(state: S): string
}

/** Options of {@link treeSearch}. */
export interface TreeSearchOptions<S, A> {
  /** The algorithm's name on the tape (default `'mcts'`). */
  readonly name?: string
  /** What the adapter adds to the configuration on the tape. */
  readonly config?: Readonly<Record<string, Json>>
  /** The exploration constant (default sqrt 2 for UCT, 1.5 for PUCT). */
  readonly c?: number
  /** The discount of later rewards (default 1). */
  readonly gamma?: number
  /** The steps of a simulation from the root, tree and rollout together (default unlimited). */
  readonly depth?: number
  /** The longest rollout (default 1000 steps). */
  readonly rolloutDepth?: number
  /** Prior probabilities of the legal actions, in their order: selection is then PUCT (AlphaZero), else UCT. */
  readonly prior?: (state: S, actions: readonly A[]) => readonly number[]
  /** The value of a state for a player, replacing rollouts at the leaves. */
  readonly value?: (state: S, player: string) => number
  /** The rollout policy (default uniformly random over the legal actions). */
  readonly rollout?: (state: S, actions: readonly A[], key: Key) => A
}

/**
 * A node of the search tree. Statistics are kept per action: the simulations backed up, their total return for the
 * player to move here, and those passed over because a reward or a value was not a number; children are keyed by the
 * state the action reached.
 */
export interface MctsNode<S, A> {
  readonly state: S
  readonly terminal: boolean
  readonly mover: string | undefined
  readonly actions: readonly A[]
  readonly prior: readonly number[] | undefined
  /** Every simulation through the node, passed over or not. */
  readonly visits: number
  readonly n: readonly number[]
  readonly w: readonly number[]
  readonly skipped: readonly number[]
  readonly children: readonly Readonly<Record<string, MctsNode<S, A>>>[]
}

/** The state of {@link treeSearch}. */
export interface TreeSearchState<S, A> {
  readonly root: MctsNode<S, A>
  readonly simulations: number
  /** The simulations, by whether every reward and value was a number: one that met a NaN is not backed up. */
  readonly tally: CandidateTally
  /** The states along the last simulation's path, the root first. */
  readonly path: readonly S[]
}

/** One record of the `simulation` channel. */
export type SimulatedPath = { readonly path: readonly string[] }

/** What {@link treeSearch} writes. */
export interface TreeSearchChannels {
  readonly simulations: RealSteps
  readonly rootValue: RealSteps
  readonly best: RealSteps
  readonly simulation: Stepped<readonly SimulatedPath[]>
  readonly visits: TensorSteps<'float64'>
  readonly values: TensorSteps<'float64'>
}

/**
 * The channels of {@link treeSearch}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { treeSearchChannels } from 'omai-engine/rl'
 * Object.keys(treeSearchChannels) // => ['simulations', 'rootValue', 'best', 'simulation', 'visits', 'values']
 * ```
 */
export const treeSearchChannels: ChannelTable<TreeSearchChannels> = {
  simulations: stepChannels.real('simulations so far'),
  rootValue: stepChannels.real('mean return of the most visited root action for the player to move', 'higher'),
  best: stepChannels.real('visits of the most visited root action'),
  simulation: stepChannel(
    'the tree path of a simulation',
    valueTypes.record({ path: valueTypes.list(valueTypes.text()) }),
  ),
  visits: stepChannels.float64('visits of each root action, in the order of the legal actions', 'actions'),
  values: stepChannels.float64('mean return of each root action for the player to move (0 while unvisited)', 'actions'),
}

/** What a search ends with at the root. */
export interface TreeSearchSummary<A> {
  /** The most visited root action (the first of equal ones), or `undefined` when there is none. */
  readonly action: A | undefined
  readonly actions: readonly A[]
  readonly visits: readonly number[]
  /** Mean returns of the root actions for the player to move at the root. */
  readonly values: readonly number[]
  readonly simulations: number
  readonly tally: CandidateTally
}

/**
 * The root statistics of a search state: the most visited action, the visits and the mean return of every action.
 *
 * @param state - A state of {@link treeSearch}.
 * @returns The summary.
 * @example
 * ```ts
 * import { treeSearch, treeSearchSummary } from 'omai-engine/rl'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const sim = { mover: (s: number) => (s >= 3 ? undefined : 'A'), actions: () => [1, 2], step: (s: number, a: number) => ({ state: s + a, reward: () => (s + a === 3 ? 1 : 0), terminal: s + a >= 3 }), label: String }
 * treeSearchSummary(runAlgorithm(treeSearch(sim, 0), { maxSteps: 50 }).state).visits.length // => 2
 * ```
 */
export function treeSearchSummary<S, A>(state: TreeSearchState<S, A>): TreeSearchSummary<A> {
  const { root } = state
  const values = root.n.map((n, i) => (n > 0 ? (root.w[i] ?? 0) / n : 0))
  return {
    action: root.actions.length === 0 ? undefined : root.actions[argmaxOf(root.n)],
    actions: root.actions,
    visits: [...root.n],
    values,
    simulations: state.simulations,
    tally: state.tally,
  }
}

const u1 = (k: Key): number => uniform(k, []).data[0] ?? 0

// An action taken on a simulation's way down: the node, the action's index, the child's key and the step.
interface Edge<S, A> {
  readonly node: MctsNode<S, A>
  readonly i: number
  readonly sk: string
  readonly step: SimulatorStep<S>
}

/**
 * Monte Carlo tree search over a {@link Simulator} (UCT, Kocsis and Szepesvari 2006; PUCT with priors and a value
 * function as in AlphaZero), as an {@link Algorithm}: each step runs one simulation from the root (selection by upper
 * confidence from the mover's side, expansion of one node, a rollout or a value at the leaf, backup of each mover's
 * discounted return). A stochastic step branches on the state it reached when the simulator keys states. A reward or
 * a value that is not a number passes the simulation over (counted in the tally); an infinite one is a verdict the
 * search uses. The search of `rl` (`mctsAlgorithm`, `mcts`, `gameMcts`) and of `search` (`mctsAlgorithm`,
 * `mcts`) are this one through their adapters.
 *
 * @param simulator - The model searched.
 * @param root - The root state (someone must move there).
 * @param options - Exploration constant, discount, depths, priors, a value function and a rollout policy.
 * @returns The algorithm; its state's `root` holds the statistics.
 * @throws OmaiError with code `value` when play is over at the root.
 * @concept monte-carlo-tree-search
 * @index algorithm Monte Carlo tree search over any simulator, UCT or PUCT.
 * @example
 * ```ts
 * import { treeSearch } from 'omai-engine/rl'
 * const sim = { mover: (s: number) => (s >= 3 ? undefined : 'A'), actions: () => [1, 2], step: (s: number, a: number) => ({ state: s + a, reward: () => (s + a === 3 ? 1 : 0), terminal: s + a >= 3 }), label: String }
 * treeSearch(sim, 0).name // => 'mcts'
 * ```
 */
export function treeSearch<S, A>(
  simulator: Simulator<S, A>,
  root: S,
  options: TreeSearchOptions<S, A> = {},
): Algorithm<TreeSearchState<S, A>, keyof TreeSearchChannels> {
  const name = options.name ?? 'mcts'
  const puct = options.prior !== undefined
  const c = options.c ?? (puct ? 1.5 : Math.SQRT2)
  const gamma = options.gamma ?? 1
  const depth = options.depth ?? Number.POSITIVE_INFINITY
  const rolloutDepth = options.rolloutDepth ?? 1000
  const keyOf = simulator.key === undefined ? () => '' : (s: S) => (simulator.key as (s: S) => string)(s)
  if (simulator.mover(root) === undefined)
    throw new OmaiError('value', `${name}: the root position is terminal (the game is over)`)
  const node = (s: S, ended: boolean): MctsNode<S, A> => {
    const mover = ended ? undefined : simulator.mover(s)
    const actions = mover === undefined ? [] : simulator.actions(s)
    return {
      state: s,
      terminal: mover === undefined,
      mover,
      actions,
      prior: puct && mover !== undefined ? options.prior?.(s, actions) : undefined,
      visits: 0,
      n: actions.map(() => 0),
      w: actions.map(() => 0),
      skipped: actions.map(() => 0),
      children: actions.map(() => ({})),
    }
  }
  const select = (nd: MctsNode<S, A>): number => {
    const scores = nd.actions.map((_, i) => {
      const n = nd.n[i] ?? 0
      // A skipped simulation says nothing of an action's value, yet counts as a try, so the search moves on.
      const tries = n + (nd.skipped[i] ?? 0)
      const q = n > 0 ? (nd.w[i] ?? 0) / n : 0
      if (nd.prior !== undefined) {
        const p = nd.prior[i] ?? 1 / nd.actions.length
        return q + c * p * (Math.sqrt(nd.visits) / (1 + tries))
      }
      return tries === 0 ? Number.POSITIVE_INFINITY : q + c * Math.sqrt(Math.log(Math.max(nd.visits, 1)) / tries)
    })
    return argmaxOf(scores)
  }
  // The steps of a rollout from a leaf, at most `horizon` of them.
  const rollout = (s: S, k: Key, horizon: number): SimulatorStep<S>[] => {
    const steps: SimulatorStep<S>[] = []
    let cur = s
    for (let t = 0; t < Math.min(horizon, rolloutDepth); t++) {
      if (simulator.mover(cur) === undefined) break
      const actions = simulator.actions(cur)
      const a =
        options.rollout === undefined
          ? (actions[Math.min(actions.length - 1, Math.floor(u1(foldIn(k, 2 * t)) * actions.length))] as A)
          : options.rollout(cur, actions, foldIn(k, 2 * t))
      const r = simulator.step(cur, a, foldIn(k, 2 * t + 1))
      steps.push(r)
      cur = r.state
      if (r.terminal || r.truncated === true) break
    }
    return steps
  }
  return {
    name,
    config: {
      ...options.config,
      c,
      puct,
      gamma,
      ...(Number.isFinite(depth) ? { depth } : {}),
      ...(Number.isFinite(rolloutDepth) ? { rolloutDepth } : {}),
    } as Json,
    schema: channels({
      metrics: {
        simulations: { description: treeSearchChannels.simulations.description },
        rootValue: { description: treeSearchChannels.rootValue.description, direction: 'higher' },
        best: { description: treeSearchChannels.best.description },
      },
      messages: {
        simulation: { description: treeSearchChannels.simulation.description, payload: { path: 'state labels' } },
      },
      tensors: {
        visits: { role: 'state', description: treeSearchChannels.visits.description, shape: ['actions'] },
        values: { role: 'state', description: treeSearchChannels.values.description, shape: ['actions'] },
      },
    }),
    init: () => ({ root: node(root, false), simulations: 0, tally: tallyOf([]), path: [] }),
    step: (s, ctx) => {
      // Down the tree: select by the confidence rule until a step reaches a node not yet expanded, or play ends.
      const edges: Edge<S, A>[] = []
      let nd = s.root
      let k = ctx.key
      let left = depth
      let leaf: MctsNode<S, A> | undefined
      let tail: readonly SimulatorStep<S>[] = []
      let leafValue: ((player: string) => number) | undefined
      while (!nd.terminal && left > 0) {
        const i = select(nd)
        const unvisited = (nd.n[i] ?? 0) + (nd.skipped[i] ?? 0) === 0
        const r = simulator.step(nd.state, nd.actions[i] as A, foldIn(k, 0))
        const sk = keyOf(r.state)
        const reached = nd.children[i] ?? {}
        const existing = Object.hasOwn(reached, sk) ? reached[sk] : undefined
        edges.push({ node: nd, i, sk, step: r })
        if (r.terminal || r.truncated === true) {
          leaf = existing ?? node(r.state, r.terminal)
          break
        }
        if (unvisited || existing === undefined) {
          leaf = existing ?? node(r.state, false)
          const at = leaf
          const v = options.value
          if (at.terminal) break
          if (v !== undefined) leafValue = (p) => v(at.state, p)
          else tail = rollout(r.state, foldIn(k, 1), left - 1)
          break
        }
        nd = existing
        k = foldIn(k, 2)
        left -= 1
      }
      if (edges.length === 0) return { ...s, simulations: s.simulations + 1, path: [s.root.state] }
      // Stopped by the depth at a node already in the tree: it stays as it is, with nothing to come.
      const end = leaf ?? nd
      // Up again: each mover's return from where it moved, the discounted rewards to it then the leaf's value.
      let nan = false
      const seen = (x: number): number => {
        nan ||= Number.isNaN(x)
        return x
      }
      const futures = new Map<string, number>()
      const future = (p: string): number => {
        const known = futures.get(p)
        if (known !== undefined) return known
        let g = leafValue === undefined ? 0 : seen(leafValue(p))
        for (let t = tail.length - 1; t >= 0; t--) g = seen((tail[t] as SimulatorStep<S>).reward(p)) + gamma * g
        futures.set(p, g)
        return g
      }
      const returns = new Map<string, number[]>()
      const returnsOf = (p: string): number[] => {
        const known = returns.get(p)
        if (known !== undefined) return known
        const g = edges.map(() => 0)
        let acc = future(p)
        for (let j = edges.length - 1; j >= 0; j--) {
          acc = seen((edges[j] as Edge<S, A>).step.reward(p)) + gamma * acc
          g[j] = acc
        }
        returns.set(p, g)
        return g
      }
      const backed = edges.map((e, j) => (e.node.mover === undefined ? 0 : (returnsOf(e.node.mover)[j] ?? 0)))
      let child = end
      for (let j = edges.length - 1; j >= 0; j--) {
        const { node: at, i, sk } = edges[j] as Edge<S, A>
        const g = backed[j] ?? 0
        const below = child
        child = {
          ...at,
          visits: at.visits + 1,
          n: at.n.map((x, a) => (a === i && !nan ? x + 1 : x)),
          w: at.w.map((x, a) => (a === i && !nan ? x + g : x)),
          skipped: at.skipped.map((x, a) => (a === i && nan ? x + 1 : x)),
          children: at.children.map((m, a) => (a === i ? { ...m, [sk]: below } : m)),
        }
      }
      return {
        root: child,
        simulations: s.simulations + 1,
        tally: tallyOf([nan ? Number.NaN : 0], s.tally),
        path: [...edges.map((e) => e.node.state), end.state],
      }
    },
    // A reward of -Infinity (a forbidden move) or +Infinity is a verdict the search uses, and the mean of an action that
    // has met both is not a number although nothing is wrong: only a reward or a value that is not a number is skipped.
    tally: (s) => s.tally,
    observe: (s): ObservationOf<TreeSearchChannels> => {
      const { visits, values } = treeSearchSummary(s)
      const best = visits.length === 0 ? 0 : argmaxOf(visits)
      return {
        metrics: {
          simulations: s.simulations,
          rootValue: values[best] ?? 0,
          best: visits[best] ?? 0,
        },
        messages: [{ kind: 'simulation', payload: { path: s.path.map((x) => simulator.label(x)) } }],
        tensors: {
          visits: { role: 'state', value: [...visits] },
          values: { role: 'state', value: [...values] },
        },
      }
    },
  }
}
