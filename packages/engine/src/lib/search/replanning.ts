/**
 * Search while acting: D* Lite (Koenig and Likhachev, 2002), which plans from the goal back to a moving robot and
 * repairs only the part of the plan that a newly sensed obstacle breaks, and learning real-time A* (Korf, 1990), which
 * moves one step at a time on a heuristic it corrects as it goes, until trial after trial it walks a shortest path.
 * One step of D* Lite is one vertex expanded or one move; one step of LRTA* is one move. `motionGrid` gives both their
 * problems.
 */

import { OmaiError } from '../base/index.ts'
import { BinaryHeap } from '../graph/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  type ObservationOf,
  type ObservedMessage,
  type RealSteps,
  runAlgorithm,
  type Stepped,
  stepChannel,
  stepChannels,
  type TraceSchema,
  valueTypes,
} from '../trace/index.ts'
import { type SearchProblem, type SearchRunOptions, type StateKey, stateKeyOf } from './problem.ts'

const EPS = 1e-9

/**
 * A graph a robot discovers as it walks it: it knows which states neighbour which, assumes a cost for each edge, and
 * learns the true cost (Infinity when the edge is blocked) of the edges around it. Edges are undirected.
 *
 * @concept search-while-acting
 */
export interface ReplanningProblem<S> {
  readonly start: S
  readonly goal: S
  /** The states next to one, in the graph the robot knows the shape of. */
  neighbours(state: S): readonly S[]
  /** The true cost of the edge between neighbours, Infinity when it is blocked: what sensing it reveals. */
  cost(a: S, b: S): number
  /** What the robot assumes of an edge it has not sensed (default `distance`). */
  priorCost?(a: S, b: S): number
  /** A consistent estimate of the cost between any two states, such as the straight-line distance. */
  distance(a: S, b: S): number
  key?(state: S): StateKey
  label?(state: S): string
}

/** Options of {@link dStarLite}. */
export interface DStarLiteOptions extends SearchRunOptions {
  /**
   * How far the robot senses, in hops: the edges of every state within this many steps of where it stands (default 1,
   * which on a grid is seeing whether the eight cells around it are blocked).
   */
  readonly range?: number
  /** The most steps, expansions and moves together (default 1000000). */
  readonly maxSteps?: number
}

interface Queued<S> {
  readonly state: S
  readonly id: StateKey
  readonly k1: number
  readonly k2: number
  readonly seq: number
  alive: boolean
}

/** An edge the robot sensed to be other than it believed (a null cost is blocked). */
export type SensedEdge = { readonly from: string; readonly to: string; readonly cost: number | null }

/** The state of {@link dStarLiteAlgorithm}: where the robot is, the values it plans with and what it has done. */
export interface DStarLiteState<S> {
  readonly position: S
  /** The states walked through, the start first. */
  readonly travelled: readonly S[]
  /** The cost of the walk. */
  readonly cost: number
  readonly moves: number
  /** Vertex expansions so far. */
  readonly expanded: number
  /** Times a sensed change made it repair its plan. */
  readonly replans: number
  readonly status: 'running' | 'arrived' | 'failure'
  /** The cost of the cheapest known way from a state to the goal (Infinity when unknown). */
  value(state: S): number
  /** Whether the plan from where it stands is up to date, so that the next step is a move. */
  settled(): boolean
  /** The path the robot would follow from where it stands, by what it now believes (empty when there is none). */
  plan(): readonly S[]
  /** What it believes of an edge. */
  believed(a: S, b: S): number
}

interface Change<S> {
  readonly from: S
  readonly to: S
  readonly before: number
  readonly after: number
}

interface DState<S> extends DStarLiteState<S> {
  position: S
  travelled: S[]
  cost: number
  moves: number
  expanded: number
  replans: number
  status: 'running' | 'arrived' | 'failure'
  readonly g: Map<StateKey, number>
  readonly rhs: Map<StateKey, number>
  readonly heap: BinaryHeap<Queued<S>>
  readonly queued: Map<StateKey, Queued<S>>
  readonly known: Map<string, number>
  km: number
  last: S
  seq: number
  /** What the last step did. */
  expandedState: { readonly state: S } | undefined
  movedFrom: { readonly state: S } | undefined
  sensed: SensedEdge[]
  planned: { readonly path: S[]; readonly cost: number } | undefined
}

/** One record of the `expand` channel: the vertex processed and its two values (null when infinite). */
export type ExpandedVertex = { readonly state: string; readonly g: number | null; readonly rhs: number | null }

/** One record of the `move` channel. */
export type RobotMove = { readonly from: string; readonly to: string; readonly cost: number }

/** One record of the `sense` channel: the edges found to differ from what was believed. */
export type SensedEdges = { readonly edges: readonly SensedEdge[] }

/** One record of the `path` channel: the plan the robot set out on. */
export type PlannedPath = { readonly path: readonly string[]; readonly cost: number }

/** What {@link dStarLiteAlgorithm} writes. */
export interface DStarLiteChannels {
  readonly expanded: CountSteps
  readonly queue: CountSteps
  readonly moves: CountSteps
  readonly replans: CountSteps
  readonly travelled: RealSteps
  readonly costToGoal: RealSteps
  readonly expand: Stepped<readonly ExpandedVertex[]>
  readonly move: Stepped<readonly RobotMove[]>
  readonly sense: Stepped<readonly SensedEdges[]>
  readonly path: Stepped<readonly PlannedPath[]>
}

const nullable = valueTypes.nullable(valueTypes.real())

/**
 * The channels of {@link dStarLiteAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { dStarLiteChannels } from 'omai-engine/search'
 * Object.keys(dStarLiteChannels).length // => 10
 * ```
 */
export const dStarLiteChannels: ChannelTable<DStarLiteChannels> = {
  expanded: stepChannels.integer('vertex expansions so far'),
  queue: stepChannels.integer('vertices waiting to be processed'),
  moves: stepChannels.integer('moves made'),
  replans: stepChannels.integer('times a sensed change repaired the plan'),
  travelled: stepChannels.real('cost of the walk so far'),
  costToGoal: stepChannels.real('cost to the goal from where the robot stands, by what it believes', 'lower'),
  expand: stepChannel(
    'the vertex processed',
    valueTypes.record({ state: valueTypes.text(), g: nullable, rhs: nullable }),
  ),
  move: stepChannel(
    'a move of the robot',
    valueTypes.record({ from: valueTypes.text(), to: valueTypes.text(), cost: valueTypes.real() }),
  ),
  sense: stepChannel(
    'edges found to differ from what was believed',
    valueTypes.record({
      edges: valueTypes.list(valueTypes.record({ from: valueTypes.text(), to: valueTypes.text(), cost: nullable })),
    }),
  ),
  path: stepChannel(
    'the plan the robot set out on',
    valueTypes.record({ path: valueTypes.list(valueTypes.text()), cost: valueTypes.real() }),
  ),
}

const DSTAR_SCHEMA: TraceSchema = channels({
  metrics: {
    expanded: { description: 'vertex expansions so far' },
    queue: { description: 'vertices waiting to be processed' },
    moves: { description: 'moves made' },
    replans: { description: 'times a sensed change repaired the plan' },
    travelled: { description: 'cost of the walk so far' },
    costToGoal: {
      description: 'cost to the goal from where the robot stands, by what it believes',
      direction: 'lower',
    },
  },
  messages: {
    expand: { description: 'the vertex processed', payload: { state: 'label', g: 'cost to goal', rhs: 'lookahead' } },
    move: { description: 'a move of the robot', payload: { from: 'label', to: 'label', cost: 'true edge cost' } },
    sense: { description: 'edges found to differ from what was believed', payload: { edges: 'ends and true cost' } },
    path: { description: 'the plan the robot set out on', payload: { path: 'labels', cost: 'believed cost' } },
  },
})

const orNull = (x: number): number | null => (Number.isFinite(x) ? x : null)

/**
 * D* Lite as a traced algorithm (the optimised version of Koenig and Likhachev's figure 4): the robot walks from the
 * start to the goal, sensing the edges around it. It plans backwards from the goal, keeping for each vertex its cost to
 * the goal and a one-step lookahead of it; a sensed change makes only the vertices it affects inconsistent, so the next
 * plan expands few of them. Each step expands one vertex or, when the plan is up to date, moves the robot.
 *
 * @param problem - The graph, its true and believed costs and a consistent distance.
 * @param options - The sensing range.
 * @returns The algorithm; its state holds the walk, the values and the current plan.
 * @throws OmaiError with code `value` for a range that is not a non-negative integer.
 * @concept search-while-acting
 * @index algorithm D* Lite, replanning as a robot discovers obstacles.
 * @reference Koenig and Likhachev (2002), D* Lite, AAAI.
 * @example
 * ```ts
 * import { dStarLiteAlgorithm, motionGrid, motionMaps } from 'omai-engine/search'
 * dStarLiteAlgorithm(motionGrid(motionMaps.gap(), { spacing: 5 })).name // => 'd-star-lite'
 * ```
 */
export function dStarLiteAlgorithm<S>(
  problem: ReplanningProblem<S>,
  options: DStarLiteOptions = {},
): Algorithm<DStarLiteState<S>, keyof DStarLiteChannels> {
  const range = options.range ?? 1
  if (!(Number.isInteger(range) && range >= 0)) {
    throw new OmaiError('value', `dStarLite: range ${range} must be a non-negative integer`)
  }
  const id = stateKeyOf(problem)
  const label = (s: S): string => problem.label?.(s) ?? String(id(s))
  const prior = (a: S, b: S): number => problem.priorCost?.(a, b) ?? problem.distance(a, b)
  const edge = (a: S, b: S): string => {
    const x = String(id(a))
    const y = String(id(b))
    return JSON.stringify(x < y ? [x, y] : [y, x])
  }
  const goal = id(problem.goal)
  const believed = (s: DState<S>, a: S, b: S): number => s.known.get(edge(a, b)) ?? prior(a, b)
  const g = (s: DState<S>, u: S): number => s.g.get(id(u)) ?? Number.POSITIVE_INFINITY
  const rhs = (s: DState<S>, u: S): number => s.rhs.get(id(u)) ?? Number.POSITIVE_INFINITY

  const keyOf = (s: DState<S>, u: S): [number, number] => {
    const least = Math.min(g(s, u), rhs(s, u))
    return [least + problem.distance(s.position, u) + s.km, least]
  }

  /** The successor that the cheapest way to the goal goes through, and its cost. */
  const best = (s: DState<S>, u: S): { readonly next: { readonly state: S } | undefined; readonly value: number } => {
    let next: { readonly state: S } | undefined
    let value = Number.POSITIVE_INFINITY
    for (const v of problem.neighbours(u)) {
      const through = believed(s, u, v) + g(s, v)
      if (through < value) {
        next = { state: v }
        value = through
      }
    }
    return { next, value }
  }

  /** Queue a vertex whose two values differ, and unqueue one whose values agree. */
  const update = (s: DState<S>, u: S): void => {
    const k = id(u)
    const old = s.queued.get(k)
    if (old !== undefined) {
      old.alive = false
      s.queued.delete(k)
    }
    if (g(s, u) === rhs(s, u)) return
    const [k1, k2] = keyOf(s, u)
    const entry: Queued<S> = { state: u, id: k, k1, k2, seq: s.seq++, alive: true }
    s.heap.push(entry)
    s.queued.set(k, entry)
  }

  const top = (s: DState<S>): Queued<S> | undefined => {
    let e = s.heap.peek()
    while (e !== undefined && !e.alive) {
      s.heap.pop()
      e = s.heap.peek()
    }
    return e
  }

  /** Whether the plan from the robot is not yet known to be the cheapest. */
  const unsettled = (s: DState<S>): boolean => {
    const first = top(s)
    if (first === undefined) return false
    // Every vertex whose first key ties the robot's is expanded, whatever its second: sums of square roots that are
    // equal on paper differ in their last bits, and the order of such a pair in the queue means nothing.
    const [k1] = keyOf(s, s.position)
    return first.k1 <= k1 + EPS || rhs(s, s.position) > g(s, s.position) + EPS
  }

  const expandOne = (s: DState<S>): void => {
    const first = top(s) as Queued<S>
    s.heap.pop()
    s.queued.delete(first.id)
    const u = first.state
    const [k1, k2] = keyOf(s, u)
    // Its key has grown since it was queued (the robot moved): queue it again where it now belongs.
    if (first.k1 < k1 - EPS || (first.k1 <= k1 + EPS && first.k2 < k2 - EPS)) {
      update(s, u)
      return
    }
    s.expanded += 1
    s.expandedState = { state: u }
    if (g(s, u) > rhs(s, u)) {
      const value = rhs(s, u)
      s.g.set(id(u), value)
      for (const v of problem.neighbours(u)) {
        if (id(v) === goal) continue
        const through = believed(s, v, u) + value
        if (through < rhs(s, v)) s.rhs.set(id(v), through)
        update(s, v)
      }
      return
    }
    const was = g(s, u)
    s.g.set(id(u), Number.POSITIVE_INFINITY)
    for (const v of problem.neighbours(u)) {
      if (id(v) !== goal && rhs(s, v) === believed(s, v, u) + was) s.rhs.set(id(v), best(s, v).value)
      update(s, v)
    }
    update(s, u)
  }

  /** Sense the edges around the robot; return the ones that differ from what it believed. */
  const sense = (s: DState<S>): Change<S>[] => {
    const seen = new Set<StateKey>([id(s.position)])
    const near = [s.position]
    let ring = [s.position]
    for (let hop = 0; hop < range; hop++) {
      const further: S[] = []
      for (const u of ring) {
        for (const v of problem.neighbours(u)) {
          if (seen.has(id(v))) continue
          seen.add(id(v))
          further.push(v)
          near.push(v)
        }
      }
      ring = further
    }
    const changed: Change<S>[] = []
    for (const u of near) {
      for (const v of problem.neighbours(u)) {
        const before = believed(s, u, v)
        const after = problem.cost(u, v)
        s.known.set(edge(u, v), after)
        if (after !== before) changed.push({ from: u, to: v, before, after })
      }
    }
    return changed
  }

  /** Repair the values of the vertices whose edges changed (lines 38 to 47 of the paper's figure). */
  const repair = (s: DState<S>, changed: readonly Change<S>[]): void => {
    for (const { from, to, before, after } of changed) {
      for (const [u, v] of [
        [from, to],
        [to, from],
      ] as const) {
        if (id(u) !== goal) {
          if (before > after) s.rhs.set(id(u), Math.min(rhs(s, u), after + g(s, v)))
          else if (rhs(s, u) === before + g(s, v)) s.rhs.set(id(u), best(s, u).value)
        }
        update(s, u)
      }
    }
  }

  const plan = (s: DState<S>): S[] => {
    if (!Number.isFinite(rhs(s, s.position))) return []
    const path = [s.position]
    const seen = new Set<StateKey>([id(s.position)])
    let u = s.position
    while (id(u) !== goal) {
      const { next } = best(s, u)
      if (next === undefined || seen.has(id(next.state))) return []
      u = next.state
      path.push(u)
      seen.add(id(u))
    }
    return path
  }

  const move = (s: DState<S>): void => {
    const { next, value } = best(s, s.position)
    if (next === undefined || !Number.isFinite(value)) {
      s.status = 'failure'
      return
    }
    s.planned = { path: plan(s), cost: value }
    const from = s.position
    const to = next.state
    s.cost += believed(s, from, to)
    s.position = to
    s.travelled.push(to)
    s.moves += 1
    s.movedFrom = { state: from }
    if (id(to) === goal) {
      s.status = 'arrived'
      return
    }
    const changed = sense(s)
    if (changed.length === 0) return
    s.sensed = changed.map((c) => ({ from: label(c.from), to: label(c.to), cost: orNull(c.after) }))
    s.km += problem.distance(s.last, s.position)
    s.last = s.position
    s.replans += 1
    repair(s, changed)
  }

  const algorithm: Algorithm<DState<S>> = {
    name: 'd-star-lite',
    config: { range },
    schema: DSTAR_SCHEMA,
    init: () => {
      const s: DState<S> = {
        position: problem.start,
        travelled: [problem.start],
        cost: 0,
        moves: 0,
        expanded: 0,
        replans: 0,
        status: id(problem.start) === goal ? 'arrived' : 'running',
        g: new Map(),
        rhs: new Map(),
        heap: new BinaryHeap<Queued<S>>((a, b) => a.k1 - b.k1 || a.k2 - b.k2 || a.seq - b.seq),
        queued: new Map(),
        known: new Map(),
        km: 0,
        last: problem.start,
        seq: 0,
        expandedState: undefined,
        movedFrom: undefined,
        sensed: [],
        planned: undefined,
        value: (u) => g(s, u),
        settled: () => !unsettled(s),
        plan: () => plan(s),
        believed: (a, b) => believed(s, a, b),
      }
      // What the robot can see from the start it knows before it plans.
      sense(s)
      s.rhs.set(goal, 0)
      update(s, problem.goal)
      return s
    },
    step: (s) => {
      s.expandedState = undefined
      s.movedFrom = undefined
      s.sensed = []
      s.planned = undefined
      if (s.status !== 'running') return s
      if (unsettled(s)) expandOne(s)
      else move(s)
      return s
    },
    done: (s) => (s.status === 'arrived' ? 'converged' : s.status === 'failure' ? 'completed' : undefined),
    reason: (s) => {
      if (s.status === 'arrived') return 'the robot reached the goal'
      return s.status === 'failure' ? 'no way to the goal is left' : undefined
    },
    observe: (s): ObservationOf<DStarLiteChannels> => {
      const messages: ObservedMessage<DStarLiteChannels>[] = []
      const u = s.expandedState?.state
      if (u !== undefined) {
        messages.push({ kind: 'expand', payload: { state: label(u), g: orNull(g(s, u)), rhs: orNull(rhs(s, u)) } })
      }
      if (s.planned !== undefined) {
        messages.push({ kind: 'path', payload: { path: s.planned.path.map(label), cost: s.planned.cost } })
      }
      const from = s.movedFrom?.state
      if (from !== undefined) {
        messages.push({
          kind: 'move',
          payload: { from: label(from), to: label(s.position), cost: believed(s, from, s.position) },
        })
      }
      if (s.sensed.length > 0) messages.push({ kind: 'sense', payload: { edges: s.sensed } })
      const ahead = rhs(s, s.position)
      return {
        metrics: {
          expanded: s.expanded,
          queue: s.queued.size,
          moves: s.moves,
          replans: s.replans,
          travelled: s.cost,
          // Unknown, or without end, until a plan reaches the robot.
          ...(Number.isFinite(ahead) ? { costToGoal: ahead } : {}),
        },
        messages,
      }
    },
  }
  return algorithm as unknown as Algorithm<DStarLiteState<S>, keyof DStarLiteChannels>
}

/** The outcome of {@link dStarLite}. */
export interface DStarLiteResult<S> {
  readonly status: 'arrived' | 'failure' | 'budget'
  /** The states walked through. */
  readonly travelled: readonly S[]
  /** The cost of the walk. */
  readonly cost: number
  readonly moves: number
  /** Vertex expansions, over every plan. */
  readonly expanded: number
  readonly replans: number
}

/**
 * Walk to the goal through a graph discovered on the way, replanning with D* Lite (see {@link dStarLiteAlgorithm}).
 *
 * @param problem - The graph, its true and believed costs and a consistent distance.
 * @param options - The sensing range, a step budget and tracing.
 * @returns The walk, its cost and the effort.
 * @concept search-while-acting
 * @index function Walk to a goal past unknown obstacles, replanning with D* Lite.
 * @example
 * ```ts
 * import { dStarLite, motionGrid, motionMaps } from 'omai-engine/search'
 * const walk = dStarLite(motionGrid(motionMaps.gap(), { spacing: 5 }))
 * ;[walk.status, walk.replans > 0] // => ['arrived', true]
 * ```
 */
export function dStarLite<S>(problem: ReplanningProblem<S>, options: DStarLiteOptions = {}): DStarLiteResult<S> {
  const { range: _r, maxSteps = 1_000_000, ...run } = options
  const { state } = runAlgorithm(dStarLiteAlgorithm(problem, options), { ...run, maxSteps })
  return {
    status: state.status === 'running' ? 'budget' : state.status,
    travelled: state.travelled,
    cost: state.cost,
    moves: state.moves,
    expanded: state.expanded,
    replans: state.replans,
  }
}

/** Options of {@link lrtaStar}. */
export interface LrtaStarOptions extends SearchRunOptions {
  /** The most trials, each from the start to the goal (default 1000). */
  readonly maxTrials?: number
  /** The most moves over all trials (default 1000000). */
  readonly maxMoves?: number
}

/** The state of {@link lrtaStarAlgorithm}. */
export interface LrtaStarState<S> {
  readonly position: S
  /** The trial under way, from 1. */
  readonly trial: number
  /** The states of this trial's walk. */
  readonly walk: readonly S[]
  /** The cost of this trial's walk so far. */
  readonly trialCost: number
  /** Estimates this trial has raised. */
  readonly updates: number
  /** Moves over all trials. */
  readonly moves: number
  /** The costs of the finished trials. */
  readonly trialCosts: readonly number[]
  readonly status: 'running' | 'converged' | 'failure'
  /** The current estimate of the cost from a state to the goal. */
  estimate(state: S): number
}

interface LState<S> extends LrtaStarState<S> {
  position: S
  trial: number
  walk: S[]
  trialCost: number
  updates: number
  moves: number
  trialCosts: number[]
  status: 'running' | 'converged' | 'failure'
  readonly learnt: Map<StateKey, number>
  arrived: boolean
  step: { readonly from: S; readonly to: S; readonly estimate: number; readonly raised: boolean } | undefined
  finished: FinishedTrial | undefined
}

/** One record of the `move` channel of LRTA*: the move and the estimate it left behind. */
export type LearnedMove = {
  readonly from: string
  readonly to: string
  readonly estimate: number
  readonly raised: boolean
}

/** One record of the `finished` channel: a finished trial. */
export type FinishedTrial = { readonly trial: number; readonly cost: number; readonly updates: number }

/** What {@link lrtaStarAlgorithm} writes. */
export interface LrtaStarChannels {
  readonly moves: CountSteps
  readonly trial: CountSteps
  readonly trialCost: RealSteps
  readonly updates: CountSteps
  readonly startEstimate: RealSteps
  readonly move: Stepped<readonly LearnedMove[]>
  readonly finished: Stepped<readonly FinishedTrial[]>
}

/**
 * The channels of {@link lrtaStarAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { lrtaStarChannels } from 'omai-engine/search'
 * Object.keys(lrtaStarChannels).length // => 7
 * ```
 */
export const lrtaStarChannels: ChannelTable<LrtaStarChannels> = {
  moves: stepChannels.integer('moves over all trials'),
  trial: stepChannels.integer('the trial under way'),
  trialCost: stepChannels.real('cost of this trial so far'),
  updates: stepChannels.integer('estimates this trial has raised'),
  startEstimate: stepChannels.real('estimated cost from the start, a lower bound that rises to the optimum', 'higher'),
  move: stepChannel(
    'a move and the estimate it left',
    valueTypes.record({
      from: valueTypes.text(),
      to: valueTypes.text(),
      estimate: valueTypes.real(),
      raised: valueTypes.flag(),
    }),
  ),
  finished: stepChannel(
    'a finished trial',
    valueTypes.record({ trial: valueTypes.integer(), cost: valueTypes.real(), updates: valueTypes.integer() }),
  ),
}

const LRTA_SCHEMA: TraceSchema = channels({
  metrics: {
    moves: { description: 'moves over all trials' },
    trial: { description: 'the trial under way' },
    trialCost: { description: 'cost of this trial so far' },
    updates: { description: 'estimates this trial has raised' },
    startEstimate: {
      description: 'estimated cost from the start, a lower bound that rises to the optimum',
      direction: 'higher',
    },
  },
  messages: {
    move: {
      description: 'a move and the estimate it left',
      payload: { from: 'label', to: 'label', estimate: 'new estimate', raised: 'whether it rose' },
    },
    finished: { description: 'a finished trial', payload: { trial: 'number', cost: 'walk', updates: 'raised' } },
  },
})

/**
 * Learning real-time A* as a traced algorithm (Korf, 1990): at each state take the action whose step cost plus
 * estimate of the successor is least, first raising the estimate of the state left to that sum. On reaching the goal it
 * starts again, keeping what it learnt, and stops after a trial that changes nothing: with a consistent heuristic that
 * trial walks a shortest path.
 *
 * @param problem - The problem (its `heuristic` starts the estimates).
 * @param options - The most trials.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for a trial budget that is not a positive integer.
 * @concept search-while-acting
 * @index algorithm LRTA*, real-time search that learns its heuristic.
 * @reference Korf (1990), Real-time heuristic search, Artificial Intelligence 42.
 * @example
 * ```ts
 * import { lrtaStarAlgorithm, motionGrid, motionMaps } from 'omai-engine/search'
 * lrtaStarAlgorithm(motionGrid(motionMaps.gap(), { spacing: 10 })).name // => 'lrta-star'
 * ```
 */
export function lrtaStarAlgorithm<S, A>(
  problem: SearchProblem<S, A>,
  options: LrtaStarOptions = {},
): Algorithm<LrtaStarState<S>, keyof LrtaStarChannels> {
  const maxTrials = options.maxTrials ?? 1000
  if (!(Number.isInteger(maxTrials) && maxTrials >= 1)) {
    throw new OmaiError('value', `lrtaStar: maxTrials ${maxTrials} must be a positive integer`)
  }
  const id = stateKeyOf(problem)
  const label = (s: S): string => problem.label?.(s) ?? String(id(s))
  const estimate = (s: LState<S>, u: S): number =>
    s.learnt.get(id(u)) ?? (problem.isGoal(u) ? 0 : (problem.heuristic?.(u) ?? 0))

  const move = (s: LState<S>): void => {
    const here = s.position
    let chosen: { readonly state: S; readonly cost: number } | undefined
    let least = Number.POSITIVE_INFINITY
    for (const a of problem.actions(here)) {
      const next = problem.result(here, a)
      const stepCost = problem.stepCost === undefined ? 1 : problem.stepCost(here, a, next)
      const through = stepCost + estimate(s, next)
      if (through < least) {
        chosen = { state: next, cost: stepCost }
        least = through
      }
    }
    const was = estimate(s, here)
    // A state with no way on is worth infinity; one that has ways keeps the larger of its old and new estimates.
    const now = Math.max(was, least)
    const raised = now > was + EPS
    if (raised) {
      s.learnt.set(id(here), now)
      s.updates += 1
    }
    if (chosen === undefined) {
      s.status = 'failure'
      return
    }
    s.step = { from: here, to: chosen.state, estimate: now, raised }
    s.position = chosen.state
    s.walk.push(chosen.state)
    s.trialCost += chosen.cost
    s.moves += 1
    if (!problem.isGoal(chosen.state)) return
    s.arrived = true
    s.trialCosts.push(s.trialCost)
    s.finished = { trial: s.trial, cost: s.trialCost, updates: s.updates }
    if (s.updates === 0) s.status = 'converged'
  }

  const algorithm: Algorithm<LState<S>> = {
    name: 'lrta-star',
    config: { maxTrials },
    schema: LRTA_SCHEMA,
    init: () => {
      const s: LState<S> = {
        position: problem.initial,
        trial: 1,
        walk: [problem.initial],
        trialCost: 0,
        updates: 0,
        moves: 0,
        trialCosts: [],
        status: problem.isGoal(problem.initial) ? 'converged' : 'running',
        learnt: new Map(),
        arrived: false,
        step: undefined,
        finished: undefined,
        estimate: (u) => estimate(s, u),
      }
      return s
    },
    step: (s) => {
      s.step = undefined
      s.finished = undefined
      if (s.status !== 'running') return s
      if (s.arrived) {
        s.arrived = false
        s.trial += 1
        s.position = problem.initial
        s.walk = [problem.initial]
        s.trialCost = 0
        s.updates = 0
      }
      move(s)
      return s
    },
    done: (s) => {
      if (s.status === 'converged') return 'converged'
      if (s.status === 'failure') return 'completed'
      return s.arrived && s.trial >= maxTrials ? 'completed' : undefined
    },
    reason: (s) => {
      if (s.status === 'converged') return 'a trial changed no estimate: its walk is a shortest path'
      if (s.status === 'failure') return 'a state has no way on'
      return s.arrived && s.trial >= maxTrials ? `maximum number of trials (${maxTrials}) reached` : undefined
    },
    observe: (s): ObservationOf<LrtaStarChannels> => {
      const messages: ObservedMessage<LrtaStarChannels>[] = []
      if (s.step !== undefined) {
        const { from, to, estimate: after, raised } = s.step
        messages.push({ kind: 'move', payload: { from: label(from), to: label(to), estimate: after, raised } })
      }
      if (s.finished !== undefined) messages.push({ kind: 'finished', payload: s.finished })
      const first = estimate(s, problem.initial)
      return {
        metrics: {
          moves: s.moves,
          trial: s.trial,
          trialCost: s.trialCost,
          updates: s.updates,
          ...(Number.isFinite(first) ? { startEstimate: first } : {}),
        },
        messages,
      }
    },
  }
  return algorithm as unknown as Algorithm<LrtaStarState<S>, keyof LrtaStarChannels>
}

/** The outcome of {@link lrtaStar}. */
export interface LrtaStarResult<S> {
  readonly status: 'converged' | 'failure' | 'budget'
  /** The states of the last trial. */
  readonly path: readonly S[]
  /** The cost of the last finished trial (Infinity when none finished). */
  readonly cost: number
  readonly trials: number
  readonly moves: number
  /** The cost of each finished trial, which falls towards the optimum. */
  readonly trialCosts: readonly number[]
  /** The learnt estimate of the cost from a state to the goal. */
  estimate(state: S): number
}

/**
 * Learn a shortest path by walking, with LRTA* (see {@link lrtaStarAlgorithm}).
 *
 * @param problem - The problem (its `heuristic` starts the estimates).
 * @param options - Trial and move budgets and tracing.
 * @returns The last walk, the cost of each trial and the learnt estimates.
 * @concept search-while-acting
 * @index function Learn a shortest path by repeated walks with LRTA*.
 * @example
 * ```ts
 * import { aStarSearch, lrtaStar, motionGrid, motionMaps } from 'omai-engine/search'
 * const grid = motionGrid(motionMaps.gap(), { spacing: 10 })
 * const learnt = lrtaStar(grid)
 * ;[learnt.status, Math.abs(learnt.cost - aStarSearch(grid).cost) < 1e-9] // => ['converged', true]
 * ```
 */
export function lrtaStar<S, A>(problem: SearchProblem<S, A>, options: LrtaStarOptions = {}): LrtaStarResult<S> {
  const { maxTrials: _t, maxMoves = 1_000_000, ...run } = options
  const { state } = runAlgorithm(lrtaStarAlgorithm(problem, options), { ...run, maxSteps: maxMoves })
  return {
    status: state.status === 'running' ? 'budget' : state.status,
    path: state.walk,
    cost: state.trialCosts.at(-1) ?? Number.POSITIVE_INFINITY,
    trials: state.trialCosts.length,
    moves: state.moves,
    trialCosts: state.trialCosts,
    estimate: state.estimate,
  }
}
