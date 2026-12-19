/**
 * AND-OR search (Russell and Norvig, section 4.3): planning when an action may lead to any of several states. The
 * solution is not a path but a conditional plan, which says what to do in every state that can turn up: the planner
 * chooses at OR nodes (which action) and must cover every outcome at AND nodes. It is a depth-first search that refuses
 * to revisit a state on its own branch, so it finds plans without loops.
 */

import { OmaiError } from '../base/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  type ObservationOf,
  type ObservedMessage,
  runAlgorithm,
  type Stepped,
  stepChannel,
  stepChannels,
  type TraceSchema,
  valueTypes,
} from '../trace/index.ts'
import { type SearchRunOptions, type StateKey, stateKeyOf } from './problem.ts'

/**
 * A nondeterministic problem: each action has a set of possible results.
 *
 * @concept planning-under-uncertainty
 */
export interface AndOrProblem<S, A> {
  readonly initial: S
  actions(state: S): readonly A[]
  /** Every state the action may lead to, at least one. */
  results(state: S, action: A): readonly S[]
  isGoal(state: S): boolean
  key?(state: S): StateKey
  label?(state: S): string
}

/** A conditional plan: nothing to do (at a goal), or an action and a plan for each state it may lead to. */
export type ConditionalPlan<S, A> =
  | { readonly kind: 'done' }
  | {
      readonly kind: 'act'
      readonly action: A
      /** A plan for each state the action may lead to, in the order the problem gives them. */
      readonly branches: readonly { readonly state: S; readonly plan: ConditionalPlan<S, A> }[]
    }

/** Options of {@link andOrSearch}. */
export interface AndOrOptions extends SearchRunOptions {
  /** The most states visited (default 100000). */
  readonly maxVisits?: number
}

/** The state of {@link andOrSearchAlgorithm}. */
export interface AndOrState<S, A> {
  readonly status: 'running' | 'solved' | 'failure'
  /** The plan, once found. */
  readonly plan: ConditionalPlan<S, A> | null
  /** States visited (OR nodes), repeats included. */
  readonly visited: number
  /** Branches cut because a state repeats on them. */
  readonly loops: number
  /** The states on the branch being explored, the initial one first. */
  readonly branch: readonly S[]
}

interface Choice<S, A> {
  readonly state: S
  readonly actions: readonly A[]
  /** The action being tried. */
  index: number
  /** Its outcomes, and the plans found for the first of them. */
  outcomes: readonly S[]
  plans: { readonly state: S; readonly plan: ConditionalPlan<S, A> }[]
}

interface Searching<S, A> extends AndOrState<S, A> {
  status: 'running' | 'solved' | 'failure'
  plan: ConditionalPlan<S, A> | null
  visited: number
  loops: number
  branch: S[]
  readonly stack: Choice<S, A>[]
  /** The state the next step visits. */
  next: { readonly state: S } | undefined
  events: VisitEvent[]
}

/** One record of the `visit` channel: a state reached, and what came of it or of one of its ancestors. */
export type VisitEvent = {
  readonly state: string
  readonly depth: number
  /** `'goal'`, `'loop'`, `'dead end'`, `'try'` (an action chosen), `'solved'` or `'failed'` (every action tried). */
  readonly event: string
  readonly action: string | null
  /** The states the chosen action may lead to. */
  readonly outcomes: readonly string[]
}

/** What {@link andOrSearchAlgorithm} writes. */
export interface AndOrChannels {
  readonly visited: CountSteps
  readonly loops: CountSteps
  readonly depth: CountSteps
  readonly visit: Stepped<readonly VisitEvent[]>
}

/**
 * The channels of {@link andOrSearchAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { andOrChannels } from 'omai-engine/search'
 * Object.keys(andOrChannels) // => ['visited', 'loops', 'depth', 'visit']
 * ```
 */
export const andOrChannels: ChannelTable<AndOrChannels> = {
  visited: stepChannels.integer('states visited'),
  loops: stepChannels.integer('branches cut because a state repeats on them'),
  depth: stepChannels.integer('length of the branch being explored'),
  visit: stepChannel(
    'a state reached and what came of it',
    valueTypes.record({
      state: valueTypes.text(),
      depth: valueTypes.integer(),
      event: valueTypes.text(),
      action: valueTypes.nullable(valueTypes.text()),
      outcomes: valueTypes.list(valueTypes.text()),
    }),
  ),
}

const SCHEMA: TraceSchema = channels({
  metrics: {
    visited: { description: 'states visited' },
    loops: { description: 'branches cut because a state repeats on them' },
    depth: { description: 'length of the branch being explored' },
  },
  messages: {
    visit: {
      description: 'a state reached and what came of it',
      payload: {
        state: 'label',
        depth: 'actions from the start',
        event: 'goal, loop, dead end, try, solved or failed',
        action: 'action tried, or null',
        outcomes: 'states it may lead to',
      },
    },
  },
})

/**
 * AND-OR graph search as a traced algorithm (AIMA figure 4.11): each step visits one state and carries the answer back
 * up as far as it goes. It returns a conditional plan without loops, or failure when there is none (a problem that only
 * repeating an action solves has none).
 *
 * @param problem - The nondeterministic problem.
 * @param options - The visit budget.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for an action with no result.
 * @concept planning-under-uncertainty
 * @index algorithm AND-OR search for a conditional plan.
 * @example
 * ```ts
 * import { vacuumWorld } from 'omai-engine/problems'
 * import { andOrSearchAlgorithm } from 'omai-engine/search'
 * andOrSearchAlgorithm(vacuumWorld()).name // => 'and-or-search'
 * ```
 */
export function andOrSearchAlgorithm<S, A>(
  problem: AndOrProblem<S, A>,
  options: AndOrOptions = {},
): Algorithm<AndOrState<S, A>, keyof AndOrChannels> {
  const maxVisits = options.maxVisits ?? 100_000
  if (!(Number.isInteger(maxVisits) && maxVisits >= 1)) {
    throw new OmaiError('value', `andOrSearch: maxVisits ${maxVisits} must be a positive integer`)
  }
  const id = stateKeyOf(problem)
  const label = (s: S): string => problem.label?.(s) ?? String(id(s))

  const note = (s: Searching<S, A>, state: S, event: string, depth: number, choice?: Choice<S, A>): void => {
    s.events.push({
      state: label(state),
      depth,
      event,
      action: choice === undefined ? null : String(choice.actions[choice.index]),
      outcomes: choice === undefined ? [] : choice.outcomes.map(label),
    })
  }

  /** Take up the action of a choice: its first outcome is visited next. */
  const attempt = (s: Searching<S, A>, choice: Choice<S, A>): void => {
    const action = choice.actions[choice.index] as A
    choice.outcomes = problem.results(choice.state, action)
    if (choice.outcomes.length === 0) {
      throw new OmaiError('value', `andOrSearch: the action ${String(action)} leads nowhere`)
    }
    choice.plans = []
    s.next = { state: choice.outcomes[0] as S }
    note(s, choice.state, 'try', s.stack.length - 1, choice)
  }

  /** Carry a result up the branch: a plan for the state just visited, or null for its failure. */
  const settle = (s: Searching<S, A>, found: ConditionalPlan<S, A> | null): void => {
    let result = found
    for (;;) {
      const choice = s.stack.at(-1)
      if (choice === undefined) {
        s.plan = result
        s.status = result === null ? 'failure' : 'solved'
        s.next = undefined
        return
      }
      if (result === null) {
        // The choice stays on the branch while it has another action to try.
        if (choice.index + 1 < choice.actions.length) {
          choice.index += 1
          attempt(s, choice)
          return
        }
        s.stack.pop()
        s.branch.pop()
        note(s, choice.state, 'failed', s.stack.length)
        continue
      }
      choice.plans.push({ state: choice.outcomes[choice.plans.length] as S, plan: result })
      if (choice.plans.length < choice.outcomes.length) {
        s.next = { state: choice.outcomes[choice.plans.length] as S }
        return
      }
      s.stack.pop()
      s.branch.pop()
      note(s, choice.state, 'solved', s.stack.length, choice)
      result = { kind: 'act', action: choice.actions[choice.index] as A, branches: choice.plans }
    }
  }

  const visit = (s: Searching<S, A>, state: S): void => {
    s.visited += 1
    if (problem.isGoal(state)) {
      note(s, state, 'goal', s.stack.length)
      settle(s, { kind: 'done' })
      return
    }
    const k = id(state)
    if (s.branch.some((b) => id(b) === k)) {
      s.loops += 1
      note(s, state, 'loop', s.stack.length)
      settle(s, null)
      return
    }
    const actions = problem.actions(state)
    if (actions.length === 0) {
      note(s, state, 'dead end', s.stack.length)
      settle(s, null)
      return
    }
    const choice: Choice<S, A> = { state, actions, index: 0, outcomes: [], plans: [] }
    s.stack.push(choice)
    s.branch.push(state)
    attempt(s, choice)
  }

  const algorithm: Algorithm<Searching<S, A>> = {
    name: 'and-or-search',
    config: { maxVisits },
    schema: SCHEMA,
    init: () => ({
      status: 'running',
      plan: null,
      visited: 0,
      loops: 0,
      branch: [],
      stack: [],
      next: { state: problem.initial },
      events: [],
    }),
    step: (s) => {
      s.events = []
      if (s.next !== undefined) visit(s, s.next.state)
      return s
    },
    done: (s) => {
      if (s.status === 'solved') return 'converged'
      if (s.status === 'failure') return 'completed'
      return s.visited >= maxVisits ? 'completed' : undefined
    },
    reason: (s) => {
      if (s.status === 'solved') return 'a plan covers every outcome'
      if (s.status === 'failure') return 'no plan without loops exists'
      return s.visited >= maxVisits ? `maximum number of visits (${maxVisits}) reached` : undefined
    },
    observe: (s): ObservationOf<AndOrChannels> => {
      const messages: ObservedMessage<AndOrChannels>[] = s.events.map((payload) => ({ kind: 'visit', payload }))
      return { metrics: { visited: s.visited, loops: s.loops, depth: s.branch.length }, messages }
    },
    snapshot: (s) => ({
      ...s,
      branch: [...s.branch],
      stack: s.stack.map((c) => ({ ...c, plans: [...c.plans] })),
      events: [...s.events],
    }),
  }
  return algorithm as unknown as Algorithm<AndOrState<S, A>, keyof AndOrChannels>
}

/** The outcome of {@link andOrSearch}. */
export interface AndOrResult<S, A> {
  readonly status: 'solved' | 'failure' | 'budget'
  readonly plan: ConditionalPlan<S, A> | null
  readonly visited: number
  readonly loops: number
}

/**
 * A conditional plan for a problem whose actions have several outcomes (see {@link andOrSearchAlgorithm}).
 *
 * @param problem - The problem.
 * @param options - The visit budget and tracing.
 * @returns The plan, if one exists without loops, and the effort.
 * @concept planning-under-uncertainty
 * @index function Plan for every outcome of nondeterministic actions.
 * @example
 * ```ts
 * import { vacuumWorld } from 'omai-engine/problems'
 * import { andOrSearch, planToText } from 'omai-engine/search'
 * planToText(andOrSearch(vacuumWorld()).plan) // => 'Suck; if 5: [Right; Suck] else: []'
 * ```
 */
export function andOrSearch<S, A>(problem: AndOrProblem<S, A>, options: AndOrOptions = {}): AndOrResult<S, A> {
  const { maxVisits = 100_000, ...run } = options
  const { state } = runAlgorithm(andOrSearchAlgorithm(problem, options), { ...run, maxSteps: maxVisits })
  return {
    status: state.status === 'running' ? 'budget' : state.status,
    plan: state.plan,
    visited: state.visited,
    loops: state.loops,
  }
}

/**
 * A conditional plan written out as AIMA writes it: the actions in order, with `if state: [...] else: [...]` where the
 * outcome decides. An outcome that needs no test is not named.
 *
 * @param plan - The plan (null writes `failure`).
 * @param label - How to write a state (default its string form).
 * @returns The plan in words.
 * @example
 * ```ts
 * import { planToText } from 'omai-engine/search'
 * planToText({ kind: 'act', action: 'Right', branches: [{ state: 8, plan: { kind: 'done' } }] }) // => 'Right'
 * ```
 */
export function planToText<S, A>(plan: ConditionalPlan<S, A> | null, label: (state: S) => string = String): string {
  if (plan === null) return 'failure'
  const write = (p: ConditionalPlan<S, A>): string => {
    if (p.kind === 'done') return ''
    const head = String(p.action)
    if (p.branches.length === 1) {
      const rest = write((p.branches[0] as { plan: ConditionalPlan<S, A> }).plan)
      return rest === '' ? head : `${head}; ${rest}`
    }
    const branches = p.branches.map((b, i) => {
      const body = `[${write(b.plan)}]`
      return i === p.branches.length - 1 ? `else: ${body}` : `${i === 0 ? 'if' : 'elif'} ${label(b.state)}: ${body}`
    })
    return `${head}; ${branches.join(' ')}`
  }
  return write(plan)
}
