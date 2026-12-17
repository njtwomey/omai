/**
 * Typed, opt-in channels on an agent: what a learning step can report, and what lies behind an action. An agent declares
 * a `ChannelTable` for each, describes one decision as steps (the action, and one per act channel, each computed when
 * first asked for) and says how to read each learn channel off a learning step. `act` is the action step of that
 * description, so it cannot disagree with what is reported. With nothing switched on no channel is computed, and no key
 * or number differs from an agent without them.
 *
 * @index structure Observable agent: typed learn and act channels switched on by name.
 */

import { OmaiError } from '../base/index.ts'
import type { Key } from '../random/index.ts'
import {
  type ChannelChoices,
  type ChannelIndex,
  type ChannelSources,
  type ChannelTable,
  type Chosen,
  channelInfo,
  channelLogs,
  channelSources,
  channelWriter,
  type LogSpec,
  observedOn,
  type Run,
  type Step,
  type Stepped,
  type Steps,
  steps,
  type Written,
  type WrittenChoices,
} from '../trace/index.ts'
import type { Agent, AgentRecording, Transition } from './agent.ts'

/** Channels that each hold one value per step: per learning step, or per decision. */
export type PerStep<V> = { readonly [N in keyof V]: Stepped<unknown> }

/** One value of each channel of `V`. */
export type StepValues<V> = { readonly [N in keyof V]: Written<V[N]> }

/** The channels of an agent: what a learning step can report (`L`), and what lies behind an action (`Q`). */
export interface AgentChannels<L, Q> {
  /** Named `learn/...`. */
  readonly learn: ChannelTable<L>
  /** Named `act/...`. */
  readonly act: ChannelTable<Q>
}

/** One decision, described once: the action, and what lies behind it, each computed when first asked for. */
export interface Decision<A, Q> {
  /** The action `act` gives. */
  readonly action: Step<A>
  /** A step per act channel. */
  readonly channels: { readonly [N in keyof Q]: Step<Written<Q[N]>> }
}

/** How to read each learn channel off a learning step; a value is computed only when its channel is on. */
export type LearnReport<L> = { readonly [N in keyof L]: () => Written<L[N]> }

/** What an agent with channels declares: an {@link Agent} with `decide` in the place of `act`. */
export interface ObservableAgentParticular<G, O, A, L, Q> extends Omit<Agent<G, O, A>, 'act' | 'recording'> {
  readonly channels: AgentChannels<L, Q>
  /** The behaviour policy as steps, made with `step('label', compute)`. It draws from keys derived from `key` only. */
  decide(state: G, observation: O, key: Key, step: Steps): Decision<A, Q>
  /** The learn channels of the step that took `previous` to `state` by folding in `transition`. */
  report(state: G, transition: Transition<O, A>, previous: G): LearnReport<L>
}

/** What an agent can report, listed by side and by name: `agent.channels.act['act/values'].description`. */
export interface AgentChannelListing<L, Q> {
  /** What a learning step can report. */
  readonly learn: ChannelIndex<L>
  /** What can lie behind an action. */
  readonly act: ChannelIndex<Q>
}

/** One decision asked about: the action, and the act channels switched on (`C`). */
export interface AgentQuery<A, Q, C> {
  /** The action `act` gives for the same state, observation and key. */
  readonly action: A
  readonly observed: Chosen<StepValues<Q>, C>
}

/** The choice of nothing: the default of an agent's `withObservables`. */
export type NoAgentChannels = Record<never, never>

/** The channels switched on (`LC` of `L`, `QC` of `Q`) as a run holds them: a series each. */
export type AgentObserved<L, Q, LC, QC> = Chosen<L, LC> & Chosen<Q, QC>

/**
 * An agent with typed channels, those switched on being `LC` (learn) and `QC` (act). It is an {@link Agent}: every loop
 * and wrapper takes it, and a loop writes what is switched on as it runs.
 */
export interface ObservableAgent<G, O, A, L, Q, LC = NoAgentChannels, QC = NoAgentChannels> extends Agent<G, O, A> {
  /** What this agent can report: name, side, description and type of each channel. */
  readonly channels: AgentChannelListing<L, Q>
  /**
   * The same agent with these channels switched on and every other off. A choice is `true`, `false`, a `Log` to thin
   * the series of a run, or `'all'` for a whole side.
   */
  withObservables<
    const U extends ChannelChoices<L> = NoAgentChannels,
    const W extends ChannelChoices<Q> = NoAgentChannels,
  >(choices: {
    readonly learn?: WrittenChoices<U, L>
    readonly act?: WrittenChoices<W, Q>
  }): ObservableAgent<G, O, A, L, Q, U, W>
  /** The action for an observation and what lies behind it, without learning or writing anything. */
  query(state: G, observation: O, key: Key): AgentQuery<A, Q, QC>
  /** The channels switched on, read from the tape of a run of this agent, each when first asked for. */
  observed(run: Run): AgentObserved<L, Q, LC, QC>
}

/**
 * An agent with typed, opt-in channels.
 *
 * @param particular - The agent, with its channels, `decide` in the place of `act`, and `report`.
 * @returns The agent, with `channels`, `withObservables`, `query` and `observed`; nothing is switched on.
 * @throws OmaiError with code `value` for a channel not named after its side (`learn/...`, `act/...`).
 * @concept agents
 * @index function Give an agent typed, opt-in learn and act channels.
 * @example
 * ```ts
 * import { observableAgent } from 'omai-engine/rl'
 * import { argmaxOf } from 'omai-engine/base'
 * import { key } from 'omai-engine/random'
 * import { fromVector, toFlat } from 'omai-engine/tensor'
 * import { stepChannels, type TensorSteps } from 'omai-engine/trace'
 * // Keeps the reward each of two actions has paid, and takes the one paid more.
 * const agent = observableAgent<number[], null, number, { 'learn/totals': TensorSteps }, { 'act/values': TensorSteps }>({
 *   name: 'paid', config: {}, init: () => [0, 0],
 *   channels: {
 *     learn: { 'learn/totals': stepChannels.float64('the reward each action has paid', 'actions') },
 *     act: { 'act/values': stepChannels.float64('what each action is worth', 'actions') },
 *   },
 *   decide: (s, _observation, _key, step) => ({
 *     action: step('action', () => argmaxOf(s)),
 *     channels: { 'act/values': step('act/values', () => fromVector(s)) },
 *   }),
 *   report: (s) => ({ 'learn/totals': () => fromVector(s) }),
 *   learn: (s, t) => s.map((total, a) => (a === t.action ? total + t.reward : total)),
 *   greedy: (s) => argmaxOf(s),
 * })
 * const asked = agent.withObservables({ act: { 'act/values': true } }).query([1, 3], null, key(0))
 * asked.action // => 1
 * toFlat(asked.observed['act/values']) // => [1, 3]
 * Object.keys(agent.query([1, 3], null, key(0)).observed) // => []
 * ```
 */
export function observableAgent<G, O, A, L extends PerStep<L>, Q extends PerStep<Q>>(
  particular: ObservableAgentParticular<G, O, A, L, Q>,
): ObservableAgent<G, O, A, L, Q> {
  const { channels, decide: _decide, report: _report, ...rest } = particular
  for (const [side, table] of Object.entries({ learn: channels.learn, act: channels.act })) {
    const stray = Object.keys(table).find((name) => !name.startsWith(`${side}/`))
    if (stray !== undefined)
      throw new OmaiError('value', `${particular.name}: a ${side} channel is named '${side}/...', not '${stray}'`)
  }
  const all: ChannelTable<unknown> = { ...channels.learn, ...channels.act }
  const listing: AgentChannelListing<L, Q> = {
    learn: channelInfo('learn', channels.learn),
    act: channelInfo('act', channels.act),
  }
  const plain = steps()
  const act = (state: G, observation: O, key: Key): A => particular.decide(state, observation, key, plain).action()
  const actOn = (logs: Readonly<Record<string, LogSpec>>): (keyof Q & string)[] =>
    Object.keys(logs).filter((name): name is keyof Q & string => Object.hasOwn(channels.act, name))

  const sources: ChannelSources<string> = channelSources(all)
  const recordingOf = (logs: Readonly<Record<string, LogSpec>>): AgentRecording<G, O, A> => {
    const learnt = Object.keys(logs).filter((name): name is keyof L & string => Object.hasOwn(channels.learn, name))
    const behind = actOn(logs)
    return {
      table: all,
      logs,
      sources: Object.fromEntries(Object.entries(sources).filter(([name]) => Object.hasOwn(logs, name))),
      act(agent, state, observation, key, ctx) {
        if (behind.length === 0) return agent.act(state, observation, key)
        const decision = particular.decide(state, observation, key, plain)
        // A wrapper that replaced `act` decides; the channels still say what lay behind the choice it wrapped.
        const action = agent.act === act ? decision.action() : agent.act(state, observation, key)
        const write = channelWriter(ctx, channels.act)
        for (const name of behind) write(name, decision.channels[name])
        return action
      },
      learn(agent, state, transition, key, ctx) {
        const next = agent.learn(state, transition, key)
        if (learnt.length > 0) {
          const values = particular.report(next, transition, state)
          const write = channelWriter(ctx, channels.learn)
          for (const name of learnt) write(name, values[name])
        }
        return next
      },
    }
  }

  const switched = <LC, QC>(
    base: Agent<G, O, A>,
    logs: Readonly<Record<string, LogSpec>>,
  ): ObservableAgent<G, O, A, L, Q, LC, QC> => {
    const { recording: _before, ...kept } = base
    const names = Object.keys(logs)
    const behind = actOn(logs)
    return {
      ...kept,
      channels: listing,
      ...(names.length === 0 ? {} : { recording: recordingOf(logs) }),
      // Methods, not closures over this agent: a copy with something else changed keeps the change.
      withObservables<const U extends ChannelChoices<L>, const W extends ChannelChoices<Q>>(
        this: Agent<G, O, A>,
        choices: { readonly learn?: WrittenChoices<U, L>; readonly act?: WrittenChoices<W, Q> },
      ): ObservableAgent<G, O, A, L, Q, U, W> {
        return switched<U, W>(this, {
          ...channelLogs(channels.learn, choices.learn as ChannelChoices<L> | undefined, particular.name),
          ...channelLogs(channels.act, choices.act as ChannelChoices<Q> | undefined, particular.name),
        })
      },
      query(this: Agent<G, O, A>, state: G, observation: O, key: Key): AgentQuery<A, Q, QC> {
        const decision = particular.decide(state, observation, key, steps())
        const action = this.act === act ? decision.action() : this.act(state, observation, key)
        const observed: Record<string, unknown> = {}
        for (const name of behind) observed[name] = decision.channels[name]()
        return { action, observed: observed as Chosen<StepValues<Q>, QC> }
      },
      observed: (run: Run): AgentObserved<L, Q, LC, QC> =>
        observedOn(run, all, names, 'all') as AgentObserved<L, Q, LC, QC>,
    }
  }
  return switched({ ...rest, act }, {})
}
