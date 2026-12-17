/**
 * Agents built around another agent. `wrappedAgent` takes the agent wrapped, where its state sits in the wrapper's and
 * the wrapper's own learning step, and gives an agent that keeps the wrapped agent's typed channels: a loop writes them
 * as the wrapper acts and learns, beside learn channels of the wrapper's own. `withAllChannels` switches every channel
 * of an agent on, for a run whose subscription says what to record.
 *
 * @index structure Wrapped agent: a wrapper that keeps the wrapped agent's channels.
 */

import { OmaiError } from '../base/index.ts'
import type { Key } from '../random/index.ts'
import {
  type ChannelTable,
  channelInfo,
  channelLogs,
  channelSources,
  channelWriter,
  type LogContext,
  type LogSpec,
  observedOn,
  type Run,
  type Stepped,
} from '../trace/index.ts'
import { type Agent, type AgentRecording, actAndRecord, learnAndRecord, type Transition } from './agent.ts'
import type { LearnReport, ObservableAgent, PerStep } from './observable-agent.ts'

/**
 * What a wrapper declares around an agent with state `G`: an {@link Agent} over its own state `H` whose `act` and
 * `greedy` are the wrapped agent's, on `inner(state)`.
 */
export interface AgentWrapper<H, G, O, A> extends Omit<Agent<H, O, A>, 'act' | 'greedy' | 'learn' | 'recording'> {
  /** The wrapped agent's state inside the wrapper's. */
  inner(state: H): G
  /**
   * The wrapper's learning step. The update of the wrapped agent that its channels are to report goes through
   * `learnInner`, once; further updates (from model rollouts, say) call the wrapped agent's `learn` and write nothing.
   */
  learn(
    state: H,
    transition: Transition<O, A>,
    key: Key,
    learnInner: (state: G, transition: Transition<O, A>, key: Key) => G,
  ): H
}

/** The learn channels a wrapper adds to the wrapped agent's, and how to read them off its own step. */
export interface WrapperChannels<H, O, A, V> {
  /** Named `learn/...`. A name the wrapped agent has as well is the wrapper's. */
  readonly channels: { readonly learn: ChannelTable<V> }
  report(state: H, transition: Transition<O, A>, previous: H): LearnReport<V>
}

/** The choice `C` over the channels `L` as it stands once channels beside `L` join them: `'all'` named channel by channel. */
export type CarriedChoices<C, L> = [C] extends ['all'] ? { readonly [N in keyof L]: true } : C

type Choice = 'all' | Readonly<Record<string, boolean | LogSpec | undefined>>

// What an observable agent offers, by name only: enough to carry or switch on channels without knowing their types.
interface Watchable<G, O, A> extends Agent<G, O, A> {
  readonly channels: {
    readonly learn: Readonly<Record<string, unknown>>
    readonly act: Readonly<Record<string, unknown>>
  }
  withObservables(choices: { readonly learn?: Choice; readonly act?: Choice }): Watchable<G, O, A>
  query(
    state: G,
    observation: O,
    key: Key,
  ): { readonly action: A; readonly observed: Readonly<Record<string, unknown>> }
  observed(run: Run): Readonly<Record<string, unknown>>
}

const isWatchable = <G, O, A>(agent: Agent<G, O, A>): agent is Watchable<G, O, A> => 'withObservables' in agent

/**
 * The agent with every typed channel on, so that a run records whichever of them its subscription names: nothing is
 * computed for one that is not asked for. An agent without channels is returned as it is.
 *
 * @param agent - The agent.
 * @returns The agent with all its learn and act channels switched on.
 * @concept agents
 * @example
 * ```ts
 * import { policyAgent, withAllChannels } from 'omai-engine/rl'
 * const agent = policyAgent(() => 1)
 * withAllChannels(agent) === agent // => true
 * ```
 */
export function withAllChannels<G, O, A>(agent: Agent<G, O, A>): Agent<G, O, A> {
  return isWatchable(agent) ? agent.withObservables({ learn: 'all', act: 'all' }) : agent
}

/**
 * An agent around another one that keeps its typed channels. With channels of its own (`channels` and `report`) the
 * result is observable even when the agent wrapped is not.
 *
 * @param inner - The agent wrapped.
 * @param wrapper - The wrapper: its state around the wrapped one, its learning step and, at will, learn channels.
 * @returns The wrapper as an agent, with the wrapped agent's choice of channels and none of its own switched on.
 * @throws OmaiError with code `value` for a channel of the wrapper not named `learn/...`.
 * @concept agents
 * @index function Wrap an agent in another and keep its typed channels.
 * @example
 * ```ts
 * import { type Agent, policyAgent, wrappedAgent } from 'omai-engine/rl'
 * import { key } from 'omai-engine/random'
 * // Counts the steps the policy inside it has seen.
 * const counted: Agent<{ inner: null; steps: number }, number, number> = wrappedAgent(policyAgent((o: number) => o + 1), {
 *   name: 'counted', config: {}, inner: (s) => s.inner, init: () => ({ inner: null, steps: 0 }),
 *   learn: (s, t, k, learnInner) => ({ inner: learnInner(s.inner, t, k), steps: s.steps + 1 }),
 * })
 * counted.act(counted.init(key(0)), 1, key(1)) // => 2
 * ```
 */
export function wrappedAgent<H, G, O, A, L, Q, LC, QC, V extends PerStep<V>>(
  inner: ObservableAgent<G, O, A, L, Q, LC, QC>,
  wrapper: AgentWrapper<H, G, O, A> & WrapperChannels<H, O, A, V>,
): ObservableAgent<H, O, A, L & V, Q, CarriedChoices<LC, L>, QC>
export function wrappedAgent<H, G, O, A, L, Q, LC, QC>(
  inner: ObservableAgent<G, O, A, L, Q, LC, QC>,
  wrapper: AgentWrapper<H, G, O, A>,
): ObservableAgent<H, O, A, L, Q, LC, QC>
export function wrappedAgent<H, G, O, A, V extends PerStep<V>>(
  inner: Agent<G, O, A>,
  wrapper: AgentWrapper<H, G, O, A> & WrapperChannels<H, O, A, V>,
): ObservableAgent<H, O, A, V, Record<never, never>>
export function wrappedAgent<H, G, O, A>(inner: Agent<G, O, A>, wrapper: AgentWrapper<H, G, O, A>): Agent<H, O, A>
export function wrappedAgent<H, G, O, A>(
  inner: Agent<G, O, A>,
  wrapper: AgentWrapper<H, G, O, A> & Partial<WrapperChannels<H, O, A, Record<string, Stepped<unknown>>>>,
): Agent<H, O, A> {
  const { inner: lift, learn: learnStep, channels, report, ...rest } = wrapper
  const own: ChannelTable<Record<string, Stepped<unknown>>> = channels?.learn ?? {}
  const ownNames = Object.keys(own)
  const stray = ownNames.find((name) => !name.startsWith('learn/'))
  if (stray !== undefined)
    throw new OmaiError('value', `${wrapper.name}: a learn channel is named 'learn/...', not '${stray}'`)
  const observable = isWatchable(inner) || ownNames.length > 0
  const listing = {
    learn: { ...(isWatchable(inner) ? inner.channels.learn : {}), ...channelInfo('learn', own) },
    act: isWatchable(inner) ? inner.channels.act : {},
  }

  const act = (state: H, observation: O, key: Key): A => inner.act(lift(state), observation, key)
  const greedy = (state: H, observation: O): A => inner.greedy(lift(state), observation)
  const learn = (state: H, transition: Transition<O, A>, key: Key): H =>
    learnStep(state, transition, key, (g, t, k) => inner.learn(g, t, k))

  // The wrapped agent writes through this: a name the wrapper has as well is left to the wrapper.
  const outside = (ctx: Pick<LogContext, 'wants' | 'log'>): Pick<LogContext, 'wants' | 'log'> => ({
    wants: (path) => !Object.hasOwn(own, path) && ctx.wants(path),
    log: (path, value) => ctx.log(path, value),
  })

  const recordingOf = (
    wrapped: Agent<G, O, A>,
    logs: Readonly<Record<string, LogSpec>>,
  ): AgentRecording<H, O, A> | undefined => {
    const carried = wrapped.recording
    const mine = Object.keys(logs)
    if (carried === undefined && mine.length === 0) return undefined
    const kept = Object.entries(carried?.logs ?? {}).filter(([name]) => !Object.hasOwn(own, name))
    const sources = Object.entries(channelSources(own)).filter(([name]) => mine.includes(name))
    return {
      table: { ...carried?.table, ...own },
      logs: { ...Object.fromEntries(kept), ...logs },
      sources: { ...carried?.sources, ...Object.fromEntries(sources) },
      act(agent, state, observation, key, ctx) {
        const g = lift(state)
        if (agent.act === act) return actAndRecord(wrapped, g, observation, key, outside(ctx))
        // A copy replaced `act`: it decides, and the wrapped channels still say what lay behind the choice.
        const action = agent.act(state, observation, key)
        return actAndRecord({ ...wrapped, act: () => action }, g, observation, key, outside(ctx))
      },
      learn(agent, state, transition, key, ctx) {
        const next =
          agent.learn === learn
            ? learnStep(state, transition, key, (g, t, k) => learnAndRecord(wrapped, g, t, k, outside(ctx)))
            : agent.learn(state, transition, key)
        if (mine.length > 0 && report !== undefined) {
          const values = report(next, transition, state)
          const write = channelWriter(ctx, own)
          for (const name of mine) {
            const value = values[name]
            if (value !== undefined) write(name, value)
          }
        }
        return next
      },
    }
  }

  const switched = (
    base: Agent<H, O, A>,
    wrapped: Agent<G, O, A>,
    logs: Readonly<Record<string, LogSpec>>,
  ): Agent<H, O, A> => {
    const { recording: _before, ...kept } = base
    const recording = recordingOf(wrapped, logs)
    const plain: Agent<H, O, A> = { ...kept, ...(recording === undefined ? {} : { recording }) }
    if (!observable) return plain
    const surface = {
      channels: listing,
      // Methods, not closures over this agent: a copy with something else changed keeps the change.
      withObservables(this: Agent<H, O, A>, choices: { readonly learn?: Choice; readonly act?: Choice }) {
        const theirs = isWatchable(wrapped)
          ? Object.keys(wrapped.channels.learn).filter((name) => !Object.hasOwn(own, name))
          : []
        const asked = choices.learn
        const named = [...theirs, ...ownNames]
        const unknown =
          asked === undefined || asked === 'all' ? undefined : Object.keys(asked).find((n) => !named.includes(n))
        const acts = isWatchable(wrapped) || choices.act === 'all' ? [] : Object.keys(choices.act ?? {})
        if (unknown !== undefined || acts.length > 0)
          throw new OmaiError(
            'value',
            `${this.name}: no channel '${unknown ?? acts[0]}' (there are ${named.join(', ') || 'none'})`,
          )
        const among = (names: readonly string[]): Exclude<Choice, 'all'> => {
          if (asked === undefined) return {}
          if (asked === 'all') return Object.fromEntries(names.map((name) => [name, true]))
          return Object.fromEntries(Object.entries(asked).filter(([name]) => names.includes(name)))
        }
        const next = isWatchable(wrapped)
          ? wrapped.withObservables({
              learn: among(theirs),
              ...(choices.act === undefined ? {} : { act: choices.act }),
            })
          : wrapped
        return switched(this, next, channelLogs(own, among(ownNames), this.name))
      },
      query(this: Agent<H, O, A>, state: H, observation: O, key: Key) {
        const action = this.act(state, observation, key)
        const observed = isWatchable(wrapped) ? wrapped.query(lift(state), observation, key).observed : {}
        return { action, observed }
      },
      observed: (run: Run): Readonly<Record<string, unknown>> => {
        const theirs = isWatchable(wrapped) ? wrapped.observed(run) : {}
        const mine = observedOn(run, own, Object.keys(logs), 'all')
        // The series are read when first asked for, so the getters are carried over, not their values.
        const out: Record<string, unknown> = {}
        return Object.defineProperties(out, {
          ...Object.getOwnPropertyDescriptors(theirs),
          ...Object.getOwnPropertyDescriptors(mine),
        })
      },
    }
    return { ...plain, ...surface }
  }
  return switched({ ...rest, act, greedy, learn }, inner, {})
}
