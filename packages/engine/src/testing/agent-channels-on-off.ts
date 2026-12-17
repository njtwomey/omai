// The check every agent with typed channels takes: on or off, it computes the same. Node only; not published.
import { expect } from 'vitest'
import { foldIn, key } from '../lib/random/index.ts'
import { type Env, type ObservableAgent, trainAgent } from '../lib/rl/index.ts'
import { policies, recorder } from '../lib/trace/index.ts'

/**
 * Trains with every channel on and with every channel off, and holds the two to the same actions, state and tape; the
 * channels to one value per step; and `query` to the action `act` gives.
 */
export function unchangedByChannels<G, S, O, A, L, Q>(
  env: () => Env<S, O, A>,
  agentOf: (env: Env<S, O, A>) => ObservableAgent<G, O, A, L, Q>,
  steps = 120,
): void {
  const run = (on: boolean) => {
    const actions: A[] = []
    const inner = env()
    const spy: Env<S, O, A> = {
      ...inner,
      step: (s, a, k) => {
        actions.push(a)
        return inner.step(s, a, k)
      },
    }
    const plain = agentOf(spy)
    const agent = on ? plain.withObservables({ learn: 'all', act: 'all' }) : plain
    const tape = recorder()
    const trained = trainAgent(spy, agent, {
      maxSteps: steps,
      seed: 1,
      checkpoints: false,
      tracer: tape,
      policy: policies.debug,
    })
    return { actions, trained, tape, agent }
  }
  const off = run(false)
  const on = run(true)
  expect(on.actions).toEqual(off.actions)
  expect(on.trained.agent).toEqual(off.trained.agent)
  expect([on.trained.returns, on.trained.lengths]).toEqual([off.trained.returns, off.trained.lengths])
  const names = [...Object.keys(on.agent.channels.learn), ...Object.keys(on.agent.channels.act)]
  const written = (tape: typeof on.tape, name: string) =>
    tape.events.filter((e) => (e.type === 'metric' || e.type === 'tensor') && e.name === name).length
  expect(names.map((name) => written(on.tape, name))).toEqual(names.map(() => steps))
  expect(names.map((name) => written(off.tape, name))).toEqual(names.map(() => 0))
  const others = (tape: typeof on.tape) => tape.events.filter((e) => e.type === 'metric' && !names.includes(e.name))
  expect(others(on.tape)).toEqual(others(off.tape))
  const observation = on.trained.state.observation
  for (let i = 0; i < 8; i++) {
    const k = foldIn(key(5), i)
    expect(on.agent.query(on.trained.agent, observation, k).action).toBe(
      off.agent.act(off.trained.agent, observation, k),
    )
  }
}
