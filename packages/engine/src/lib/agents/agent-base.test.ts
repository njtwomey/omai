import { describe, expect, it } from 'vitest'
import { bernoulliBandit, cartPole, frozenLake } from '../environments/index.ts'
import { key } from '../random/index.ts'
import { type Agent, type Env, make, policyAgent, trainAgent } from '../rl/index.ts'
import { dict, real } from '../space/index.ts'
import { toFlat } from '../tensor/index.ts'
import { Log, messages, metricSeries, policies, type Run, recorder, runAlgorithm, stateToJson } from '../trace/index.ts'
import { agentSession, defineAgentMethod } from './agent-base.ts'
import { agentMethod } from './agent-tables.ts'
import { ucb1 } from './bandits.ts'
import { mctsAgent, sweepingPlannerAgent, valueIterationAgent } from './planning.ts'
import { ppo, reinforce, trpo } from './policy-gradient.ts'
import { greedyTable, qLearning } from './tabular.ts'
import { dqn } from './value-based.ts'

interface Hyper {
  readonly alpha: number
  readonly slip: number
  readonly unit: 'step' | 'episode'
}

const ACTIONS = ['up', 'right', 'down', 'left']

/** Q-learning on Russell and Norvig's 4 x 3 grid world (3 rows, 4 columns). */
const q = defineAgentMethod<Hyper, ReturnType<ReturnType<typeof qLearning>['init']>, number, number>({
  name: 'q-learning/grid-world',
  defaults: { alpha: 0.3, slip: 0.1, unit: 'step' },
  hyperSpace: (h) => dict({ alpha: real(0.01, 1, { default: h.alpha, log: true }) }),
  environment: (h) => ({ id: 'gridWorld', options: { slip: h.slip } }),
  agent: (env, h) => qLearning(env, { alpha: h.alpha, gamma: 0.95, epsilon: 0.2 }),
  schedule: (h) => ({ episodes: 250, maxEpisodeSteps: 50, evalEvery: 50, evalEpisodes: 10, unit: h.unit }),
  grid: () => ({ shape: [3, 4], actionNames: ACTIONS }),
})

describe('the agent base with agents that are not tabular', () => {
  const lake = make(frozenLake)

  it('runs PPO, whose update reports whether it stopped early, and logs that statistic', () => {
    const pole = make(cartPole)
    const agent = ppo(pole, { hidden: [8], nSteps: 16, batchSize: 8, nEpochs: 1 })
    const s = agentSession(pole, agent, { maxSteps: 40, seed: 1, logs: { 'agent/earlyStop': Log() } })
    s.advance()
    expect(s.t).toBe(40)
    expect(metricSeries(s.run(), 'agent/earlyStop').values.every((v) => v === 0 || v === 1)).toBe(true)
  })

  it("takes logs: 'all' for agents with no tables, and writes no maps for them", () => {
    for (const agent of [ucb1(lake), dqn(lake, { hidden: [8], learningStarts: 8, batchSize: 8 }), reinforce(lake)]) {
      const s = agentSession(lake, agent as Agent<unknown, number, number>, { maxSteps: 20, seed: 1, logs: 'all' })
      s.advance()
      expect(s.t).toBe(20)
      expect(() => s.probe(20, 'agent/value-map')).toThrow(/not a derived path/)
    }
  })

  it('gives a planner its value map and its greedy action map', () => {
    const env = frozenLake.create()
    const s = agentSession(env, valueIterationAgent(env, { gamma: 0.9 }), { maxSteps: 10, seed: 1, logs: 'all' })
    s.advance()
    const map = s.probe(10, 'agent/value-map') as { readonly grids: readonly { readonly values: number[][] }[] }
    expect(map.grids[0]?.values[0]).toHaveLength(16)
    expect(Math.max(...(map.grids[0]?.values[0] ?? []))).toBeGreaterThan(0)
    expect(s.probe(10, 'agent/action-map')).toBeDefined()
  })
})

describe('the agent base over environments that keep their truth', () => {
  it('hosts a planner over a registered environment and shows the distance to the optimum', () => {
    const planner = defineAgentMethod({
      name: 'value-iteration/frozen-lake',
      defaults: {},
      environment: () => 'frozenLake',
      agent: (env) => valueIterationAgent(env, { gamma: 0.9 }),
      schedule: () => ({ episodes: 3, maxEpisodeSteps: 50 }),
    })
    const s = planner.session({ seed: 1, logs: 'all' })
    s.advance()
    expect(s.probe(s.t, 'eval/optimality-gap') as number).toBeCloseTo(0, 9)
    const q = agentSession(make(frozenLake), qLearning(make(frozenLake), { gamma: 0.9 }), { maxSteps: 5, seed: 1 })
    expect(q.probe(0, 'eval/optimality-gap') as number).toBeGreaterThan(0.01)
  })

  it('runs Monte Carlo tree search on a made environment', () => {
    const env = make(frozenLake)
    expect(() => trainAgent(env, mctsAgent(env, { simulations: 8 }), { maxSteps: 5, seed: 1 })).not.toThrow()
  })
})

describe('the agent base', () => {
  it('trains Q-learning on a grid world and logs episodes and evaluations', () => {
    const trained = q.train({ key: key(1) })
    expect(trained.status).toBe('completed')
    expect(trained.returns).toHaveLength(250)
    const returns = metricSeries(trained.run, 'episode/return').values
    expect(returns).toHaveLength(250)
    expect(metricSeries(trained.run, 'episode/length').values).toHaveLength(250)
    // The returns improve: the last fifty beat the first fifty.
    const mean = (xs: readonly number[]): number => xs.reduce((a, b) => a + b, 0) / xs.length
    expect(mean(returns.slice(-50))).toBeGreaterThan(mean(returns.slice(0, 50)))
    const evals = metricSeries(trained.run, 'eval/return')
    expect(evals.values).toHaveLength(5)
    expect(evals.values.at(-1)).toBeGreaterThan(0)
    // The agent's own statistics ride along as agent/ paths only when asked for.
    expect(metricSeries(trained.run, 'agent/epsilon').values).toEqual([])
    const withStats = q.train({ key: key(1), logs: { 'agent/tdError': Log({ every: 100 }) } })
    expect(metricSeries(withStats.run, 'agent/tdError').values.length).toBeGreaterThan(0)
    expect(trained.state.agent.Q.length).toBe(12 * 4)
  })

  it('seeks, forks and reads the agent at any step, with the same trajectory', () => {
    const s = q.session({ key: key(1) })
    s.advance({ steps: 400 })
    const early = s.agentAt(100)
    expect(early.steps).toBe(100)
    expect(s.agentAt(400).steps).toBe(400)
    const fork = s.fork(150)
    fork.advance({ steps: 250 })
    expect(Array.from(fork.state.agent.Q)).toEqual(Array.from(s.state.agent.Q))
    expect(s.policyAt(400)(0, key(0))).toBe(greedyTable(s.agentAt(400))[0])
    expect(s.stepsOf('rl/episode/end').length).toBeGreaterThan(5)
  })

  it('probes an evaluation episode as an episodes record and the value and action maps as valueGrids', () => {
    const s = q.session({ key: key(1), mode: 'eager', steps: 5000, logs: 'off' })
    const episode = s.probe(s.t, 'eval/episode', { seed: 3 }) as {
      readonly kind: string
      readonly recorded: readonly { readonly states: readonly unknown[]; readonly rewards: readonly number[] }[]
      readonly snapshotShape: readonly number[]
      readonly snapshots: readonly { readonly policy: readonly number[] }[]
    }
    expect(episode.kind).toBe('episodes')
    expect(episode.recorded[0]?.states).toHaveLength((episode.recorded[0]?.rewards.length ?? 0) + 1)
    expect(episode.snapshotShape).toEqual([3, 4])
    expect(episode.snapshots[0]?.policy).toHaveLength(12)
    const values = s.probe(s.t, 'agent/value-map') as {
      readonly kind: string
      readonly grids: readonly { readonly values: readonly (readonly number[])[] }[]
    }
    expect(values.kind).toBe('valueGrids')
    expect(values.grids[0]?.values).toHaveLength(3)
    expect(values.grids[0]?.values[0]).toHaveLength(4)
    const actions = s.probe(s.t, 'agent/action-map') as { readonly grids: readonly { readonly name: string }[] }
    expect(actions.grids.map((g) => g.name)).toEqual([...ACTIONS, 'greedy action'])
  })

  it('runs an episode to a step and rejects a schedule without a budget', () => {
    const byEpisode = q.with({ unit: 'episode' })
    const trained = byEpisode.train({ key: key(1) })
    expect(trained.run.events.filter((e) => e.type === 'metric' && e.name === 'episode/return')).toHaveLength(250)
    // not on the tape: its policy kept no messages, and the reader says so
    expect(() => messages(trained.run, 'rl/episode/end')).toThrow(/not recorded/)
    const bad = defineAgentMethod({
      name: 'no-budget',
      defaults: {},
      environment: () => 'gridWorld',
      agent: (env) => qLearning(env),
      schedule: () => ({}),
    })
    expect(() => bad.session()).toThrow(/schedule/)
  })
})

describe('the agent and its environment of a run are built once', () => {
  const built = { agent: 0, environment: 0 }
  /** The grid world again, counting the builds of the agent and of the environment. */
  const counted = defineAgentMethod<Hyper, ReturnType<ReturnType<typeof qLearning>['init']>, number, number>({
    name: 'counted-q',
    defaults: { alpha: 0.3, slip: 0.1, unit: 'step' },
    hyperSpace: (h) => dict({ alpha: real(0.01, 1, { default: h.alpha, log: true }) }),
    environment: (h) => {
      built.environment += 1
      return { id: 'gridWorld', options: { slip: h.slip } }
    },
    agent: (env, h) => {
      built.agent += 1
      return qLearning(env, { alpha: h.alpha, gamma: 0.95, epsilon: 0.2 })
    },
    schedule: () => ({ episodes: 20, maxEpisodeSteps: 30, evalEvery: 10, evalEpisodes: 3, unit: 'step' }),
  })

  it('once for a training, whose default logs are still the episode and evaluation returns', () => {
    built.agent = 0
    built.environment = 0
    const trained = counted.train({ key: key(1) })
    expect(metricSeries(trained.run, 'episode/return').values).toHaveLength(20)
    expect(metricSeries(trained.run, 'eval/return').values).toHaveLength(2)
    expect(built).toEqual({ agent: 1, environment: 1 })
  })

  it('once for a session with its seeks and forks', () => {
    built.agent = 0
    built.environment = 0
    const s = counted.session({ key: key(2) })
    s.advance({ steps: 100 })
    expect(s.agentAt(50).steps).toBe(50)
    s.fork(60).advance({ steps: 10 })
    expect(built).toEqual({ agent: 1, environment: 1 })
  })
})

describe('the typed channels of an observable agent in a session', () => {
  const coin = () => bernoulliBandit.create({ probs: [0.2, 0.8] })
  const chosen = () => ucb1(coin()).withObservables({ learn: { 'learn/counts': true }, act: { 'act/bounds': true } })
  const method = (on: boolean, unit: 'step' | 'episode' = 'step') =>
    defineAgentMethod<{ readonly on: boolean }, ReturnType<ReturnType<typeof ucb1>['init']>, number, number>({
      name: 'ucb1/coin',
      defaults: { on },
      environment: () => ({ id: 'bernoulliBandit', options: { probs: [0.2, 0.8] } }),
      agent: (env, h) => (h.on ? chosen() : ucb1(env)),
      schedule: () => ({ episodes: 3, maxEpisodeSteps: 4, unit }),
    })

  it('records those switched on, at the steps of the session, and changes nothing', () => {
    const off = method(false).train({ key: key(1) })
    const on = method(true).train({ key: key(1) })
    expect([on.agent, on.returns]).toEqual([off.agent, off.returns])
    const seen = chosen().observed(on.run)
    expect(seen['learn/counts'].values).toHaveLength(12)
    expect(toFlat(seen['act/bounds'].steps)).toEqual(Array.from({ length: 12 }, (_, i) => i))
    expect(seen['learn/counts'].values.slice(-1).map(toFlat)).toEqual([Array.from(on.agent.counts)])
    expect(off.run.events.filter((e) => 'name' in e && /^(learn|act)\//.test(e.name))).toEqual([])
  })

  it('records a channel the session asks for by name, and one value an episode in episode units', () => {
    const asked = method(false).train({ key: key(1), logs: { 'act/values': Log({ detail: 'full' }) } })
    expect(
      ucb1(coin())
        .withObservables({ act: { 'act/values': true } })
        .observed(asked.run)['act/values'].values,
    ).toHaveLength(12)
    const episodes = method(true, 'episode').train({ key: key(1) })
    const seen = chosen().observed(episodes.run)
    expect(toFlat(seen['act/bounds'].steps)).toEqual([0, 1, 2])
    expect(episodes.returns).toEqual(method(false, 'episode').train({ key: key(1) }).returns)
  })

  it('seeks as it does without them', () => {
    const [on, off] = [true, false].map((channels) => {
      const s = method(channels).session({ key: key(2) })
      s.advance()
      return s.agentAt(7)
    })
    expect(on).toEqual(off)
  })
})

describe('the channel table of a method of the agent base', () => {
  it('lists the run, the statistics and the agent’s own channels, by side', () => {
    const c = q.channels
    expect(Object.keys(c.fit)).toEqual(
      expect.arrayContaining([
        'episode/return',
        'episode/length',
        'eval/return',
        'reward',
        'rl/action',
        'agent/epsilon',
      ]),
    )
    // Q-learning has no loss, so its run has none to record.
    expect(Object.keys(c.fit)).not.toContain('train/loss')
    expect(c.fit['agent/tdError']?.description).toBe('TD error of the last update')
    expect(Object.keys(c.learn)).toEqual(expect.arrayContaining(['learn/td-error', 'learn/epsilon', 'learn/q-values']))
    expect(c.act['act/values']?.phase).toBe('act')
  })

  it('records what withObservables chose, in place of the defaults, and changes nothing else', () => {
    const plainRun = q.with({ alpha: 0.3 }).train({ key: key(4), steps: 300 })
    const chosen = q.withObservables({
      fit: { 'episode/return': true, 'agent/epsilon': true },
      learn: { 'learn/td-error': true },
    })
    const watched = chosen.train({ key: key(4), steps: 300 })
    expect(plain(watched.agent)).toBe(plain(plainRun.agent))
    expect(watched.returns).toEqual(plainRun.returns)
    const names = new Set(watched.run.events.flatMap((e) => ('name' in e ? [e.name] : [])))
    for (const path of ['episode/return', 'agent/epsilon', 'learn/td-error']) expect(names.has(path), path).toBe(true)
    // The defaults the choice replaced are not kept.
    expect(names.has('episode/length')).toBe(false)
    expect(names.has('eval/return')).toBe(false)
    expect(metricSeries(watched.run, 'learn/td-error').values.length).toBe(300)
    // The choice survives a change of hyperparameters.
    expect(
      new Set(
        chosen
          .with({ alpha: 0.5 })
          .train({ key: key(4), steps: 50 })
          .run.events.map((e) => ('name' in e ? e.name : '')),
      ).has('learn/td-error'),
    ).toBe(true)
  })

  it('refuses a channel the run or the agent does not have, when the method is made', () => {
    expect(() => q.withObservables({ learn: { 'learn/nope': true } })).toThrow(/no channel 'learn\/nope'/)
    expect(() => q.withObservables({ fit: { 'train/loss': true } })).toThrow(/no channel 'train\/loss'/)
  })

  it('is the same on a method of the agent table', () => {
    const method = agentMethod({ environment: 'frozenLake', agent: { agent: 'sarsa' }, episodes: 3 })
    expect(Object.keys(method.channels.learn)).toContain('learn/td-error')
    const run = method
      .withObservables({ learn: { 'learn/epsilon': true } })
      .with({ episodes: 2 })
      .train({ key: key(1) })
    expect(metricSeries(run.run, 'learn/epsilon').values.length).toBeGreaterThan(0)
    expect(run.returns).toHaveLength(2)
  })
})

/** The state of an agent as plain JSON: networks, tables and counts alike. */
const plain = (g: unknown): string => JSON.stringify(stateToJson(g))

describe('a ready session for an agent of trainAgent', () => {
  const lake = make(frozenLake)
  const pole = make(cartPole)
  const cases: readonly { readonly name: string; readonly env: Env<unknown, never, never>; readonly agent: unknown }[] =
    [
      { name: 'tabular Q-learning', env: lake as never, agent: qLearning(lake, { gamma: 0.95, epsilon: 0.3 }) },
      {
        name: 'DQN',
        env: pole as never,
        agent: dqn(pole, { hidden: [8], learningStarts: 20, batchSize: 8, targetUpdateInterval: 25, key: key(3) }),
      },
      { name: 'REINFORCE', env: pole as never, agent: reinforce(pole, { hidden: [8], key: key(4) }) },
    ]

  for (const c of cases) {
    it(`gives the agent ${c.name} had at any step, under the same key`, () => {
      const agent = c.agent as Agent<unknown, never, never>
      const s = agentSession(c.env, agent, { maxSteps: 120, seed: 5 })
      s.advance({ steps: 120 })
      for (const t of [1, 63, 120]) {
        const trained = trainAgent(c.env, agent, { maxSteps: t, seed: 5 })
        expect(plain(s.agentAt(t)), `${c.name} at ${t}`).toBe(plain(trained.agent))
      }
      const whole = trainAgent(c.env, agent, { maxSteps: 120, seed: 5 })
      expect(s.state.returns).toEqual(whole.returns)
      // A fork carries on as its parent did.
      const fork = s.fork(40)
      fork.advance({ steps: 80 })
      expect(plain(fork.agentAt(120))).toBe(plain(s.agentAt(120)))
      expect(plain(fork.agentAt(63))).toBe(plain(s.agentAt(63)))
    })
  }

  it('asks the agent at a step what it would do now, and probes an episode from there', () => {
    const agent = qLearning(lake, { gamma: 0.95, epsilon: 0.3 })
    const s = agentSession(lake, agent, { maxSteps: 300, seed: 2 })
    s.advance({ steps: 300 })
    const policy = s.policyAt(200)
    const trained = trainAgent(lake, agent, { maxSteps: 200, seed: 2 })
    for (let state = 0; state < 16; state++) expect(policy(state, key(9))).toBe(agent.greedy(trained.agent, state))
    expect(s.probe(200, 'eval/episode')).toMatchObject({ kind: 'episodes' })
  })

  it('keeps the transitions only when logs names them, and they are the actions trainAgent records', () => {
    const agent = qLearning(lake, { gamma: 0.95, epsilon: 0.3 })
    const plainRun = agentSession(lake, agent, { maxSteps: 60, seed: 1 })
    plainRun.advance({ steps: 60 })
    expect(() => messages(plainRun.run(), 'rl/action')).toThrow(/not recorded/)
    expect(() => messages(plainRun.run(), 'rl/observation')).toThrow(/not recorded/)
    const s = agentSession(lake, agent, {
      maxSteps: 60,
      seed: 1,
      logs: { 'rl/action': Log(), 'rl/observation': Log() },
    })
    s.advance({ steps: 60 })
    const trained = trainAgent(lake, agent, { maxSteps: 60, seed: 1, observables: 'all' })
    const payloads = (path: string) => messages(s.run(), path).map((m) => m.payload)
    expect(payloads('rl/action')).toEqual(trained.observed['rl/action'].values)
    expect(payloads('rl/observation')).toEqual(trained.observed['rl/observation'].values)
    // The session counts its own steps from zero, as for every path of the base; `trainAgent` counts from one.
    expect(messages(s.run(), 'rl/action').map((m) => m.step + 1)).toEqual(
      Array.from(trained.observed['rl/action'].steps.data),
    )
    expect(plain(s.state.agent)).toBe(plain(plainRun.state.agent))
  })

  it('keeps the channels an agent has switched on, and runs a plain policy agent too', () => {
    const agent = qLearning(lake, { gamma: 0.95 }).withObservables({ learn: { 'learn/td-error': true } })
    const s = agentSession(lake, agent, { episodes: 3, seed: 1 })
    s.advance()
    expect(s.status).toBe('completed')
    expect(s.state.returns).toHaveLength(3)
    expect(metricSeries(s.run(), 'learn/td-error').values.length).toBeGreaterThan(0)
    // The other training loop writes the temporal difference error on the same path, value for value.
    const trained = trainAgent(lake, agent, { episodes: 3, seed: 1 })
    expect(Array.from(trained.observed['learn/td-error'].values.data)).toEqual(
      metricSeries(s.run(), 'learn/td-error').values,
    )
    const fixed = agentSession(
      pole,
      policyAgent(() => 1),
      { episodes: 2 },
    )
    fixed.advance()
    expect(fixed.state.returns).toEqual(
      trainAgent(
        pole,
        policyAgent(() => 1),
        { episodes: 2 },
      ).returns,
    )
    expect(() =>
      agentSession(
        pole,
        policyAgent(() => 1),
        {},
      ),
    ).toThrow('give episodes or maxSteps')
  })

  it('writes no transition in a bare run of the method', () => {
    const m = defineAgentMethod({
      name: 'q/lake',
      defaults: {},
      environment: () => lake,
      agent: (env) => qLearning(env as typeof lake, { gamma: 0.95 }),
      schedule: () => ({ steps: 20 }),
    }).method()
    const rec = recorder()
    runAlgorithm(m.make({}, key(0)), { maxSteps: 20, tracer: rec })
    const names = rec.events.flatMap((e) => (e.type === 'message' ? [e.kind] : e.type === 'metric' ? [e.name] : []))
    expect(names.filter((n) => n === 'rl/action' || n === 'rl/observation')).toEqual([])
  })
})

// The runs of a tape by name, with their parents.
const runsOf = (run: Run): { readonly name: string; readonly parent: string | undefined; readonly runId: string }[] =>
  run.events.flatMap((e) => (e.type === 'run' ? [{ name: e.name, parent: e.parent, runId: e.runId }] : []))

describe('the tape plays all of an agent', () => {
  it('records the reward of every step and the return of the episode so far', () => {
    const lake = make(frozenLake)
    const s = agentSession(lake, qLearning(lake, { gamma: 0.95 }), { maxSteps: 60, seed: 3, logs: 'all' })
    s.advance()
    const run = s.run()
    const reward = metricSeries(run, 'reward')
    expect(reward.steps).toEqual(Array.from({ length: 60 }, (_, i) => i + 1))
    // The rewards of an episode add up to its return.
    const returns = metricSeries(run, 'episode/return').values
    const lengths = metricSeries(run, 'episode/length').values
    let at = 0
    for (const [i, length] of lengths.entries()) {
      const rewards = reward.values.slice(at, at + length)
      expect(rewards.reduce((a, b) => a + b, 0)).toBeCloseTo(returns[i] ?? Number.NaN, 12)
      at += length
    }
    expect(metricSeries(run, 'return').steps[0]).toBe(0)
  })

  it('in episode units has no step reward: the episode return is the reward of the step', () => {
    const lake = make(frozenLake)
    const s = defineAgentMethod({
      name: 'q/lake/episodes',
      defaults: {},
      environment: () => lake,
      agent: (env) => qLearning(env, { gamma: 0.95 }),
      schedule: () => ({ episodes: 4, unit: 'episode' }),
    }).session({ seed: 1, logs: 'all' })
    s.advance()
    expect(metricSeries(s.run(), 'reward').values).toEqual([])
  })

  it("runs PPO's epochs under the step, one inner step per minibatch, and trains as it does on its own", () => {
    const pole = make(cartPole)
    const options = { hidden: [4], nSteps: 16, batchSize: 8, nEpochs: 2 }
    const s = agentSession(pole, ppo(pole, options), { maxSteps: 40, seed: 1, inner: policies.debug })
    s.advance()
    const run = s.run()
    const epochs = runsOf(run).filter((r) => r.name === 'ppoEpochs')
    // Two updates (at 16 and 32 steps), each of two epochs of two minibatches.
    expect(epochs).toHaveLength(2)
    for (const e of epochs) expect(e.parent).toBe(runsOf(run)[0]?.runId)
    expect(metricSeries(run, 'approxKl', epochs[0]?.runId).values).toHaveLength(4)
    const alone = trainAgent(pole, ppo(pole, options), { maxSteps: 40, seed: 1 })
    expect(stateToJson(s.agentAt(40).params)).toEqual(stateToJson(alone.agent.params))
  })

  it("runs TRPO's line search under the step, one inner step per trial", () => {
    const pole = make(cartPole)
    const s = agentSession(pole, trpo(pole, { hidden: [4], nSteps: 16, batchSize: 8, criticUpdates: 1 }), {
      maxSteps: 20,
      seed: 1,
      inner: policies.debug,
    })
    s.advance()
    const search = runsOf(s.run()).filter((r) => r.name === 'trpoLineSearch')
    expect(search).toHaveLength(1)
    expect(metricSeries(s.run(), 'kl', search[0]?.runId).values.length).toBeGreaterThan(0)
  })

  it("runs a planner's solve under the session's run, and its sweeps under the steps that end its blocks", () => {
    const lake = make(frozenLake)
    const solved = agentSession(lake, valueIterationAgent(lake, { gamma: 0.9 }), {
      maxSteps: 5,
      seed: 1,
      inner: policies.debug,
    })
    solved.advance()
    const runs = runsOf(solved.run())
    expect(runs.map((r) => r.name)).toEqual(['valueIterationAgent/FrozenLake-v1', 'valueIteration'])
    expect(runs[1]?.parent).toBe(runs[0]?.runId)
    expect(metricSeries(solved.run(), 'delta', runs[1]?.runId).values.length).toBeGreaterThan(1)
    const swept = agentSession(lake, sweepingPlannerAgent(lake, { gamma: 0.9, sweeps: 3 }), {
      episodes: 3,
      seed: 1,
      inner: policies.debug,
    })
    swept.advance()
    expect(runsOf(swept.run()).filter((r) => r.name === 'valueIteration')).toHaveLength(3)
    expect(swept.agentAt(swept.t).iterations).toBe(9)
  })
})
