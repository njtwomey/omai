// The tabular agents: training is a function of the key (the same run state by state, on CliffWalking with truncated episodes to reach
// every branch of the updates, and on Taxi, and for experience that does not continue itself), a session stepped, sought back, forked
// and resumed keeps every state as the run made it, and a state is never changed by the updates after it (the checkpoints and the replay
// read old states).
import { describe, expect, it, vi } from 'vitest'
import { replay } from '../../testing/rl-tabular.ts'
import { tapeText, trajectoryText } from '../../testing/runs.ts'
import { cliffWalking, taxi } from '../environments/index.ts'
import { defineAgentMethod } from '../learn/index.ts'
import { type Key, key, randint, uniform } from '../random/index.ts'
import { type Agent, make, type Transition, trainAgent, trainingAlgorithm } from '../rl/index.ts'
import { iterate, stateToJson } from '../trace/index.ts'
import {
  doubleQLearning,
  dynaQ,
  expectedSarsa,
  monteCarloControl,
  nStepSarsa,
  type PrioritizedSweepingState,
  prioritizedSweeping,
  qLearning,
  sarsa,
  sarsaLambda,
  td0,
  tdLambda,
} from './tabular.ts'

vi.setConfig({ testTimeout: 60_000 })

type Maker = (env: ReturnType<typeof make<number, number, number>>) => Agent<unknown, number, number>

const common = { alpha: 0.5, gamma: 0.95, epsilon: 0.3 } as const

/** Every tabular agent, with the options that change which branch of its update runs. */
const AGENTS: Record<string, Maker> = {
  'Q-learning': (env) => qLearning(env, common) as never,
  'Q-learning, sample averages': (env) => qLearning(env, { ...common, alpha: 'sample-average' }) as never,
  SARSA: (env) => sarsa(env, common) as never,
  'expected SARSA': (env) => expectedSarsa(env, { ...common, targetEpsilon: 0 }) as never,
  '3-step SARSA': (env) => nStepSarsa(env, { ...common, n: 3 }) as never,
  '2-step expected SARSA': (env) => nStepSarsa(env, { ...common, n: 2, expected: true }) as never,
  'Monte Carlo control': (env) => monteCarloControl(env, common) as never,
  'Monte Carlo control, every visit, exploring starts': (env) =>
    monteCarloControl(env, { ...common, everyVisit: true, exploringStarts: true, alpha: 0.2 }) as never,
  'SARSA(lambda), accumulating': (env) => sarsaLambda(env, { ...common, lambda: 0.8 }) as never,
  'SARSA(lambda), replacing': (env) => sarsaLambda(env, { ...common, lambda: 0.8, trace: 'replacing' }) as never,
  'double Q-learning': (env) => doubleQLearning(env, common) as never,
  'Dyna-Q': (env) => dynaQ(env, { ...common, planningSteps: 8 }) as never,
  'Dyna-Q+': (env) => dynaQ(env, { ...common, planningSteps: 8, kappa: 0.01 }) as never,
  'prioritised sweeping': (env) => prioritizedSweeping(env, { ...common, planningSteps: 5 }) as never,
  'TD(0)': (env) => td0(env, { alpha: 0.2, gamma: 0.95 }) as never,
  'TD(lambda), accumulating': (env) => tdLambda(env, { alpha: 0.2, gamma: 0.95, lambda: 0.7 }) as never,
  'TD(lambda), replacing': (env) =>
    tdLambda(env, { alpha: 0.2, gamma: 0.95, lambda: 0.7, trace: 'replacing' }) as never,
  'TD(lambda), dutch': (env) => tdLambda(env, { alpha: 0.2, gamma: 0.95, lambda: 0.7, trace: 'dutch' }) as never,
}

const stateText = (state: unknown): string => JSON.stringify(stateToJson(state))

/**
 * Transitions that need not continue one another (a state, an action, a reward and any next state, now and then terminated or
 * truncated), so that the branches for experience out of order run as well.
 */
function scripted(n: number): Transition<number, number>[] {
  const states = Array.from(randint(key(11), [2 * n], 0, 48).data)
  const actions = Array.from(randint(key(12), [n], 0, 4).data)
  const u = uniform(key(13), [2 * n]).data
  return Array.from({ length: n }, (_, i) => ({
    observation: i % 3 === 2 ? (states[2 * i - 1] ?? 0) : (states[2 * i] ?? 0),
    action: actions[i] ?? 0,
    reward: Math.round(10 * (u[2 * i] ?? 0) - 5) / 2,
    nextObservation: states[2 * i + 1] ?? 0,
    terminated: (u[2 * i + 1] ?? 0) < 0.1,
    truncated: (u[2 * i + 1] ?? 0) > 0.9,
  }))
}

describe('training is a function of the key', () => {
  it.each(Object.keys(AGENTS))(
    '%s: the same key gives the same run, state by state, on CliffWalking and on Taxi',
    (name) => {
      const cliff = make(cliffWalking, undefined, { maxEpisodeSteps: 25 })
      const city = make(taxi)
      const maker = AGENTS[name] as Maker
      expect(trajectoryText(trainingAlgorithm(cliff, maker(cliff), { checkpoints: false }), 130)).toBe(
        trajectoryText(trainingAlgorithm(cliff, maker(cliff), { checkpoints: false }), 130),
      )
      const first = trainAgent(city, maker(city), { maxSteps: 450, seed: 3, checkpoints: false })
      const second = trainAgent(city, maker(city), { maxSteps: 450, seed: 3, checkpoints: false })
      expect(JSON.stringify(stateToJson(first.agent))).toBe(JSON.stringify(stateToJson(second.agent)))
    },
  )

  it.each(Object.keys(AGENTS))(
    '%s: experience out of order (scripted transitions, now and then terminated or truncated) replays the same',
    (name) => {
      const cliff = make(cliffWalking, undefined, { maxEpisodeSteps: 25 })
      const text = (): string =>
        replay((AGENTS[name] as Maker)(cliff), scripted(80), 7)
          .map((s) => JSON.stringify(stateToJson(s)))
          .join('\n')
      expect(text()).toBe(text())
    },
  )
})

describe('a session of a tabular agent', () => {
  const method = (make_: Maker) =>
    defineAgentMethod<object, unknown, number, number>({
      name: 'tabular/cliff',
      defaults: {},
      environment: () => 'cliffWalking',
      agent: (env) => make_(env as never),
      schedule: () => ({ steps: 100, maxEpisodeSteps: 25 }),
    })

  it.each(['Q-learning', 'SARSA(lambda), replacing', 'Dyna-Q', 'prioritised sweeping'])(
    '%s: seeking back, forking at a step and resuming leave every state as the run made it',
    (name) => {
      const s = method(AGENTS[name] as Maker).session({ key: key(1) })
      s.advance({ steps: 60 })
      const at20 = stateText(s.agentAt(20))
      const at60 = stateText(s.agentAt(60))
      // A branch from step 35 run up to where the session stands is the session's state there.
      const branch = s.fork(35)
      branch.advance({ steps: 25 })
      expect(stateText(branch.state.agent)).toBe(at60)
      // Resuming the session leaves the past as it was.
      s.advance({ steps: 40 })
      expect(stateText(s.agentAt(20))).toBe(at20)
      expect(stateText(s.agentAt(60))).toBe(at60)
    },
  )
})

describe('a state is never changed by the updates after it', () => {
  it.each(Object.keys(AGENTS))('%s', (name) => {
    const env = make(cliffWalking, undefined, { maxEpisodeSteps: 25 })
    const agent = (AGENTS[name] as Maker)(env)
    const states: unknown[] = []
    const texts: string[] = []
    const trained = trainAgent(
      env,
      {
        ...agent,
        learn: (s: unknown, t: Transition<number, number>, k: Key) => {
          states.push(s)
          texts.push(JSON.stringify(stateToJson(s)))
          return agent.learn(s, t, k)
        },
      } as never,
      { maxSteps: 90, seed: 5, checkpoints: false },
    )
    expect(trained.steps).toBe(90)
    for (const [i, s] of states.entries()) expect(JSON.stringify(stateToJson(s)), `state ${i}`).toBe(texts[i])
  })
})

describe('prioritised sweeping over thousands of steps', () => {
  it.each([
    ['10 planning steps, 4000 steps', { planningSteps: 10 }, 4000, 3],
    ['3 planning steps, theta 1e-6, 2500 steps', { planningSteps: 3, theta: 1e-6 }, 2500, 4],
  ])(
    'taxi, %s: the queue fills with stale entries and the values stay finite, the priorities non-negative',
    (_name, options, steps, seed) => {
      const env = make(taxi)
      const agent = prioritizedSweeping(env, { alpha: 0.5, gamma: 0.95, epsilon: 0.3, ...options })
      let last: PrioritizedSweepingState | undefined
      let longest = 0
      for (const s of iterate(trainingAlgorithm(env, agent, { checkpoints: false }), {
        maxSteps: steps,
        key: key(seed),
      })) {
        last = s.state.agent
        longest = Math.max(longest, last.queue.length)
        expect(Number.isFinite(last.tdError)).toBe(true)
      }
      const final = last as PrioritizedSweepingState
      expect(final.Q.every((v) => Number.isFinite(v))).toBe(true)
      expect(final.queued.every((p) => p >= 0)).toBe(true)
      expect(longest).toBeGreaterThan(final.queue.length / 2)
    },
  )

  it('records one tape event at least for every step under the teaching policy', () => {
    const env = make(taxi)
    const agent = prioritizedSweeping(env, { alpha: 0.5, gamma: 0.95, epsilon: 0.3, planningSteps: 10 })
    const text = tapeText(trainingAlgorithm(env, agent, { checkpoints: false }), 600)
    expect(text.startsWith('600 completed')).toBe(true)
  })
})
