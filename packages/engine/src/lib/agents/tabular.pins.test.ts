// The tabular agents before their updates changed one working copy of the tables in place (a Dyna-Q step copied the Q table fifty
// times, a terminal SARSA step four), pinned bit for bit: a hash of every state of a training run on CliffWalking (with truncated
// episodes, to reach every branch of the updates) and of its tape for each agent and option, the final state after a run on Taxi,
// and a session stepped, sought back, forked and resumed. The pins were taken from the code before the change. And the other
// half of the contract: a state is never changed by the updates after it (the checkpoints and the replay read old states).
import { describe, expect, it, vi } from 'vitest'
import { hashOf, tapePin, trajectoryPin } from '../../testing/pins.ts'
import { replay } from '../../testing/rl-tabular.ts'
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

const RUN_PINS: Record<string, string> = {
  '2-step expected SARSA on CliffWalking/states': '130 completed 1bf343737a49e90f',
  '2-step expected SARSA on CliffWalking/tape': '130 completed bcbd817cae2e2698',
  '2-step expected SARSA on Taxi/final': '815fc39f0c3d768f',
  '3-step SARSA on CliffWalking/states': '130 completed c5e0c3641c2c8874',
  '3-step SARSA on CliffWalking/tape': '130 completed 37f92613b312ebd3',
  '3-step SARSA on Taxi/final': '8e708a4586c94f1d',
  'Dyna-Q on CliffWalking/states': '130 completed 416ca8d9c0fdce7b',
  'Dyna-Q on CliffWalking/tape': '130 completed d7af5f7636cdb0ce',
  'Dyna-Q on Taxi/final': '4a1df505dd2d7e87',
  'Dyna-Q+ on CliffWalking/states': '130 completed 62fcd16233f23dda',
  'Dyna-Q+ on CliffWalking/tape': '130 completed eb6937052fe7f6cb',
  'Dyna-Q+ on Taxi/final': '50473c71703f1373',
  'Monte Carlo control on CliffWalking/states': '130 completed 1325f98d05caab47',
  'Monte Carlo control on CliffWalking/tape': '130 completed 089ee0dd51d7bd13',
  'Monte Carlo control on Taxi/final': '1e0f26fff1402905',
  'Monte Carlo control, every visit, exploring starts on CliffWalking/states': '130 completed 4c08ccd9aa10b8f9',
  'Monte Carlo control, every visit, exploring starts on CliffWalking/tape': '130 completed 27e5abb6ea4b9c42',
  'Monte Carlo control, every visit, exploring starts on Taxi/final': '3a8624530973c48f',
  'Q-learning on CliffWalking/states': '130 completed ecb6abb0c90bcb3c',
  'Q-learning on CliffWalking/tape': '130 completed 09bcd01e01152916',
  'Q-learning on Taxi/final': 'd425b7487eb21c5a',
  'Q-learning, sample averages on CliffWalking/states': '130 completed 9b844fc69ef47346',
  'Q-learning, sample averages on CliffWalking/tape': '130 completed 7e0d680f9ed0fe9b',
  'Q-learning, sample averages on Taxi/final': 'b7d6c439aa169b69',
  'SARSA on CliffWalking/states': '130 completed e38cbcd730b4f331',
  'SARSA on CliffWalking/tape': '130 completed b4bc4ff9b96e56c5',
  'SARSA on Taxi/final': '13e42bcc00daa08e',
  'SARSA(lambda), accumulating on CliffWalking/states': '130 completed 61adee31c4d0be9f',
  'SARSA(lambda), accumulating on CliffWalking/tape': '130 completed 6457b1fce49fd6ea',
  'SARSA(lambda), accumulating on Taxi/final': '52d01017f5a8706d',
  'SARSA(lambda), replacing on CliffWalking/states': '130 completed 148bf82bb4c7f38f',
  'SARSA(lambda), replacing on CliffWalking/tape': '130 completed b7b50649248cddf9',
  'SARSA(lambda), replacing on Taxi/final': '492b6e6e4150ecea',
  'TD(0) on CliffWalking/states': '130 completed 121f487df4170ded',
  'TD(0) on CliffWalking/tape': '130 completed 678a922f808f198b',
  'TD(0) on Taxi/final': 'cb81d5e94a78c183',
  'TD(lambda), accumulating on CliffWalking/states': '130 completed 8ca8b5fe6e1d5450',
  'TD(lambda), accumulating on CliffWalking/tape': '130 completed f86c958ff56dee27',
  'TD(lambda), accumulating on Taxi/final': '0ae48dfb519cc12b',
  'TD(lambda), dutch on CliffWalking/states': '130 completed f15978c980f976f3',
  'TD(lambda), dutch on CliffWalking/tape': '130 completed bda6b83be1b141a9',
  'TD(lambda), dutch on Taxi/final': 'af3f2008110b854a',
  'TD(lambda), replacing on CliffWalking/states': '130 completed 3a864d5062db7a4c',
  'TD(lambda), replacing on CliffWalking/tape': '130 completed eab2c0b08b2eb60c',
  'TD(lambda), replacing on Taxi/final': '5c69db513192fdfb',
  'double Q-learning on CliffWalking/states': '130 completed 10628054ad061c72',
  'double Q-learning on CliffWalking/tape': '130 completed ed9cf63bb802b283',
  'double Q-learning on Taxi/final': '37036cc045ebbcf2',
  'expected SARSA on CliffWalking/states': '130 completed ecb6abb0c90bcb3c',
  'expected SARSA on CliffWalking/tape': '130 completed bf8362266d0dc0a2',
  'expected SARSA on Taxi/final': 'd425b7487eb21c5a',
  'prioritised sweeping on CliffWalking/states': '130 completed 507758a18c665545',
  'prioritised sweeping on CliffWalking/tape': '130 completed d20aaa0a0bb7f6b6',
  'prioritised sweeping on Taxi/final': '78f6668dc805351d',
  '2-step expected SARSA on scripted transitions': 'a88c84bd1991a38f',
  '3-step SARSA on scripted transitions': '471da2c9d69a3185',
  'Dyna-Q on scripted transitions': '5d5bd50c1e8877a2',
  'Dyna-Q+ on scripted transitions': 'fda68e2259449024',
  'Monte Carlo control on scripted transitions': 'f82d8f897eee1ad5',
  'Monte Carlo control, every visit, exploring starts on scripted transitions': 'dedee1b138d176ad',
  'Q-learning on scripted transitions': '94efe138962215e0',
  'Q-learning, sample averages on scripted transitions': 'a85bd9aac254b622',
  'SARSA on scripted transitions': '8f82200e01f54966',
  'SARSA(lambda), accumulating on scripted transitions': '68ba54597c103309',
  'SARSA(lambda), replacing on scripted transitions': '68ba54597c103309',
  'TD(0) on scripted transitions': '265fed54f50066f4',
  'TD(lambda), accumulating on scripted transitions': '14c879679d151721',
  'TD(lambda), dutch on scripted transitions': '58b461e794763473',
  'TD(lambda), replacing on scripted transitions': '280f4fbf016e6909',
  'double Q-learning on scripted transitions': '289231ae4e8b136a',
  'expected SARSA on scripted transitions': '94efe138962215e0',
  'prioritised sweeping on scripted transitions': '18edd9cc55adcab8',
}

const SESSION_PINS: Record<string, string> = {
  'Dyna-Q/at 20': 'a993810f9943eee1',
  'Dyna-Q/at 60': '6de83b50b73382a6',
  'Dyna-Q/branch': '6de83b50b73382a6',
  'Dyna-Q/resumed': '1ab41854b864da30',
  'Dyna-Q/seek back after resuming': 'a993810f9943eee1',
  'Dyna-Q/tape': '992f6362fa9215b4',
  'Q-learning/at 20': 'f0563c11fa9c008d',
  'Q-learning/at 60': '7fb0ef2bf8caa73d',
  'Q-learning/branch': '7fb0ef2bf8caa73d',
  'Q-learning/resumed': '4ef089aa6932b6a8',
  'Q-learning/seek back after resuming': 'f0563c11fa9c008d',
  'Q-learning/tape': 'ea05568ecdc02798',
  'SARSA(lambda), replacing/at 20': '72ca059cb1560d42',
  'SARSA(lambda), replacing/at 60': '99756b9f2d6faba3',
  'SARSA(lambda), replacing/branch': '99756b9f2d6faba3',
  'SARSA(lambda), replacing/resumed': '410cc03cc0b1f98e',
  'SARSA(lambda), replacing/seek back after resuming': '72ca059cb1560d42',
  'SARSA(lambda), replacing/tape': '7146eed2d9196e24',
  'prioritised sweeping/at 20': 'e7bc71e2fc8e7012',
  'prioritised sweeping/at 60': 'd53fc80e80f31544',
  'prioritised sweeping/branch': 'd53fc80e80f31544',
  'prioritised sweeping/resumed': '6faa6052b901ab54',
  'prioritised sweeping/seek back after resuming': 'e7bc71e2fc8e7012',
  'prioritised sweeping/tape': '404ee3043cdef196',
}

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

const stateHash = (state: unknown): string => hashOf(JSON.stringify(stateToJson(state)))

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

function runPins(): Record<string, string> {
  const out: Record<string, string> = {}
  // Episodes cut at 25 steps (truncation) as well as ending in the goal or the cliff.
  const cliff = make(cliffWalking, undefined, { maxEpisodeSteps: 25 })
  const city = make(taxi)
  for (const [name, maker] of Object.entries(AGENTS)) {
    out[`${name} on CliffWalking/states`] = trajectoryPin(
      trainingAlgorithm(cliff, maker(cliff), { checkpoints: false }),
      130,
    )
    out[`${name} on CliffWalking/tape`] = tapePin(trainingAlgorithm(cliff, maker(cliff), { checkpoints: false }), 130)
    out[`${name} on scripted transitions`] = hashOf(
      replay(maker(cliff), scripted(80), 7)
        .map((s) => JSON.stringify(stateToJson(s)))
        .join('\n'),
    )
    const result = trainAgent(city, maker(city), { maxSteps: 450, seed: 3, checkpoints: false })
    out[`${name} on Taxi/final`] = stateHash(result.agent)
  }
  return out
}

describe('the tabular agents, pinned', () => {
  it('every state and tape of a run, and the final state on Taxi, keep their bits', () => {
    expect(runPins()).toEqual(RUN_PINS)
  })
})

describe('a session of a tabular agent, pinned', () => {
  const method = (make_: Maker) =>
    defineAgentMethod<object, unknown, number, number>({
      name: 'tabular/cliff',
      defaults: {},
      environment: () => 'cliffWalking',
      agent: (env) => make_(env as never),
      schedule: () => ({ steps: 100, maxEpisodeSteps: 25 }),
    })

  const sessionPins = (): Record<string, string> => {
    const out: Record<string, string> = {}
    for (const name of ['Q-learning', 'SARSA(lambda), replacing', 'Dyna-Q', 'prioritised sweeping']) {
      const s = method(AGENTS[name] as Maker).session({ key: key(1) })
      s.advance({ steps: 60 })
      // Seek back, branch at a step and run the branch up to where the session stands, then resume the session.
      out[`${name}/at 20`] = stateHash(s.agentAt(20))
      out[`${name}/at 60`] = stateHash(s.agentAt(60))
      const branch = s.fork(35)
      branch.advance({ steps: 25 })
      out[`${name}/branch`] = stateHash(branch.state.agent)
      expect(stateHash(branch.state.agent)).toBe(out[`${name}/at 60`])
      s.advance({ steps: 40 })
      out[`${name}/resumed`] = stateHash(s.state.agent)
      out[`${name}/seek back after resuming`] = stateHash(s.agentAt(20))
      expect(out[`${name}/seek back after resuming`]).toBe(out[`${name}/at 20`])
      out[`${name}/tape`] = hashOf(JSON.stringify(s.run().events))
    }
    return out
  }

  it('stepping, seeking back, forking and resuming keep their bits', () => {
    expect(sessionPins()).toEqual(SESSION_PINS)
  })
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

/**
 * A run of prioritised sweeping on Taxi, long enough for the queue to fill with stale entries: the updates it applied (the
 * entries of Q and of the queued priorities that changed at each step, and the TD error), the queue at every 1000th step, the longest
 * the queue grew and the final state.
 */
function longSweepPins(
  options: { theta?: number; planningSteps: number },
  steps: number,
  seed: number,
): Record<string, string> {
  const env = make(taxi)
  const agent = prioritizedSweeping(env, { alpha: 0.5, gamma: 0.95, epsilon: 0.3, ...options })
  const lines: string[] = []
  const queues: string[] = []
  let previous: PrioritizedSweepingState | undefined
  let longest = 0
  for (const s of iterate(trainingAlgorithm(env, agent, { checkpoints: false }), { maxSteps: steps, key: key(seed) })) {
    const a = s.state.agent
    let line = `${s.t} ${a.tdError}`
    if (previous !== undefined) {
      for (let i = 0; i < a.Q.length; i++) {
        if (a.Q[i] !== previous.Q[i]) line += ` Q${i}=${a.Q[i]}`
        if (a.queued[i] !== previous.queued[i]) line += ` P${i}=${a.queued[i]}`
      }
    }
    lines.push(line)
    previous = a
    longest = Math.max(longest, a.queue.length)
    if (s.t % 1000 === 0) queues.push(hashOf(JSON.stringify(a.queue)))
  }
  return {
    updates: hashOf(lines.join('\n')),
    queues: queues.join(' '),
    longest: String(longest),
    final: hashOf(JSON.stringify(stateToJson(previous))),
  }
}

// Taken from the code before the queue stopped being heapified again at every update (a queue of 17,000 mostly stale entries
// was copied and sifted at each of the four thousand steps).
const SWEEP_PINS: Record<string, Record<string, string>> = {
  'taxi, 10 planning steps, 4000 steps': {
    updates: '3d6ef522773ecc7e',
    queues: '6dfb3b7d0468c5cf 70f32f7b7ae0795b ed36e087c44d3311 63ccc0a220ea5412 396ad37564db9de1',
    longest: '17172',
    final: '0bf5b7d5923dfdfb',
  },
  'taxi, 3 planning steps, theta 1e-6, 2500 steps': {
    updates: '514e0796f005cf3e',
    queues: '6dfb3b7d0468c5cf 72050f61610634ed 43f6009c756b0dd0',
    longest: '4918',
    final: '8bc82e8f537a7f99',
  },
}

describe('prioritised sweeping over thousands of steps, pinned', () => {
  it('applies the same updates, keeps the same queue and ends in the same state', () => {
    expect({
      'taxi, 10 planning steps, 4000 steps': longSweepPins({ planningSteps: 10 }, 4000, 3),
      'taxi, 3 planning steps, theta 1e-6, 2500 steps': longSweepPins({ planningSteps: 3, theta: 1e-6 }, 2500, 4),
    }).toEqual(SWEEP_PINS)
  })

  it('records the same tape', () => {
    const env = make(taxi)
    const agent = prioritizedSweeping(env, { alpha: 0.5, gamma: 0.95, epsilon: 0.3, planningSteps: 10 })
    expect(tapePin(trainingAlgorithm(env, agent, { checkpoints: false }), 600)).toBe('600 completed fdcf9f8de97032ad')
  })
})
