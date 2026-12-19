import { describe, expect, it } from 'vitest'
import { cartPole, cliffWalking } from '../environments/index.ts'
import { ppo } from './policy-gradient.ts'
import { qLearning, sarsa } from './tabular.ts'
import { dqn } from './value-based.ts'

describe('the options an agent takes', () => {
  it('refuses a name it does not know, rather than running on its default', () => {
    const env = cliffWalking.create()
    expect(() => qLearning(env, { alpah: 0.9 } as never)).toThrow(/qLearning: unknown option 'alpah'/)
    expect(() => ppo(cartPole.create(), { hiden: [4] } as never)).toThrow(/ppo: unknown option 'hiden'/)
    expect(() => dqn(cartPole.create(), { gama: 0.9 } as never)).toThrow(/dqn: unknown option 'gama'/)
  })

  it('refuses a number out of its range', () => {
    const env = cliffWalking.create()
    expect(() => qLearning(env, { alpha: -1 })).toThrow(/alpha must be in \(0, 1\]/)
    expect(() => qLearning(env, { gamma: 2 })).toThrow(/gamma must be in \[0, 1\]/)
    expect(() => sarsa(env, { epsilon: 1.5 })).toThrow(/epsilon must be in \[0, 1\]/)
    expect(() => qLearning(env, { alpha: Number.NaN })).toThrow(/alpha/)
    expect(() => dqn(cartPole.create(), { gamma: 1.5 })).toThrow(/gamma must be in \[0, 1\]/)
    expect(() => dqn(cartPole.create(), { learningRate: -1 })).toThrow(/learningRate must be at least 0/)
    expect(() => ppo(cartPole.create(), { gamma: -0.1 })).toThrow(/gamma must be in \[0, 1\]/)
  })

  it('takes the ends of each range and a schedule in place of a number', () => {
    const env = cliffWalking.create()
    expect(qLearning(env, { alpha: 1, gamma: 1, epsilon: 0 }).name).toBe('qLearning')
    expect(qLearning(env, { alpha: (n: number) => 1 / n, gamma: 0 }).name).toBe('qLearning')
  })
})
