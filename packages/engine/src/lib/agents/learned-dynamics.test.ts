import { describe, expect, it } from 'vitest'
import { controlModelEnv, doubleIntegratorModel } from '../environments/index.ts'
import { Linear } from '../nn/index.ts'
import { key, normal } from '../random/index.ts'
import { timeLimit, trainAgent } from '../rl/index.ts'
import { concat, mul, stack, sub, tensor, toFlat, type Value } from '../tensor/index.ts'
import { mpcAgent } from './control.ts'
import { controlModelFromNetworks, dynamicsEnsemble, fitDynamicsEnsemble } from './learned-dynamics.ts'

const base = doubleIntegratorModel()
const flat = (v: Value): number[] => toFlat(v as never)

// The base's change of state is linear in (position, velocity, force): its columns, from the basis vectors.
const column = (j: number): number[] => {
  const state = [0, 0]
  const action = [0]
  if (j < 2) state[j] = 1
  else action[0] = 1
  const stepped = flat(base.dynamics(tensor([state]), tensor([action])))
  return stepped.map((x, i) => x - (state[i] ?? 0))
}
const columns = [0, 1, 2].map(column)
// Weight [2, 3]: row i holds the effect of each input on the change of state i.
const weightOf = (scale: number): Value => tensor([0, 1].map((i) => columns.map((c) => scale * (c[i] ?? 0))))
const linear = (scale = 1, bias = [0, 0]) => {
  const net = new Linear(3, 2, { key: key(0) })
  return { net, params: { weight: weightOf(scale), bias: tensor(bias) } }
}

const states = normal(key(1), [16, 2])
const actions = normal(key(2), [16, 1])

describe('controlModelFromNetworks', () => {
  it('reproduces a linear system from members whose weights are its own, for any batch shape', () => {
    const { net, params } = linear()
    const model = controlModelFromNetworks(net, [params], { base })
    const expected = flat(base.dynamics(states, actions))
    const got = flat(model.dynamics(states, actions))
    for (const [i, e] of expected.entries()) expect(got[i]).toBeCloseTo(e, 12)
    // One state alone, and a batch of batches.
    const single = flat(base.dynamics(tensor([0.3, -0.2]), tensor([0.7])))
    for (const [i, e] of flat(model.dynamics(tensor([0.3, -0.2]), tensor([0.7]))).entries())
      expect(e).toBeCloseTo(single[i] ?? 0, 12)
    const lots = stack([states, states])
    const lotsActions = stack([actions, actions])
    const bigExpected = flat(base.dynamics(lots, lotsActions))
    const big = model.dynamics(lots, lotsActions)
    expect(big.shape).toEqual([2, 16, 2])
    for (const [i, e] of flat(big).entries()) expect(e).toBeCloseTo(bigExpected[i] ?? 0, 12)
  })

  it('averages the members, predicts the next state when asked, and undoes the scaling it is given', () => {
    const a = linear(1)
    const b = linear(3)
    const mean = controlModelFromNetworks(a.net, [a.params, b.params], { base })
    const doubled = flat(mean.dynamics(states, actions))
    const step = flat(sub(base.dynamics(states, actions), states))
    for (const [i, x] of flat(states).entries()) expect(doubled[i]).toBeCloseTo(x + 2 * (step[i] ?? 0), 12)
    // Next-state output: the same weights plus the identity on the state inputs.
    const identity = tensor([
      [1, 0, 0],
      [0, 1, 0],
    ])
    const direct = controlModelFromNetworks(
      a.net,
      [
        {
          weight: tensor([0, 1].map((i) => columns.map((c, j) => (c[i] ?? 0) + (j === i ? 1 : 0)))),
          bias: tensor([0, 0]),
        },
      ],
      { base, predictDelta: false },
    )
    expect(identity.shape).toEqual([2, 3])
    const next = flat(base.dynamics(states, actions))
    for (const [i, e] of flat(direct.dynamics(states, actions)).entries()) expect(e).toBeCloseTo(next[i] ?? 0, 12)
    // A normaliser: inputs (f - 1) / 2, outputs y * 3 + 0.5 around the same weights.
    const scaled = controlModelFromNetworks(a.net, [a.params], {
      base,
      normaliser: { inputMean: [1, 1, 1], inputScale: [2, 2, 2], outputMean: [0.5, 0.5], outputScale: [3, 3] },
    })
    const state = [0.4, -0.6]
    const force = [0.9]
    const features = [...state, ...force].map((x) => (x - 1) / 2)
    const expected = state.map(
      (x, i) => x + 3 * columns.reduce((acc, c, j) => acc + (c[i] ?? 0) * (features[j] ?? 0), 0) + 0.5,
    )
    for (const [i, e] of flat(scaled.dynamics(tensor([state]), tensor([force]))).entries())
      expect(e).toBeCloseTo(expected[i] ?? 0, 12)
  })

  it('draws one member per row when sampling, afresh at every call', () => {
    const low = {
      net: new Linear(3, 2, { key: key(0) }),
      params: { weight: mul(weightOf(1), 0), bias: tensor([0, 0]) },
    }
    const high = { params: { weight: mul(weightOf(1), 0), bias: tensor([10, 10]) } }
    const sampled = (): ReturnType<typeof controlModelFromNetworks> =>
      controlModelFromNetworks(low.net, [low.params, high.params], { base, aggregate: 'sample', key: key(7) })
    const model = sampled()
    const rows = normal(key(3), [64, 2])
    const first = flat(
      sub(
        model.dynamics(
          rows,
          tensor(
            Array.from(flat(rows))
              .slice(0, 64)
              .map((x) => [x]),
          ),
        ),
        rows,
      ),
    )
    expect(first.every((d) => Math.abs(d) < 1e-12 || Math.abs(d - 10) < 1e-12)).toBe(true)
    const tens = first.filter((d) => d > 5).length
    expect(tens).toBeGreaterThan(40)
    expect(tens).toBeLessThan(88)
    // The two outputs of one row are the same member's.
    for (let r = 0; r < 64; r++) expect(first[2 * r]).toBeCloseTo(first[2 * r + 1] ?? 0, 12)
    // The next call draws again; a model built with the same key starts the same sequence.
    const second = flat(
      sub(
        model.dynamics(
          rows,
          tensor(
            Array.from(flat(rows))
              .slice(0, 64)
              .map((x) => [x]),
          ),
        ),
        rows,
      ),
    )
    expect(second).not.toEqual(first)
    const again = flat(
      sub(
        sampled().dynamics(
          rows,
          tensor(
            Array.from(flat(rows))
              .slice(0, 64)
              .map((x) => [x]),
          ),
        ),
        rows,
      ),
    )
    expect(again).toEqual(first)
    // The mean of the same members is 5 everywhere.
    const mean = controlModelFromNetworks(low.net, [low.params, high.params], { base })
    for (const d of flat(
      sub(
        mean.dynamics(
          rows,
          tensor(
            Array.from(flat(rows))
              .slice(0, 64)
              .map((x) => [x]),
          ),
        ),
        rows,
      ),
    ))
      expect(d).toBeCloseTo(5, 12)
  })

  it("keeps the base model's cost, bounds and sizes, and drops its equilibrium", () => {
    const { net, params } = linear()
    const model = controlModelFromNetworks(net, [params], { base })
    expect(model.id).toBe('DoubleIntegrator-v0-learned')
    expect([model.stateSize, model.actionSize, model.dt]).toEqual([base.stateSize, base.actionSize, base.dt])
    expect(model.actionLow).toEqual(base.actionLow)
    expect(model.equilibrium).toBeUndefined()
    expect(flat(model.cost(states, actions))).toEqual(flat(base.cost(states, actions)))
    expect(controlModelFromNetworks(net, [params], { base, id: 'mine' }).id).toBe('mine')
  })

  it('needs members that pair up with the networks', () => {
    const { net, params } = linear()
    expect(() => controlModelFromNetworks(net, [], { base })).toThrow(/at least one member/)
    expect(() => controlModelFromNetworks([net, net], [params, params, params], { base })).toThrow(
      /2 networks for 3 parameter sets/,
    )
  })
})

describe('fitDynamicsEnsemble', () => {
  const data = (n: number) => {
    const s = normal(key(11), [n, 2])
    const a = normal(key(12), [n, 1])
    return { states: s, actions: a, nextStates: base.dynamics(s, a) }
  }

  it('recovers a linear system from its transitions with a linear network, on held-out states', () => {
    const fitted = fitDynamicsEnsemble(data(96), {
      base,
      members: 2,
      hidden: [],
      steps: 400,
      learningRate: 0.05,
      key: key(5),
    })
    const truth = flat(base.dynamics(states, actions))
    const got = flat(fitted.model.dynamics(states, actions))
    const worst = Math.max(...truth.map((t, i) => Math.abs(t - (got[i] ?? 0))))
    expect(worst).toBeLessThan(2e-3)
    expect(fitted.params).toHaveLength(2)
    expect(fitted.nets).toHaveLength(2)
    expect(fitted.losses.every((l) => l < 1e-4)).toBe(true)
    expect(fitted.normaliser).toBeDefined()
  })

  it('checks its data', () => {
    const d = data(8)
    expect(() => fitDynamicsEnsemble({ ...d, actions: normal(key(0), [7, 1]) }, { base })).toThrow(/differ in length/)
    expect(() => fitDynamicsEnsemble({ ...d, actions: normal(key(0), [8, 2]) }, { base })).toThrow(/actions of size 1/)
    expect(() => fitDynamicsEnsemble(data(1), { base })).toThrow(/at least two/)
    expect(() => fitDynamicsEnsemble(d, { base, members: 0 })).toThrow(/positive integer/)
  })

  it('gives mpcAgent a model to plan in: the learned plan nearly matches the exact one', () => {
    const fitted = fitDynamicsEnsemble(data(96), {
      base,
      members: 2,
      hidden: [],
      steps: 400,
      learningRate: 0.05,
      key: key(5),
    })
    const run = (model: typeof base) => {
      const env = timeLimit(controlModelEnv(base, { initial: () => [1, 0] }), 20)
      const agent = mpcAgent(model, { planner: 'cem', horizon: 8, population: 24, iterations: 2 })
      return trainAgent(env, agent, { episodes: 1, seed: 3, checkpoints: false }).returns[0] ?? Number.NaN
    }
    const exact = run(base)
    const learned = run(fitted.model)
    // A model in which the force does nothing cannot steer: the planner uses the model it is given.
    const blind = linear(0)
    const none = run(controlModelFromNetworks(blind.net, [blind.params], { base }))
    // Returns are minus the summed cost: the learned model's run costs about what the exact one does.
    expect(-learned).toBeLessThan(-exact * 1.1)
    expect(-none).toBeGreaterThan(-exact * 1.1)
  })
})

describe('dynamicsEnsemble', () => {
  const s = normal(key(11), [32, 2])
  const a = normal(key(12), [32, 1])
  const x = concat([s, a], 1)
  const y = base.dynamics(s, a)
  const options = { base, members: 2, hidden: [4], steps: 20, key: key(5) }

  it('predicts what the model of fitDynamicsEnsemble predicts, and again when revived from its parameters', () => {
    const plain = fitDynamicsEnsemble({ states: s, actions: a, nextStates: y }, options)
    const estimator = dynamicsEnsemble(options)
    const fitted = estimator.fit({ x, y })
    const expected = flat(plain.model.dynamics(s, a))
    expect(flat(fitted.predict(x))).toEqual(expected)
    expect(flat(estimator.revive(JSON.parse(JSON.stringify(fitted.params))).predict(x))).toEqual(expected)
    expect(fitted.losses).toEqual([...plain.losses])
  })

  it('records each member’s loss and what each member predicts, when asked', () => {
    const on = dynamicsEnsemble(options).withObservables({ fit: 'all', predict: 'all' })
    const fitted = on.fit({ x, y })
    const losses = fitted.observed['solver/memberLoss']
    expect(flat(losses.steps)).toEqual([1, 2])
    expect(flat(losses.values)).toEqual([...fitted.losses])
    const q = fitted.query(x)
    const members = q.observed['query/members']
    expect(members.shape).toEqual([2, 32, 2])
    const predicted = flat(q.predicted)
    const sum = flat(members)
    for (const [i, v] of predicted.entries()) expect(((sum[i] ?? 0) + (sum[i + 64] ?? 0)) / 2).toBeCloseTo(v, 10)
  })
})
