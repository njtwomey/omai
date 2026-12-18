import { describe, expect, it } from 'vitest'
import { xy } from '../../data/index.ts'
import { gaussianKl, gaussianLogLikelihood, mse, negativeElbo, pdeResidualLoss } from '../../losses/index.ts'
import { eigh, lstsq } from '../../numerics/linalg/index.ts'
import { adam, sgd } from '../../optim/index.ts'
import { key, normal } from '../../random/index.ts'
import {
  abs,
  add,
  asTensor,
  concat,
  exp,
  item,
  linspace,
  matmul,
  max,
  mean,
  mul,
  ones,
  reshape,
  sin,
  sliceAxis,
  square,
  sub,
  sum,
  type Tensor,
  tensor,
  toFlat,
  transpose,
  type Value,
} from '../../tensor/index.ts'
import { encodeState, metricSeries, recorder, runAlgorithm, tensorSeries, tracePolicy } from '../../trace/index.ts'
import * as NN from '../index.ts'

const mseLoss = (p: Value, t: Value): Value => mse(p, t)

describe('fit with an objective over the parameters and a batch', () => {
  // A linear Gaussian VAE with a one-dimensional latent and unit observation noise: its best ELBO is the
  // log-likelihood of probabilistic PCA with sigma^2 = 1 (Tipping and Bishop 1999; Lucas et al. 2019), whose maximum
  // has a closed form in the eigenvalues of the sample covariance.
  const n = 64
  const z = normal(key(10), [n, 1])
  const noise = normal(key(11), [n, 2])
  const x = add(add(matmul(z, [[2, 1]]), mul(noise, 0.5)), [1, -1]) as Tensor
  const vae = new NN.ModuleDict({
    encoder: new NN.Linear(2, 2, { key: key(1) }),
    decoder: new NN.Linear(1, 2, { key: key(2) }),
  })
  const encode = (p: NN.Params, rows: Value): { readonly m: Value; readonly logVar: Value } => {
    const h = vae.get('encoder').apply(p['encoder'] as NN.Params, rows)
    return { m: sliceAxis(h, 1, 0, 1), logVar: sliceAxis(h, 1, 1, 2) }
  }
  const objective: NN.FitObjective = (params, batch, scope) => {
    const { m, logVar } = encode(params, batch.x)
    const eps = normal(scope.key, [batch.x.shape[0] ?? 0, 1])
    const sample = add(m, mul(exp(mul(logVar, 0.5)), eps))
    const reconstruction = vae.get('decoder').apply(params['decoder'] as NN.Params, sample)
    return negativeElbo(gaussianLogLikelihood(reconstruction, batch.x), gaussianKl(m, logVar, { reduction: 'none' }))
  }
  // The exact negative ELBO per row of the linear model (no Monte Carlo): E||x - W z - b||^2 = ||x - W m - b||^2 + |W|^2 s.
  const exactNegativeElbo = (params: NN.Params): number => {
    const { m, logVar } = encode(params, x)
    const decoder = params['decoder'] as NN.Params
    const w = decoder['weight'] as Value
    const b = decoder['bias'] as Value
    const s = exp(logVar)
    const residual = sum(square(sub(x, add(matmul(m, transpose(w)), b))), 1)
    const spread = mul(reshape(s, [-1]), sum(square(w)))
    const logLik = mul(add(add(residual, spread), 2 * Math.log(2 * Math.PI)), -0.5)
    const kl = mul(sub(sub(add(square(m), s), 1), logVar), 0.5)
    return item(mean(sub(reshape(kl, [-1]), logLik)))
  }
  const centred = sub(x, mean(x, 0))
  const covariance = mul(matmul(transpose(centred), centred), 1 / n)
  const [small, large] = toFlat(eigh(covariance).eigenvalues)
  // -log p(x) per row of pPCA with sigma^2 = 1 at its maximum: (2 log 2 pi + log l1 + 1 + l2) / 2 when l1 > 1 > l2.
  const ppcaNll = 0.5 * (2 * Math.log(2 * Math.PI) + Math.log(large ?? 1) + 1 + (small ?? 0))

  it('trains a VAE-style loss: the ELBO rises to the probabilistic PCA likelihood and stays below it', () => {
    expect(large).toBeGreaterThan(1)
    expect(small).toBeLessThan(1)
    const r = NN.fit(vae, xy(x, x), {
      objective,
      phases: [
        { name: 'fast', optimizer: adam({ learningRate: 0.05 }), steps: 300 },
        { name: 'slow', optimizer: adam({ learningRate: 0.005 }), steps: 200 },
      ],
      key: key(3),
    })
    const first = r.losses.slice(0, 10).reduce((a, b) => a + b, 0) / 10
    const lastTen = r.losses.slice(-10).reduce((a, b) => a + b, 0) / 10
    expect(lastTen).toBeLessThan(first - 0.5)
    const trained = exactNegativeElbo(r.params)
    // The ELBO is a lower bound on the log-likelihood, and the linear VAE reaches it (to 5e-4 nats here).
    expect(trained).toBeGreaterThanOrEqual(ppcaNll - 1e-9)
    expect(trained - ppcaNll).toBeLessThan(5e-3)
  })

  it('validates with the objective in evaluation mode', () => {
    const net = NN.mlp([1, 1], { key: key(4) })
    const data = xy([[0], [1], [2]], [[1], [3], [5]])
    const rec = recorder()
    NN.fit(net, data, {
      objective: (p, b, s) => mse(s.apply(p, b.x), b.y),
      optimizer: sgd({ learningRate: 0.05 }),
      epochs: 3,
      validation: { data },
      tracer: rec,
    })
    const train = metricSeries(rec.run(), 'epochLoss').values
    const valid = metricSeries(rec.run(), 'valLoss').values
    expect(valid).toHaveLength(3)
    expect(valid[0]).toBeLessThan(train[0] ?? 0)
  })

  it('refuses both a loss and an objective, or neither', () => {
    const net = NN.mlp([1, 1])
    const data = xy([[0]], [[1]])
    const optimizer = sgd({ learningRate: 0.1 })
    expect(() => NN.fitAlgorithm(net, data, { optimizer, epochs: 1 })).toThrow(/one of them/)
    expect(() =>
      NN.fitAlgorithm(net, data, {
        loss: mseLoss,
        objective: (p, b, s) => mse(s.apply(p, b.x), b.y),
        optimizer,
        epochs: 1,
      }),
    ).toThrow(/one of them/)
  })
})

describe('fit guards', () => {
  it('refuses rows it cannot count, and stops a run whose loss is not a number', () => {
    const bare = { x: tensor([[0], [1]]), y: tensor([[1], [2]]) } as unknown as ReturnType<typeof xy>
    const run = (data: ReturnType<typeof xy>, loss = mse) =>
      NN.fit(NN.mlp([1, 1]), data, { loss, optimizer: sgd({ learningRate: 0.1 }), epochs: 3 })
    expect(() => run(bare)).toThrow(/no rows/)
    const r = run(xy([[0], [1]], [[1], [2]]), (p) => mse(p, tensor([[Number.NaN], [1]])))
    expect(r.status).toBe('diverged')
    expect(r.steps).toBe(1)
  })
})

describe('fit readouts', () => {
  const xs = linspace(-1, 1, 8)
  const data = xy(reshape(xs, [8, 1]), reshape(sin(mul(xs, 2)), [8, 1]))
  const grid = reshape(linspace(-1, 1, 5), [5, 1])
  const readouts = {
    field: { at: [0, 5, 12], read: (_p: NN.Params, s: NN.ReadoutScope): Value => s.apply(grid) },
    fitLoss: { every: 4, read: (_p: NN.Params, s: NN.ReadoutScope): number => item(mse(s.apply(data.x), data.y)) },
  }
  const options = { loss: mseLoss, optimizer: sgd({ learningRate: 0.2 }), epochs: 12, readouts, key: key(5) }

  it('are kept at the steps asked for, the first at the starting parameters', () => {
    const net = NN.mlp([1, 4, 1], { key: key(6) })
    const start = toFlat(net.apply(net.params, grid, { train: false }))
    const r = NN.fit(net, data, options)
    expect(r.readouts['field']?.map((v) => v.step)).toEqual([0, 5, 12])
    expect(r.readouts['fitLoss']?.map((v) => v.step)).toEqual([0, 4, 8, 12])
    expect(toFlat(r.readouts['field']?.[0]?.value as Tensor)).toEqual(start)
    const end = toFlat(net.apply(r.params, grid, { train: false }))
    expect(toFlat(r.readouts['field']?.[2]?.value as Tensor)).toEqual(end)
    // The loss readout at step k is the loss of the parameters after k steps: the minibatch loss of step k.
    expect(r.readouts['fitLoss']?.[1]?.value).toBeCloseTo(r.losses[4] ?? 0, 12)
  })

  it('are on the tape, so a player replays them, and a resumed run reads the same', () => {
    const rec = recorder()
    const r = NN.fit(NN.mlp([1, 4, 1], { key: key(6) }), data, {
      ...options,
      tracer: rec,
      policy: tracePolicy({ tensors: true, roles: ['output'], detail: 'full' }),
    })
    const tape = tensorSeries(rec.run(), 'readout/field')
    expect(tape.map((e) => e.step)).toEqual([0, 5, 12])
    expect(tape.map((e) => e.values)).toEqual(r.readouts['field']?.map((v) => toFlat(v.value as Tensor)))
    expect(metricSeries(rec.run(), 'readout/fitLoss').values).toEqual(r.readouts['fitLoss']?.map((v) => v.value))
    // Resume from the serialised state at step 5: the readout at step 12 is the same.
    const alg = NN.fitAlgorithm(NN.mlp([1, 4, 1], { key: key(6) }), data, options)
    const mid = runAlgorithm(alg, { maxSteps: 5 })
    const json = encodeState(alg, mid.state)
    const rest = runAlgorithm(alg, { maxSteps: 12, start: { state: json, step: 5, serialised: true } })
    expect(rest.steps).toBe(12)
    const resumed = rest.state.readouts?.find((v) => v.name === 'field')
    expect(toFlat(resumed?.value as Tensor)).toEqual(toFlat(r.readouts['field']?.[2]?.value as Tensor))
  })
})

describe('fit phases', () => {
  const xs = reshape(linspace(0, 1, 6), [6, 1])
  const rows = asTensor([
    [1, 0.5],
    [0.2, 1],
    [0.4, 0.3],
    [0.9, 0.1],
    [0.3, 0.8],
    [0.6, 0.6],
  ])
  const targets = add(matmul(rows, [[1.5], [-2]]), mul(sin(mul(xs, 7)), 0.1))
  const data = xy(rows, targets)

  it('an L-BFGS phase reaches the least-squares solution and ends converged', () => {
    const net = new NN.Linear(2, 1, { key: key(7) })
    const r = NN.fit(net, data, { loss: mseLoss, phases: [{ lbfgs: { gradTol: 1e-10, ftol: 1e-15 }, steps: 50 }] })
    expect(r.status).toBe('converged')
    expect(r.steps).toBeLessThan(50)
    // The reference: the least-squares solution of [rows, 1] b = targets.
    const design = concat([rows, ones([6, 1])], 1)
    const solution = toFlat(lstsq(design, targets))
    const weight = toFlat(r.params['weight'] as Value)
    const bias = toFlat(r.params['bias'] as Value)
    expect(weight[0]).toBeCloseTo(solution[0] ?? 0, 6)
    expect(weight[1]).toBeCloseTo(solution[1] ?? 0, 6)
    expect(bias[0]).toBeCloseTo(solution[2] ?? 0, 6)
  })

  it('goes from Adam to L-BFGS, records the phase and resets the optimiser state', () => {
    const rec = recorder()
    const r = NN.fit(NN.mlp([2, 4, 1], { key: key(8) }), data, {
      loss: mseLoss,
      phases: [
        { name: 'adam', optimizer: adam({ learningRate: 0.01 }), steps: 20 },
        { name: 'lbfgs', lbfgs: {}, steps: 30 },
      ],
      tracer: rec,
    })
    expect(r.phases[0]).toEqual({ name: 'adam', start: 0, steps: 20 })
    expect(r.phases[1]?.name).toBe('lbfgs')
    expect(r.phases[1]?.start).toBe(20)
    const phase = metricSeries(rec.run(), 'phase')
    expect(phase.values.slice(0, 20).every((v) => v === 0)).toBe(true)
    expect(phase.values.slice(20).every((v) => v === 1)).toBe(true)
    const logs = rec.run().events.flatMap((e) => (e.type === 'log' ? [e.text] : []))
    expect(logs).toContain('phase 0: adam')
    expect(logs).toContain('phase 1: lbfgs')
    // L-BFGS takes over from where Adam left the loss and lowers it further.
    expect(r.losses.at(-1)).toBeLessThan(r.losses[19] ?? 0)
  })

  it('refuses phases together with an optimizer', () => {
    expect(() =>
      NN.fitAlgorithm(NN.mlp([2, 1]), data, {
        loss: mseLoss,
        optimizer: sgd({ learningRate: 0.1 }),
        phases: [{ lbfgs: {}, steps: 3 }],
      }),
    ).toThrow(/not both/)
  })

  it('a physics-informed residual (u" = f on [0, 1], u(0) = u(1) = 0) reaches 1e-3 after Adam then L-BFGS', () => {
    // u = sin(pi x), f = -pi^2 sin(pi x).
    const points = reshape(linspace(0, 1, 12), [12, 1])
    const f = reshape(mul(sin(mul(points, Math.PI)), -(Math.PI ** 2)), [12])
    const ends = asTensor([[0], [1]])
    const grid = reshape(linspace(0, 1, 21), [21, 1])
    const truth = reshape(sin(mul(grid, Math.PI)), [21])
    const net = NN.mlp([1, 12, 1], { key: key(9), activation: () => new NN.Tanh() })
    const objective: NN.FitObjective = (params, batch, scope) => {
      const u = (q: Value): Value => reshape(scope.apply(params, q), [-1])
      const residual = pdeResidualLoss(u, batch.x, (d) =>
        sub(reshape(d.laplacian as Value, [-1]), reshape(batch.y, [-1])),
      )
      return add(residual, mean(square(u(ends))))
    }
    const error = (_p: NN.Params, s: NN.ReadoutScope): number =>
      item(max(abs(sub(reshape(s.apply(grid), [21]), truth))))
    const r = NN.fit(net, xy(points, f), {
      objective,
      phases: [
        { name: 'adam', optimizer: adam({ learningRate: 0.02 }), steps: 200 },
        { name: 'lbfgs', lbfgs: {}, steps: 150 },
      ],
      readouts: { error: { every: 50, read: error } },
      key: key(12),
    })
    const errors = r.readouts['error'] ?? []
    const afterAdam = errors.find((e) => e.step === 200)?.value as number
    const final = errors.at(-1)?.value as number
    // Adam alone leaves a maximum error of about 3e-2; L-BFGS converges to about 1e-4.
    expect(final).toBeLessThan(1e-3)
    expect(r.status).toBe('converged')
    expect(final).toBeLessThan(afterAdam)
  })
})

describe('an L-BFGS phase builds its flat objective once', () => {
  it('gives the losses it gave when the phase flattened the parameters twice (pinned)', () => {
    const rows = asTensor([
      [0.1, 0.2],
      [0.4, 0.3],
      [0.9, 0.1],
      [0.3, 0.8],
      [0.6, 0.6],
      [0.2, 0.5],
    ])
    const targets = add(matmul(rows, [[1.5], [-2]]), mul(reshape(linspace(0, 1, 6), [6, 1]), 0.1))
    const r = NN.fit(NN.mlp([2, 4, 1], { key: key(8) }), xy(rows, targets), {
      loss: mse,
      phases: [
        { name: 'adam', optimizer: adam({ learningRate: 0.01 }), steps: 5 },
        { name: 'lbfgs', lbfgs: {}, steps: 8 },
      ],
    })
    const pinned = [
      0.7221172631698409, 0.6915927460961663, 0.6657577133823773, 0.6430836249020504, 0.6239508990749311,
      0.4663380439063705, 0.45039225449972203, 0.36972040569824527, 0.3190718777471186, 0.2733290446953814,
      0.1499809722215608, 0.0526676528721513, 0.04096541921945982,
    ]
    expect(r.losses).toEqual(pinned.map((v) => expect.closeTo(v, 12)))
  })
})
