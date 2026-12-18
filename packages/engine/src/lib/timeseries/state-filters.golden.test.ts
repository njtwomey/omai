import { describe, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../testing/golden.ts'
import { runFixture } from '../../testing/systems.ts'
import { type NonlinearModel, nonlinearFilters, particleProposals, resamplers } from '../dynamics/filtering/index.ts'
import { key } from '../random/index.ts'
import { completeOption, type SpaceValue } from '../space/index.ts'
import {
  add,
  matmul,
  mul,
  reshape,
  sin,
  sliceAxis,
  stack,
  sum,
  type Tensor,
  tensor,
  type Value,
} from '../tensor/index.ts'
import { nonlinearFilter, particleFilter, stateSpaceData } from './state-filters.ts'

// The pendulum observed through its sine, as in the filterpy cases of dynamics/filtering/nonlinear.
const at = (x: Value, i: number): Value => sum(sliceAxis(x, 0, i, i + 1))
const DT = 0.1
const pendulum: NonlinearModel = {
  f: (x) => stack([add(at(x, 0), mul(at(x, 1), DT)), add(at(x, 1), mul(sin(at(x, 0)), -DT * 9.81))]),
  h: (x) => stack([sin(at(x, 0))]),
  Q: [
    [1e-4, 0],
    [0, 1e-3],
  ],
  R: [[0.01]],
  x0: [0.5, 0],
  P0: [
    [0.1, 0],
    [0, 0.1],
  ],
}

const extended = completeOption(nonlinearFilters, { kind: 'extended' })
const unscented = completeOption(nonlinearFilters, { kind: 'unscented', alpha: 0.3, beta: 2, kappa: 1 })

const filtered = (z: Tensor, filter: SpaceValue) =>
  nonlinearFilter.with({ filter }).fit(stateSpaceData(z, { model: pendulum })).params

const covariancesOf = (rows: readonly (readonly number[])[]): Value => reshape(tensor(rows), [rows.length, 2, 2])

// The nonlinear Kalman filter estimator, held to filterpy's extended and unscented filters.
describe('the nonlinear filter estimator against filterpy', () => {
  runFixture(
    'dynamics/filtering/nonlinear',
    {
      ukf_means: ([z]) => tensor(filtered(z as Tensor, unscented).means),
      ukf_covs: ([z]) => covariancesOf(filtered(z as Tensor, unscented).covariances),
      ekf_means: ([z]) => tensor(filtered(z as Tensor, extended).means),
      ekf_covs: ([z]) => covariancesOf(filtered(z as Tensor, extended).covariances),
    },
    it,
  )
})

// The particle filter estimator, held to the exact Kalman filter of a linear Gaussian model within Monte Carlo error.
describe('the particle filter estimator against the Kalman filter of filterpy', () => {
  for (const c of loadFixture('timeseries/state_filters').cases) {
    it(c.name, () => {
      const [z, F, H, Q, R, x0, P0] = c.inputs.map((x) => decode(x) as Tensor) as [
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
      ]
      const apply = (a: Tensor, x: Value): Value => reshape(matmul(a, reshape(x, [-1, 1])), [-1])
      const model: NonlinearModel = { f: (x) => apply(F, x), h: (x) => apply(H, x), Q, R, x0, P0 }
      const p = c.params
      const fit = particleFilter
        .with({
          particles: p['particles'] as number,
          proposal: completeOption(particleProposals, { kind: p['proposal'] as string }),
          resampling: completeOption(resamplers, { kind: p['resampling'] as string }),
        })
        .fit(stateSpaceData(z, { model }), { key: key(1) })
      const got = c.fn === 'particleMeans' ? tensor(fit.params.means) : fit.params.logEvidence
      expectMatches(got, c.output, c.rtol, c.atol, c.name)
    })
  }
})
