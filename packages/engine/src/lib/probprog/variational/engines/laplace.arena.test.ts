// The Laplace approximation finds the mode with a quasi-Newton method and takes the Hessian there, both through the transforms
// that run inside the arena of small tensors. The mode, the covariance and the evidence are the same bits with the arena on and off.

import { describe, expect, it } from 'vitest'
import { withArena } from '../../../../testing/arena.ts'
import { MODELS } from '../../../../testing/probprog.ts'
import { key } from '../../../random/index.ts'
import { toFlat } from '../../../tensor/index.ts'
import type { Model } from '../../primitives.ts'
import { laplaceApproximation } from './laplace.ts'

const sites: Record<string, string> = { normalMean: 'mu', mvn: 'x' }

describe('the Laplace approximation is bit-identical with and without the arena', () => {
  it.each(Object.keys(sites))('%s: the mean, the variance, the evidence and the status', (name) => {
    const fit = (): readonly unknown[] => {
      const post = laplaceApproximation(MODELS[name] as Model, undefined, { key: key(0) })
      const site = sites[name] as string
      return [post.status, post.logEvidence?.value, ...toFlat(post.mean(site)), ...toFlat(post.variance(site))]
    }
    const on = withArena(true, fit)
    const off = withArena(false, fit)
    expect(on.length).toBeGreaterThan(3)
    expect(on.length).toBe(off.length)
    for (const [i, v] of on.entries()) expect(Object.is(v, off[i]), `entry ${i}`).toBe(true)
  })
})
