import { describe, expect, it } from 'vitest'
import { rbfKernel } from '../kernels/index.ts'
import { key } from '../random/index.ts'
import { toFlat, type Value } from '../tensor/index.ts'
import { gpFunctionTasks } from './gp-function-tasks.ts'

const flat = (v: unknown): number[] => Array.from(toFlat(v as Value))

describe('gpFunctionTasks', () => {
  it('draws n points of a task, with the noiseless function beside the observations', () => {
    const tasks = gpFunctionTasks({ n: 10, noise: 0.1 })
    const task = tasks.sample(key(0))
    expect(task.x.shape).toEqual([10, 1])
    expect(task.y.shape).toEqual([10, 1])
    expect(task.f.shape).toEqual([10, 1])
    for (const v of flat(task.x)) {
      expect(v).toBeGreaterThanOrEqual(-2)
      expect(v).toBeLessThanOrEqual(2)
    }
    // The observations are the function plus noise of the stated scale.
    const noise = flat(task.y).map((v, i) => v - (flat(task.f)[i] ?? 0))
    expect(Math.max(...noise.map(Math.abs))).toBeLessThan(0.5)
    expect(Math.max(...noise.map(Math.abs))).toBeGreaterThan(0)
  })

  it('is determined by the key, and a key gives a different task from another', () => {
    const tasks = gpFunctionTasks({ n: 6 })
    expect(flat(tasks.sample(key(3)).y)).toEqual(flat(tasks.sample(key(3)).y))
    expect(flat(tasks.sample(key(3)).y)).not.toEqual(flat(tasks.sample(key(4)).y))
  })

  it('has no noise when asked for none, and uses the inputs it is given', () => {
    const tasks = gpFunctionTasks({ noise: 0 })
    const at = [[-1], [0], [0.5], [2]]
    const task = tasks.sample(key(0), { at })
    expect(flat(task.x)).toEqual([-1, 0, 0.5, 2])
    expect(flat(task.y)).toEqual(flat(task.f))
  })

  it('draws from the Gaussian process: the covariance of the draws at fixed inputs is the kernel', () => {
    const tasks = gpFunctionTasks({ noise: 0 })
    const at = [[0], [0.5], [2]]
    const draws = Array.from({ length: 400 }, (_, i) => flat(tasks.sample(key(i), { at }).f))
    const cov = (a: number, b: number): number =>
      draws.reduce((s, d) => s + (d[a] ?? 0) * (d[b] ?? 0), 0) / draws.length
    // The RBF kernel with length scale 1: k(0, 0) = 1, k(0, 0.5) = exp(-1/8), k(0, 2) = exp(-2).
    expect(Math.abs(cov(0, 0) - 1)).toBeLessThan(0.2)
    expect(Math.abs(cov(0, 1) - Math.exp(-0.125))).toBeLessThan(0.2)
    expect(Math.abs(cov(0, 2) - Math.exp(-2))).toBeLessThan(0.15)
  })

  it('follows the length scale of the kernel, and takes inputs of several dimensions', () => {
    const wiggly = gpFunctionTasks({ kernel: rbfKernel({ lengthScale: 0.1 }), noise: 0 })
    const smooth = gpFunctionTasks({ kernel: rbfKernel({ lengthScale: 2 }), noise: 0 })
    const at = Array.from({ length: 8 }, (_, i) => [-2 + (4 * i) / 7])
    const roughness = (t: { sample: typeof wiggly.sample }): number =>
      Array.from({ length: 20 }, (_, i) => {
        const f = flat(t.sample(key(i), { at }).f)
        return f.slice(1).reduce((s, v, j) => s + (v - (f[j] ?? 0)) ** 2, 0)
      }).reduce((s, v) => s + v, 0)
    expect(roughness(wiggly)).toBeGreaterThan(3 * roughness(smooth))
    expect(gpFunctionTasks({ dim: 2, n: 5 }).sample(key(0)).x.shape).toEqual([5, 2])
  })

  it('refuses a negative noise, an empty range and an empty task', () => {
    expect(() => gpFunctionTasks({ noise: -1 })).toThrow(/noise/)
    expect(() => gpFunctionTasks({ range: [1, 1] })).toThrow(/range/)
    expect(() => gpFunctionTasks({ n: 0 })).toThrow(/positive integers/)
  })
})
