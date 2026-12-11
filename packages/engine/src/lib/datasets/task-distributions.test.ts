import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { abs, item, max, mean, mul, sin, sub, toFlat } from '../tensor/index.ts'
import { fewShotTasks, sineTasks } from './task-distributions.ts'

describe('sineTasks', () => {
  const tasks = sineTasks()

  it('draws amplitude and phase inside their ranges, differently for different keys', () => {
    const drawn = Array.from({ length: 40 }, (_, i) => tasks.sample(key(i)))
    for (const t of drawn) {
      expect(t.amplitude).toBeGreaterThanOrEqual(0.1)
      expect(t.amplitude).toBeLessThanOrEqual(5)
      expect(t.phase).toBeGreaterThanOrEqual(0)
      expect(t.phase).toBeLessThanOrEqual(Math.PI)
    }
    expect(new Set(drawn.map((t) => t.amplitude)).size).toBe(40)
    expect(Math.max(...drawn.map((t) => t.amplitude))).toBeGreaterThan(4)
    expect(Math.min(...drawn.map((t) => t.amplitude))).toBeLessThan(1)
  })

  it('puts the points on y = A sin(x - phase) with inputs in the range, as columns', () => {
    const task = { amplitude: 2.5, phase: 1.2 }
    const { x, y } = tasks.points(task, key(3), 30)
    expect(x.shape).toEqual([30, 1])
    expect(y.shape).toEqual([30, 1])
    expect(Math.min(...toFlat(x))).toBeGreaterThanOrEqual(-5)
    expect(Math.max(...toFlat(x))).toBeLessThanOrEqual(5)
    expect(item(max(abs(sub(y, mul(sin(sub(x, 1.2)), 2.5)))))).toBeLessThan(1e-12)
  })

  it('is reproducible from keys and adds noise of the stated size', () => {
    const task = { amplitude: 1, phase: 0 }
    expect(toFlat(tasks.points(task, key(5), 4).y)).toEqual(toFlat(tasks.points(task, key(5), 4).y))
    const noisy = sineTasks({ noise: 0.5 }).points(task, key(6), 4000)
    const residual = sub(noisy.y, tasks.truth(task, noisy.x))
    expect(Math.abs(item(mean(residual)))).toBeLessThan(0.05)
    expect(Math.sqrt(item(mean(mul(residual, residual))))).toBeCloseTo(0.5, 1)
  })

  it('honours custom ranges', () => {
    const narrow = sineTasks({ amplitude: [1, 1], phase: [0.5, 0.5], x: [0, 1] })
    expect(narrow.sample(key(1))).toEqual({ amplitude: 1, phase: 0.5 })
    const { x } = narrow.points({ amplitude: 1, phase: 0.5 }, key(2), 20)
    expect(Math.min(...toFlat(x))).toBeGreaterThanOrEqual(0)
    expect(Math.max(...toFlat(x))).toBeLessThanOrEqual(1)
  })
})

describe('fewShotTasks', () => {
  it('splits one task into a support set and a query set of the stated sizes', () => {
    const t = fewShotTasks(sineTasks(), { shots: 5, queries: 7 })(key(0))
    expect(t.support.x.shape).toEqual([5, 1])
    expect(t.query.y.shape).toEqual([7, 1])
    // Both sets lie on the same curve.
    const truth = sineTasks().truth
    for (const s of [t.support, t.query]) expect(item(max(abs(sub(s.y, truth(t.task, s.x)))))).toBeLessThan(1e-12)
  })

  it('queries as many points as shots by default and is reproducible', () => {
    const draw = fewShotTasks(sineTasks(), { shots: 3 })
    expect(draw(key(2)).query.x.shape).toEqual([3, 1])
    expect(toFlat(draw(key(2)).support.x)).toEqual(toFlat(draw(key(2)).support.x))
    expect(toFlat(draw(key(2)).support.x)).not.toEqual(toFlat(draw(key(3)).support.x))
  })
})
