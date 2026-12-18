import { describe, expect, it } from 'vitest'
import { key, randint } from '../random/index.ts'
import { type Env, make, runEpisode, unwrapped } from '../rl/index.ts'
import type { Scene, SceneNode } from '../scene/index.ts'
import { toFlat } from '../tensor/index.ts'
import { toScene } from '../worlds/index.ts'
import { blockingMaze, shortcutMaze } from './changing-maze.ts'
import { cartPole } from './classic-control.ts'
import { type GridEnv, isGridEnv } from './grid-env.ts'
import {
  cliffWalking,
  cliffWalkingSlippery,
  fourRooms,
  frozenLake,
  frozenLake8x8,
  gridWorld,
  keyMaze,
  makeFrozenLake,
  windyGridWorld,
} from './gridworlds.ts'
import { keyDoor, proceduralMaze } from './procedural.ts'
import { taxi } from './toy-text.ts'

const GRIDS = [
  frozenLake,
  frozenLake8x8,
  cliffWalking,
  cliffWalkingSlippery,
  gridWorld,
  windyGridWorld,
  keyMaze,
  fourRooms,
  blockingMaze,
  shortcutMaze,
  proceduralMaze,
  keyDoor,
]

/** A uniformly random move, the same for the same key. */
const anywhere =
  (actions: number) =>
  (_observation: unknown, k: Parameters<typeof randint>[0]): number =>
    toFlat(randint(k, [], 0, actions))[0] ?? 0

const agentOf = (s: Scene): SceneNode | undefined => s.children.find((n) => n.id === 'agent')

describe('grid environments', () => {
  it('expose the world their picture shows and the cell the agent stands in, along whole episodes', () => {
    for (const definition of GRIDS) {
      const env = definition.create() as Env<unknown, unknown, number>
      if (!isGridEnv(env)) throw new Error(`${definition.id} does not expose its world`)
      const space = env.actionSpace as { readonly n: number }
      const episode = runEpisode(env, anywhere(space.n), key(1), { maxSteps: 60, frames: true })
      expect(episode.frames?.length, definition.id).toBe(episode.states.length)
      for (const [t, state] of episode.states.entries()) {
        const frame = episode.frames?.[t] as Scene
        const world = env.worldOf(state)
        const cell = (32 * frame.width) / toScene(world).width
        const laid = toScene(world, { agent: env.cellOf(state), cell })
        expect(agentOf(frame), `${definition.id} step ${t}`).toEqual(agentOf(laid))
        expect(agentOf(frame), definition.id).toBeDefined()
      }
    }
  })

  it('put the taxi in the cell it says', () => {
    const env = taxi.create() as GridEnv<number, number>
    expect(isGridEnv(env)).toBe(true)
    for (const s of [0, 137, 328, 499]) {
      const cell = env.cellOf(s)
      const car = env.render(s).children.find((n) => n.id === 'taxi') as { readonly x: number; readonly y: number }
      expect([car.x, car.y], String(s)).toEqual([(cell % 5) * 80 + 15, Math.floor(cell / 5) * 80 + 30])
    }
    expect(env.worldOf(0).n).toBe(25)
  })

  it('are told from the others, and are found under a time limit by unwrapping', () => {
    expect(isGridEnv(cartPole.create())).toBe(false)
    expect(isGridEnv(make(frozenLake))).toBe(false)
    expect(isGridEnv(unwrapped(make(frozenLake)))).toBe(true)
  })

  it('lay a policy over the lake', () => {
    const env = makeFrozenLake({ isSlippery: false })
    if (!isGridEnv(env)) throw new Error('no world')
    const episode = runEpisode(env, () => 2, key(0), { maxSteps: 3 })
    const path = episode.states.map((s) => env.cellOf(s))
    expect(path).toEqual([0, 1, 2, 3])
    expect(toScene(env.worldOf(0), { path }).children.map((n) => n.id)).toContain('path')
  })
})
