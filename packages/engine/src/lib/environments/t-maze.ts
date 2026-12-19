/**
 * The T-maze (Bakker, 2002), a corridor that can only be crossed with a memory: a sign at the start says which arm of
 * the junction at the far end pays, every cell between looks the same, and the junction does not say it again. A policy
 * that sees only the current cell is right half the time; one that remembers the sign is always right.
 */

import { OmaiError } from '../base/index.ts'
import type { Env, EnvDefinition } from '../rl/index.ts'
import { tabularEnv } from '../rl/index.ts'
import { circle, rect, type SceneNode, scene, text } from '../scene/index.ts'
import { box, dict, int } from '../space/index.ts'
import { type TensorLike, toFlat, toVector, zeros } from '../tensor/index.ts'

/** Options of {@link makeTMaze}. */
export interface TMazeOptions {
  /** Cells from the start to the junction (default 4). */
  readonly length?: number
}

/** The actions of the T-maze, by number. */
const NORTH = 0
const EAST = 1
const SOUTH = 2
const WEST = 3

// What a cell shows: [sign says north, sign says south, corridor, junction], one of them 1.
const SEEN = { north: [1, 0, 0, 0], south: [0, 1, 0, 0], corridor: [0, 0, 1, 0], junction: [0, 0, 0, 1] } as const

/**
 * The moves of a T-maze that lead somewhere from the cell an observation shows, as 1s and 0s over (north, east, south,
 * west): east from the start, east and west in the corridor, north, south and west at the junction.
 *
 * @param observation - What the agent sees.
 * @returns The mask, what `maskablePpo` takes as `actionMask`.
 * @concept environments
 * @example
 * ```ts
 * import { tMazeActionMask } from 'omai-engine/environments'
 * tMazeActionMask([0, 0, 0, 1]) // => [1, 0, 1, 1]
 * ```
 */
export function tMazeActionMask(observation: TensorLike): number[] {
  const observationFlat = toVector(observation, 'tMazeActionMask')
  if (observationFlat[3] === 1) return [1, 0, 1, 1]
  return observationFlat[2] === 1 ? [0, 1, 0, 1] : [0, 1, 0, 0]
}

/**
 * The T-maze as an environment. The observation is what the cell shows (the sign at the start, else corridor or
 * junction) and `info.actionMask` the moves that lead somewhere. Turning into the arm the sign named pays 4 and the
 * other -0.1, either ending the episode; walking into a wall costs 0.1. The best return is 4, and the best a policy
 * without memory can average is 1.95.
 *
 * @param options - The length of the corridor.
 * @returns The environment; the state is the cell and the sign.
 * @throws OmaiError with code `value` for a length that is not a positive integer.
 * @concept environments
 * @example
 * ```ts
 * import { makeTMaze } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const env = makeTMaze({ length: 2 })
 * const start = env.reset(key(0))
 * const next = env.step(start.state, 1, key(1))
 * next.observation // => [0, 0, 1, 0]
 * ```
 */
export function makeTMaze(options: TMazeOptions = {}): Env<number, readonly number[], number> {
  const length = options.length ?? 4
  if (!(Number.isInteger(length) && length >= 1)) {
    throw new OmaiError('value', `tMaze: a corridor of length ${length} must be a positive integer`)
  }
  const cells = length + 1
  // Cells 0 .. length with the sign north, then the same with it south, then the two ends: the paid arm and the other.
  const won = 2 * cells
  const lost = won + 1
  const see = (s: number): readonly number[] => {
    if (s >= won) return SEEN.junction
    const at = s % cells
    if (at === length) return SEEN.junction
    if (at > 0) return SEEN.corridor
    return s < cells ? SEEN.north : SEEN.south
  }
  const initial = toFlat(zeros([lost + 1]))
  initial[0] = 0.5
  initial[cells] = 0.5
  const draw = (s: number): ReturnType<Env<number, readonly number[], number>['render']> => {
    const size = 40
    const at = s >= won ? length : s % cells
    const south = s >= won ? undefined : s >= cells
    const cell = (column: number, row: number, fill: 'surface' | 'muted'): SceneNode =>
      rect(10 + column * size, 10 + row * size, size, size, { fill, stroke: 'fg' })
    const nodes: SceneNode[] = []
    for (let i = 0; i <= length; i++) nodes.push(cell(i, 1, 'surface'))
    nodes.push(cell(length, 0, 'surface'), cell(length, 2, 'surface'))
    if (south !== undefined) {
      nodes.push(
        text(10 + size / 2, 10 + (south ? 2.5 : 0.5) * size, south ? 'S' : 'N', {
          anchor: 'middle',
          baseline: 'middle',
          size: 18,
        }),
      )
    }
    const centre = 10 + (at + 0.5) * size
    nodes.push(circle(centre, 10 + 1.5 * size, size / 3, { fill: s === won ? 'tab2' : s === lost ? 'tab3' : 'tab0' }))
    return scene(20 + cells * size, 20 + 3 * size, nodes, { title: 'T-maze' })
  }
  const env = tabularEnv({
    id: 'TMaze-v0',
    description: 'A corridor whose start shows which arm of the far junction pays.',
    nStates: lost + 1,
    nActions: 4,
    transitions: (s, a) => {
      const stay = (state: number, reward: number) => [{ probability: 1, state, reward, terminated: state >= won }]
      if (s >= won) return stay(s, 0)
      const at = s % cells
      if (a === EAST) return at < length ? stay(s + 1, 0) : stay(s, -0.1)
      if (a === WEST) return at > 0 ? stay(s - 1, 0) : stay(s, -0.1)
      if (at < length) return stay(s, -0.1)
      const right = a === (s < cells ? NORTH : SOUTH)
      return right ? stay(won, 4) : stay(lost, -0.1)
    },
    initial,
    info: (s) => ({ actionMask: tMazeActionMask(see(s)) }),
    render: draw,
    maxEpisodeSteps: 4 * length + 10,
    rewardThreshold: 3.9,
    stateLabel: 'the cell and the sign (the sign hidden after the start)',
    actionLabel: 'north (0), east (1), south (2), west (3)',
  })
  // The table's states are cells; the observation is what a cell shows. Nothing carries over between episodes.
  const { resetFrom: _resetFrom, ...table } = env
  return {
    ...table,
    observationSpace: box(0, 1, [4]),
    reset: (k) => {
      const r = env.reset(k)
      return { ...r, observation: see(r.state) }
    },
    step: (state, action, k) => {
      const r = env.step(state, action, k)
      return { ...r, observation: see(r.state) }
    },
    observe: see,
  }
}

/**
 * TMaze-v0: a corridor that only a policy with memory crosses well.
 *
 * @concept environments
 * @index structure T-maze: a partially observed corridor that needs memory.
 * @example
 * ```ts
 * import { tMaze } from 'omai-engine/environments'
 * tMaze.create({ length: 8 }).spec.maxEpisodeSteps // => 42
 * ```
 */
export const tMaze: EnvDefinition<number, readonly number[], number> = {
  id: 'TMaze-v0',
  description: 'A corridor whose start shows which arm of the far junction pays.',
  options: dict({ length: int(1, 100, { default: 4, description: 'cells from the start to the junction' }) }),
  create: (options) => makeTMaze(options as TMazeOptions),
}
