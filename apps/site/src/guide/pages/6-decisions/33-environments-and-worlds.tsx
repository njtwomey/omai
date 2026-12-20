import { isGridEnv, makeFourRooms } from 'omai-engine/environments'
import { mdpFromEnv, valueIteration } from 'omai-engine/rl'
import type { Scene } from 'omai-engine/scene' // hide
import { arange, scatterAdd, toFlat } from 'omai-engine/tensor'
import { policyPath } from 'omai-engine/worlds'
import { worldView } from 'omai-render/gym'
import type { ColourMode } from 'omai-render/theme' // hide
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Environments and worlds',
  lede: 'Places for agents to act in: grid worlds, mazes, control tasks and games, with one interface.',
  body: [
    '`omai-engine/worlds` builds grid, hex and graph worlds with walls, terrain and items, generates mazes, caves and dungeons, and turns a world into a task with composable rules (rewards, slippery moves, wind, doors and keys). `omai-engine/environments` has the standard environments on the Gymnasium interface (`reset`, `step`, spaces): FrozenLake, CliffWalking, Taxi, four rooms, the classic control tasks (cart-pole, mountain car, pendulum), bandits and multi-agent games. An environment that knows its own model can be turned into a tabular MDP.',
    'Below, the four-rooms world becomes an MDP (discount 0.95), value iteration solves it, and the value of each cell and the greedy path from the top-left corner are drawn on the world.',
  ],
  reading: [
    'The shading is the value of each cell: highest next to the goal and falling with the number of steps to it. The path goes through the hallways between rooms, the only way across.',
  ],
  api: ['environments', 'worlds', 'rl'],
  examples: ['rl/qlearning'],
  next: [
    'Move the goal with `makeFourRooms({ goal: [2, 2] })`.',
    'Lower the discount to 0.5 and see the values fade within a room.',
    'Use `makeFrozenLake()`, which is slippery, and compare its policy.',
  ],
}

// region
export function scene(_mode: ColourMode): Scene {
  const env = makeFourRooms()
  // A grid environment knows its world and the cell of each state.
  if (!isGridEnv(env)) throw new Error('four rooms is played on a grid')
  const solution = valueIteration(mdpFromEnv(env, 0.95))
  const world = env.worldOf(0)
  // States are free cells; place each state's value and action on its cell.
  const cells = toFlat(arange(solution.V.length)).map((s) => env.cellOf(s))
  const values = scatterAdd([world.n], cells, solution.V, 0)
  const actions = scatterAdd([world.n], cells, solution.policy, 0)
  const path = policyPath(world, toFlat(actions), env.cellOf(0))
  return worldView(world, { cell: 26, values: toFlat(values), path })
}
// endregion
