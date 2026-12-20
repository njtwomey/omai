/**
 * Example "Three ways out of a maze": a maze carved by the recursive backtracker, and three searches from its top left
 * corner to its bottom right: breadth-first search (no idea where the goal is), greedy best-first (only the distance
 * left) and A* (the distance walked plus the distance left). Each panel tints the cells the search reached, in the order
 * it reached them, and draws the path it found; the figure plays the searches side by side, cell by cell.
 */
import { gridProblem } from 'omai-engine/problems'
import { key } from 'omai-engine/random'
import { aStarSearch, breadthFirstSearch, greedyBestFirstSearch } from 'omai-engine/search'
import { generateMaze, type World } from 'omai-engine/worlds'
import { worldView } from 'omai-render/gym'
import type { ExampleModule, Outcome } from '../../_shared/contract.ts'
import { Figure, Panel } from '../../_shared/figure.tsx'

export const meta: ExampleModule['meta'] = {
  title: 'Three ways out of a maze',
  summary:
    'Breadth-first, greedy best-first and A* on one generated maze: the cells each search reached, in order, and the path it found.',
  readme: false,
  task: 'search',
  render: ['worlds/grid-worlds', 'worlds/maze-generation', 'animation/player'],
  alt: 'A maze searched three ways, breadth-first, greedy best-first and A*, with the cells each search reached tinted and its path drawn',
}

interface Search {
  readonly title: string
  /** The cells in the order the search generated them. */
  readonly reached: number[]
  readonly path: number[]
}
interface Result {
  readonly world: World
  readonly searches: readonly Search[]
}

const ROWS = 15
const COLS = 21
const CELL = 18

export function run(): Outcome<Result> {
  const world = generateMaze(key(3), { rows: ROWS, cols: COLS, algorithm: 'backtracker' })
  const problem = gridProblem(world)
  const searches = [
    { name: 'breadth-first', result: breadthFirstSearch(problem, { recordTree: true }) },
    { name: 'greedy best-first', result: greedyBestFirstSearch(problem, { recordTree: true }) },
    { name: 'A*', result: aStarSearch(problem, { recordTree: true }) },
  ].map(({ name, result }) => ({
    title: `${name}: ${new Set((result.tree ?? []).map((n) => n.state)).size} cells reached, a path of ${result.cost}`,
    reached: [...new Set((result.tree ?? []).map((n) => n.state))],
    path: [...result.path],
  }))
  const notes = searches.map((s) => s.title)
  return { result: { world, searches }, notes }
}

/** The frames of the replay: one per cell reached by the longest search. */
export function frames(result: Result): number {
  return Math.max(...result.searches.map((s) => s.reached.length))
}

export function View({ result, at, mode = 'light' }: { result: Result; at?: number; mode?: 'light' | 'dark' }) {
  const width = COLS * CELL + 8
  const height = ROWS * CELL + 8
  return (
    <Figure width={width * 3} height={height + 26} title={meta.alt} mode={mode}>
      {result.searches.map((s, i) => {
        const shown = at === undefined ? s.reached.length : Math.min(at, s.reached.length)
        const done = shown === s.reached.length
        return (
          <Panel
            key={s.title}
            x={i * width}
            width={width}
            height={height}
            title={s.title}
            still={worldView(result.world, {
              cell: CELL,
              explored: s.reached.slice(0, shown),
              ...(done ? { path: s.path } : { frontier: s.reached.slice(shown - 1, shown) }),
            })}
          />
        )
      })}
    </Figure>
  )
}
