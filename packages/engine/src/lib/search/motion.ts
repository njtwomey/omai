/**
 * Motion planning in continuous space: the problem contract (a box, a start, a goal and a collision test), planar maps
 * with rectangles, discs and polygons as obstacles for a disc robot, a table of named maps, the lattice that turns a
 * map into a graph for the grid searches (A*, Theta*, D* Lite, LRTA*), and the drawing of a map with a tree, a roadmap
 * or a path on it.
 */

import { OmaiError } from '../base/index.ts'
import { closestPointOnSegment, type Point2, pointInPolygon, segmentsTouch } from '../numerics/geometry/index.ts'
import { circle, line, path, polygon, rect, type Scene, type SceneNode, scene } from '../scene/index.ts'
import { type TensorLike, toMatrix } from '../tensor/index.ts'
import type { SearchProblem } from './problem.ts'

/**
 * A motion planning problem in a box of any dimension: get from `start` to `goal` moving in straight segments that stay
 * free. The sampling planners (RRT, RRT*, PRM) need nothing else.
 *
 * @concept motion-planning
 */
export interface MotionProblem {
  /** The lower corner of the box. */
  readonly lower: readonly number[]
  /** The upper corner of the box. */
  readonly upper: readonly number[]
  readonly start: readonly number[]
  readonly goal: readonly number[]
  /** Whether a configuration is free of collision. */
  free(point: readonly number[]): boolean
  /** Whether every point of the straight segment from `a` to `b` is free. */
  freeSegment(a: readonly number[], b: readonly number[]): boolean
}

/** An obstacle of a planar map: an axis-aligned rectangle (corner and sides), a disc, or a simple polygon. */
export type Obstacle =
  | {
      readonly kind: 'rectangle'
      readonly x: number
      readonly y: number
      readonly width: number
      readonly height: number
    }
  | { readonly kind: 'disc'; readonly x: number; readonly y: number; readonly radius: number }
  | { readonly kind: 'polygon'; readonly points: readonly (readonly [number, number])[] }

/** What a planar map is made of. */
export interface ObstacleMapSpec {
  readonly width: number
  readonly height: number
  readonly obstacles?: readonly Obstacle[]
  readonly start: readonly [number, number]
  readonly goal: readonly [number, number]
  /** The radius of the robot, a disc (default 0: a point). */
  readonly radius?: number
}

/** A planar map with obstacles, as a motion problem. Coordinates run right and down, as in a scene. */
export interface ObstacleMap extends MotionProblem {
  readonly width: number
  readonly height: number
  readonly obstacles: readonly Obstacle[]
  readonly radius: number
}

interface ObstacleShape {
  /** The bounding box, `[x0, y0, x1, y1]`. */
  readonly box: readonly [number, number, number, number]
  /** The distance from the segment ab to the obstacle, 0 when they meet. */
  distance(a: Point2, b: Point2): number
}

/** The distance between two segments: 0 when they meet, else the least distance from an end of one to the other. */
function segmentDistance(a: Point2, b: Point2, c: Point2, d: Point2): number {
  if (segmentsTouch(a, b, c, d)) return 0
  return Math.min(
    closestPointOnSegment(a, c, d).distance,
    closestPointOnSegment(b, c, d).distance,
    closestPointOnSegment(c, a, b).distance,
    closestPointOnSegment(d, a, b).distance,
  )
}

function polygonShape(points: readonly Point2[]): ObstacleShape {
  if (points.length < 3) throw new OmaiError('value', 'obstacleMap: a polygon needs at least three corners')
  const xs = points.map((p) => p[0])
  const ys = points.map((p) => p[1])
  const box = [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)] as const
  const inside = (p: Point2): boolean =>
    p[0] >= box[0] &&
    p[0] <= box[2] &&
    p[1] >= box[1] &&
    p[1] <= box[3] &&
    (pointInPolygon([p], points).data[0] ?? -1) >= 0
  return {
    box,
    distance: (a, b) => {
      if (inside(a) || inside(b)) return 0
      let best = Number.POSITIVE_INFINITY
      for (let i = 0; i < points.length && best > 0; i++) {
        best = Math.min(best, segmentDistance(a, b, points[i] as Point2, points[(i + 1) % points.length] as Point2))
      }
      return best
    },
  }
}

function shapeOf(o: Obstacle): ObstacleShape {
  if (o.kind === 'disc') {
    if (!(o.radius >= 0)) throw new OmaiError('value', `obstacleMap: a disc radius of ${o.radius}`)
    return {
      box: [o.x - o.radius, o.y - o.radius, o.x + o.radius, o.y + o.radius],
      distance: (a, b) => Math.max(0, closestPointOnSegment([o.x, o.y], a, b).distance - o.radius),
    }
  }
  if (o.kind === 'polygon') return polygonShape(o.points)
  if (!(o.width >= 0 && o.height >= 0)) {
    throw new OmaiError('value', `obstacleMap: a rectangle of ${o.width} by ${o.height}`)
  }
  return polygonShape([
    [o.x, o.y],
    [o.x + o.width, o.y],
    [o.x + o.width, o.y + o.height],
    [o.x, o.y + o.height],
  ])
}

const planar = (p: readonly number[]): Point2 => [p[0] ?? 0, p[1] ?? 0]

/**
 * A planar map with obstacles as a motion problem for a disc robot: a configuration is free when the disc is inside the
 * map and clear of every obstacle (touching is a collision), and a segment when the disc swept along it is.
 *
 * @param spec - The size, the obstacles, the start and goal, and the robot's radius.
 * @returns The map.
 * @throws OmaiError with code `value` for a map with no area, a bad obstacle, or a start or goal that is not free.
 * @concept motion-planning
 * @index structure Planar map with obstacles as a motion planning problem.
 * @example
 * ```ts
 * import { obstacleMap } from 'omai-engine/search'
 * const wall = { kind: 'rectangle', x: 4, y: 0, width: 2, height: 8 } as const
 * const map = obstacleMap({ width: 10, height: 10, obstacles: [wall], start: [1, 5], goal: [9, 5] })
 * ;[map.freeSegment([1, 5], [9, 5]), map.freeSegment([1, 9], [9, 9])] // => [false, true]
 * ```
 */
export function obstacleMap(spec: ObstacleMapSpec): ObstacleMap {
  const { width, height } = spec
  const radius = spec.radius ?? 0
  if (!(width > 0 && height > 0)) throw new OmaiError('value', `obstacleMap: a map of ${width} by ${height}`)
  if (!(radius >= 0)) throw new OmaiError('value', `obstacleMap: a robot radius of ${radius}`)
  const obstacles = spec.obstacles ?? []
  const shapes = obstacles.map(shapeOf)
  const inside = (p: Point2): boolean =>
    p[0] >= radius && p[0] <= width - radius && p[1] >= radius && p[1] <= height - radius
  const clear = (a: Point2, b: Point2): boolean => {
    const x0 = Math.min(a[0], b[0]) - radius
    const x1 = Math.max(a[0], b[0]) + radius
    const y0 = Math.min(a[1], b[1]) - radius
    const y1 = Math.max(a[1], b[1]) + radius
    return shapes.every(
      (s) => s.box[0] > x1 || s.box[2] < x0 || s.box[1] > y1 || s.box[3] < y0 || s.distance(a, b) > radius,
    )
  }
  const free = (point: readonly number[]): boolean => {
    const p = planar(point)
    return inside(p) && clear(p, p)
  }
  for (const [name, p] of [
    ['start', spec.start],
    ['goal', spec.goal],
  ] as const) {
    if (!free(p)) throw new OmaiError('value', `obstacleMap: the ${name} (${p[0]}, ${p[1]}) is not free`)
  }
  return {
    width,
    height,
    obstacles,
    radius,
    lower: [0, 0],
    upper: [width, height],
    start: spec.start,
    goal: spec.goal,
    free,
    freeSegment: (from, to) => {
      const a = planar(from)
      const b = planar(to)
      // The box is convex, so a segment whose ends are inside it stays inside.
      return inside(a) && inside(b) && clear(a, b)
    },
  }
}

const box = (x: number, y: number, width: number, height: number): Obstacle => ({
  kind: 'rectangle',
  x,
  y,
  width,
  height,
})

/** The names of the maps of {@link motionMaps}. */
export type MotionMapName = 'open' | 'gap' | 'passage' | 'trap' | 'clutter'

/**
 * Named planar maps of 100 by 100 for the planners: an empty one, a wall with a gap, a narrow passage (hard to sample),
 * a cup around the start that opens away from the goal (hard for anything greedy) and a field of boxes and discs.
 *
 * @concept motion-planning
 * @index table Named obstacle maps for motion planning.
 * @example
 * ```ts
 * import { motionMaps } from 'omai-engine/search'
 * Object.keys(motionMaps) // => ['open', 'gap', 'passage', 'trap', 'clutter']
 * motionMaps.gap().freeSegment([10, 50], [90, 50]) // => false
 * ```
 */
export const motionMaps: Readonly<Record<MotionMapName, () => ObstacleMap>> = {
  open: () => obstacleMap({ width: 100, height: 100, start: [10, 50], goal: [90, 50] }),
  gap: () =>
    obstacleMap({
      width: 100,
      height: 100,
      obstacles: [box(47, 0, 6, 70), box(47, 82, 6, 18)],
      start: [10, 50],
      goal: [90, 50],
    }),
  passage: () =>
    obstacleMap({
      width: 100,
      height: 100,
      obstacles: [box(40, 0, 20, 47), box(40, 53, 20, 47)],
      start: [10, 20],
      goal: [90, 80],
    }),
  trap: () =>
    obstacleMap({
      width: 100,
      height: 100,
      obstacles: [box(20, 26, 36, 4), box(20, 70, 36, 4), box(52, 30, 4, 40)],
      start: [36, 50],
      goal: [90, 50],
    }),
  clutter: () =>
    obstacleMap({
      width: 100,
      height: 100,
      obstacles: [
        box(20, 15, 12, 30),
        box(20, 60, 25, 10),
        box(45, 30, 8, 24),
        box(62, 62, 10, 28),
        box(68, 12, 20, 12),
        { kind: 'disc', x: 40, y: 85, radius: 8 },
        { kind: 'disc', x: 70, y: 45, radius: 10 },
        {
          kind: 'polygon',
          points: [
            [48, 6],
            [60, 4],
            [56, 20],
          ],
        },
      ],
      start: [6, 50],
      goal: [94, 50],
    }),
}

/**
 * The length of a path through points.
 *
 * @param points - The points in order.
 * @returns The sum of the straight distances (0 for fewer than two points).
 * @example
 * ```ts
 * import { routeLength } from 'omai-engine/search'
 * routeLength([[0, 0], [3, 4], [3, 6]]) // => 7
 * ```
 */
export function routeLength(points: TensorLike): number {
  const pointsRows = toMatrix(points, 'routeLength')
  let total = 0
  for (let i = 1; i < pointsRows.length; i++) total += pointDistance(pointsRows[i - 1] ?? [], pointsRows[i] ?? [])
  return total
}

/**
 * The Euclidean distance between two configurations.
 *
 * @param a - A configuration.
 * @param b - Another of the same dimension.
 * @returns The distance.
 * @example
 * ```ts
 * import { pointDistance } from 'omai-engine/search'
 * pointDistance([0, 0], [3, 4]) // => 5
 * ```
 */
export function pointDistance(a: readonly number[], b: readonly number[]): number {
  let sum = 0
  for (let i = 0; i < a.length; i++) {
    const d = (a[i] ?? 0) - (b[i] ?? 0)
    sum += d * d
  }
  return Math.sqrt(sum)
}

/**
 * A map as a graph on a square lattice of vertices, 8-connected: the problem the grid searches run on. It is a search
 * problem (A*), has lines of sight (Theta*), and has true and assumed edge costs (D* Lite, which discovers the
 * obstacles as it goes). States are vertex numbers, row by row.
 *
 * @concept motion-planning
 */
export interface MotionGrid extends SearchProblem<number, number> {
  readonly columns: number
  readonly rows: number
  readonly spacing: number
  /** The vertex nearest the map's start that is free, the problem's initial state too. */
  readonly start: number
  /** The vertex nearest the map's goal that is free. */
  readonly goal: number
  /** The coordinates of a vertex. */
  point(state: number): [number, number]
  /** Whether a vertex is free. */
  free(state: number): boolean
  /** The lattice vertices around a vertex, blocked or not (the shape of the graph a robot knows beforehand). */
  neighbours(state: number): readonly number[]
  /** The true cost of the edge between two neighbouring vertices: its length, or Infinity when it collides. */
  cost(a: number, b: number): number
  /** What is assumed of an edge before it is sensed: its length. */
  priorCost(a: number, b: number): number
  /** Whether the straight segment between two vertices is free, however far apart. */
  lineOfSight(a: number, b: number): boolean
  /** The straight-line distance between two vertices. */
  distance(a: number, b: number): number
}

/**
 * The lattice of a planar map: vertices every `spacing` units, joined to their eight neighbours by edges that are free
 * when the segment is, with the Euclidean distance to the goal as a consistent heuristic.
 *
 * @param map - The map.
 * @param options - The spacing of the vertices (default a fiftieth of the shorter side).
 * @returns The lattice as a search problem.
 * @throws OmaiError with code `value` for a spacing that is not positive or a lattice with no free vertex.
 * @concept motion-planning
 * @index function Lattice graph of an obstacle map, for A*, Theta*, D* Lite and LRTA*.
 * @example
 * ```ts
 * import { aStarSearch, motionGrid, motionMaps } from 'omai-engine/search'
 * const grid = motionGrid(motionMaps.open(), { spacing: 10 })
 * ;[grid.columns, aStarSearch(grid).cost] // => [11, 80]
 * ```
 */
export function motionGrid(map: ObstacleMap, options: { readonly spacing?: number } = {}): MotionGrid {
  const spacing = options.spacing ?? Math.min(map.width, map.height) / 50
  if (!(spacing > 0)) throw new OmaiError('value', `motionGrid: a spacing of ${spacing}`)
  const columns = Math.floor(map.width / spacing + 1e-9) + 1
  const rows = Math.floor(map.height / spacing + 1e-9) + 1
  const size = columns * rows
  const point = (s: number): [number, number] => [(s % columns) * spacing, Math.floor(s / columns) * spacing]
  // Whether each vertex asked about is free, found once.
  const known = new Map<number, boolean>()
  const open = (s: number): boolean => {
    let seen = known.get(s)
    if (seen === undefined) {
      seen = map.free(point(s))
      known.set(s, seen)
    }
    return seen
  }
  const nearest = (target: readonly number[]): number => {
    let best = -1
    let bestD = Number.POSITIVE_INFINITY
    for (let s = 0; s < size; s++) {
      const d = pointDistance(point(s), target)
      if (d < bestD && open(s)) {
        best = s
        bestD = d
      }
    }
    if (best < 0) throw new OmaiError('value', 'motionGrid: no vertex of the lattice is free')
    return best
  }
  const start = nearest(map.start)
  const goal = nearest(map.goal)
  const around = (s: number): number[] => {
    const c = s % columns
    const r = Math.floor(s / columns)
    const out: number[] = []
    for (let dr = -1; dr <= 1; dr++) {
      for (let dc = -1; dc <= 1; dc++) {
        const nc = c + dc
        const nr = r + dr
        if ((dr !== 0 || dc !== 0) && nc >= 0 && nc < columns && nr >= 0 && nr < rows) out.push(nr * columns + nc)
      }
    }
    return out
  }
  const distance = (a: number, b: number): number => pointDistance(point(a), point(b))
  // Edges do not move, so each is checked for collision once.
  const checked = new Map<number, boolean>()
  const lineOfSight = (a: number, b: number): boolean => {
    const id = a < b ? a * size + b : b * size + a
    let seen = checked.get(id)
    if (seen === undefined) {
      seen = map.freeSegment(point(a), point(b))
      checked.set(id, seen)
    }
    return seen
  }
  return {
    columns,
    rows,
    spacing,
    initial: start,
    start,
    goal,
    point,
    free: open,
    neighbours: around,
    actions: (s) => around(s).filter((t) => lineOfSight(s, t)),
    result: (_s, t) => t,
    isGoal: (s) => s === goal,
    stepCost: (s, _a, t) => distance(s, t),
    cost: (a, b) => (lineOfSight(a, b) ? distance(a, b) : Number.POSITIVE_INFINITY),
    priorCost: distance,
    heuristic: (s) => distance(s, goal),
    lineOfSight,
    distance,
    key: (s) => s,
    label: (s) => {
      const [x, y] = point(s)
      return `(${Number(x.toFixed(2))}, ${Number(y.toFixed(2))})`
    },
  }
}

/** What a sampling planner found. */
export interface MotionPlanResult {
  readonly status: 'solved' | 'failure'
  /** The configurations of the path, start to goal (empty when none was found). */
  readonly path: readonly (readonly number[])[]
  /** The length of the path (Infinity when none was found). */
  readonly cost: number
  /** Configurations drawn. */
  readonly samples: number
  /** Nodes of the tree or roadmap. */
  readonly nodes: number
  /** Samples that added nothing because of a collision. */
  readonly collisions: number
}

/** What to draw on a map besides its obstacles, start and goal. */
export interface MotionDrawing {
  /** A tree grown from the start: the parent of point `i` is `parents[i]`, -1 at the root. */
  readonly tree?: { readonly points: readonly (readonly number[])[]; readonly parents: readonly number[] }
  /** A roadmap: points and the pairs of them that are joined. */
  readonly roadmap?: {
    readonly points: readonly (readonly number[])[]
    readonly edges: readonly (readonly [number, number])[]
  }
  /** Points to mark, such as the states a search expanded. */
  readonly visited?: readonly (readonly number[])[]
  /** The path, or the best one so far. */
  readonly path?: readonly (readonly number[])[]
  /** The last configuration sampled. */
  readonly sample?: readonly number[]
  /** Where the robot is now. */
  readonly robot?: readonly number[]
}

/**
 * Draw a planar map: obstacles, then what a planner has so far (visited points, roadmap or tree edges, the path, the
 * last sample, the robot), with the start and the goal on top.
 *
 * @param map - The map.
 * @param drawing - What to draw on it.
 * @param options - Scene units per map unit (default 4) and a title.
 * @returns The scene.
 * @concept motion-planning
 * @index function Draw an obstacle map with a planner's tree, roadmap and path.
 * @example
 * ```ts
 * import { motionMaps, motionScene } from 'omai-engine/search'
 * const picture = motionScene(motionMaps.open(), { path: [[10, 50], [90, 50]] })
 * ;[picture.width, picture.height] // => [400, 400]
 * ```
 */
export function motionScene(
  map: ObstacleMap,
  drawing: MotionDrawing = {},
  options: { readonly scale?: number; readonly title?: string } = {},
): Scene {
  const k = options.scale ?? 4
  const at = (p: readonly number[]): [number, number] => [(p[0] ?? 0) * k, (p[1] ?? 0) * k]
  const solid = { fill: 'muted', stroke: 'fg', strokeWidth: 1 } as const
  const nodes: SceneNode[] = [rect(0, 0, map.width * k, map.height * k, { fill: 'surface', stroke: 'fg' })]
  for (const o of map.obstacles) {
    if (o.kind === 'rectangle') nodes.push(rect(o.x * k, o.y * k, o.width * k, o.height * k, solid))
    else if (o.kind === 'disc') nodes.push(circle(o.x * k, o.y * k, o.radius * k, solid))
    else nodes.push(polygon(o.points.map(at), solid))
  }
  for (const p of drawing.visited ?? []) nodes.push(circle(...at(p), 2, { fill: 'tab1', opacity: 0.5 }))
  const edge = (a: readonly number[], b: readonly number[]): SceneNode =>
    line(...at(a), ...at(b), { stroke: 'tab0', strokeWidth: 1, opacity: 0.7 })
  const { tree, roadmap } = drawing
  if (tree !== undefined) {
    tree.parents.forEach((parent, i) => {
      const from = tree.points[parent]
      const to = tree.points[i]
      if (from !== undefined && to !== undefined) nodes.push(edge(from, to))
    })
  }
  if (roadmap !== undefined) {
    for (const [i, j] of roadmap.edges) nodes.push(edge(roadmap.points[i] ?? [], roadmap.points[j] ?? []))
    for (const p of roadmap.points) nodes.push(circle(...at(p), 2, { fill: 'tab0' }))
  }
  if (drawing.path !== undefined && drawing.path.length > 1) {
    nodes.push(path(drawing.path.map(at), { stroke: 'tab3', strokeWidth: 3 }))
  }
  if (drawing.sample !== undefined) nodes.push(circle(...at(drawing.sample), 3, { fill: 'none', stroke: 'tab4' }))
  const mark = Math.max(4, map.radius * k)
  nodes.push(circle(...at(map.start), mark, { fill: 'tab2', stroke: 'fg' }))
  nodes.push(circle(...at(map.goal), mark, { fill: 'tab3', stroke: 'fg' }))
  if (drawing.robot !== undefined) nodes.push(circle(...at(drawing.robot), mark, { fill: 'tab4', stroke: 'fg' }))
  return scene(map.width * k, map.height * k, nodes, { title: options.title ?? 'Motion planning map' })
}
