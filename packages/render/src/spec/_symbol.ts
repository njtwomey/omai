// Internal: a marker of its own, an SVG path (`path://M…`, as ECharts takes it), as polygons for the scene backend:
// the path read (move, line, horizontal, vertical, cubic and quadratic curves, smooth curves, close; absolute and
// relative; an arc as a line to its end), curves flattened, and the whole fitted to a marker's box keeping its aspect.

type Point = readonly [number, number]

const CURVE_STEPS = 8

/**
 * The polygons of an SVG path, in its own units: one per subpath, curves flattened to short segments.
 *
 * @param d - The path, with or without the `path://` prefix.
 * @returns The polygons.
 */
export function pathPolygons(d: string): Point[][] {
  const tokens = d.replace(/^path:\/\//, '').match(/[a-zA-Z]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?/g) ?? []
  const out: Point[][] = []
  let current: Point[] = []
  let x = 0
  let y = 0
  let start: Point = [0, 0]
  let control: Point | undefined
  let command = ''
  let i = 0
  const isCommand = (t: string | undefined): boolean => t !== undefined && /^[a-zA-Z]$/.test(t)
  const num = (): number => Number(tokens[i++] ?? Number.NaN)
  const end = (): void => {
    if (current.length > 1) out.push(current)
    current = []
  }
  const lineTo = (p: Point): void => {
    if (current.length === 0) current.push([x, y])
    current.push(p)
    x = p[0]
    y = p[1]
  }
  const cubic = (c1: Point, c2: Point, p: Point): void => {
    const p0: Point = [x, y]
    for (let k = 1; k <= CURVE_STEPS; k++) {
      const t = k / CURVE_STEPS
      const u = 1 - t
      const w = [u * u * u, 3 * u * u * t, 3 * u * t * t, t * t * t] as const
      lineTo([
        w[0] * p0[0] + w[1] * c1[0] + w[2] * c2[0] + w[3] * p[0],
        w[0] * p0[1] + w[1] * c1[1] + w[2] * c2[1] + w[3] * p[1],
      ])
    }
    control = c2
  }
  const quad = (c: Point, p: Point): void => {
    const p0: Point = [x, y]
    for (let k = 1; k <= CURVE_STEPS; k++) {
      const t = k / CURVE_STEPS
      const u = 1 - t
      lineTo([u * u * p0[0] + 2 * u * t * c[0] + t * t * p[0], u * u * p0[1] + 2 * u * t * c[1] + t * t * p[1]])
    }
    control = c
  }
  while (i < tokens.length) {
    if (isCommand(tokens[i])) command = tokens[i++] as string
    else if (command === '') break
    const rel = command === command.toLowerCase()
    const ox = rel ? x : 0
    const oy = rel ? y : 0
    const at = (): Point => {
      const px = num()
      return [px + ox, num() + oy]
    }
    switch (command.toUpperCase()) {
      case 'M': {
        end()
        const p = at()
        x = p[0]
        y = p[1]
        start = p
        current = [p]
        // Further pairs after a move are lines.
        command = rel ? 'l' : 'L'
        control = undefined
        break
      }
      case 'L':
        lineTo(at())
        control = undefined
        break
      case 'H':
        lineTo([num() + ox, y])
        control = undefined
        break
      case 'V':
        lineTo([x, num() + oy])
        control = undefined
        break
      case 'C': {
        const c1 = at()
        const c2 = at()
        cubic(c1, c2, at())
        break
      }
      case 'S': {
        const c1: Point = control === undefined ? [x, y] : [2 * x - control[0], 2 * y - control[1]]
        const c2 = at()
        cubic(c1, c2, at())
        break
      }
      case 'Q': {
        const c = at()
        quad(c, at())
        break
      }
      case 'T': {
        const c: Point = control === undefined ? [x, y] : [2 * x - control[0], 2 * y - control[1]]
        quad(c, at())
        break
      }
      case 'A': {
        // Radii, rotation and flags are read and the arc drawn as a line to its end.
        i += 5
        lineTo(at())
        control = undefined
        break
      }
      case 'Z':
        // A polygon is drawn closed: the way back to its start is not a point of its own.
        x = start[0]
        y = start[1]
        end()
        control = undefined
        break
      default:
        i++
    }
  }
  end()
  return out
}

/**
 * Polygons fitted to a square box of a side, centred on the origin, keeping their aspect (as ECharts fits a path symbol
 * with `symbolKeepAspect`).
 *
 * @param polygons - The polygons, in any units.
 * @param size - The side of the box in pixels.
 * @returns The polygons in pixels about the origin.
 */
export function fitPolygons(polygons: readonly (readonly Point[])[], size: number): Point[][] {
  let x0 = Number.POSITIVE_INFINITY
  let y0 = Number.POSITIVE_INFINITY
  let x1 = Number.NEGATIVE_INFINITY
  let y1 = Number.NEGATIVE_INFINITY
  for (const poly of polygons)
    for (const [px, py] of poly) {
      x0 = Math.min(x0, px)
      y0 = Math.min(y0, py)
      x1 = Math.max(x1, px)
      y1 = Math.max(y1, py)
    }
  const w = x1 - x0
  const h = y1 - y0
  if (!(w > 0 || h > 0)) return []
  const s = size / Math.max(w, h)
  const cx = (x0 + x1) / 2
  const cy = (y0 + y1) / 2
  return polygons.map((poly) => poly.map(([px, py]): Point => [(px - cx) * s, (py - cy) * s]))
}
