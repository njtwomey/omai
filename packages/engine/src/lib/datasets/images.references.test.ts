// The image generators against what they promise. Their truth says what is in each image, so each image is drawn again here the slow way
// (every pixel tested against every object) and compared: the captioned scenes against their listed objects, the scenes of rectangles and
// triangles against the corners they report and the even-odd test of the polygon, the circles against the boxes they report. For every
// generator the clean images, region maps, edge maps, masks, boxes, captions and questions must agree with each other and with the
// pixels, and the images with no noise must be the clean ones.
import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { key } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { coverage, polygon } from './_raster.ts'
import { captionedShapes, geometricScenes, shapes } from './index.ts'

const flat = (t: unknown): number[] => Array.from(toFlat(t as never))

describe('shapes', () => {
  const run = (knobs: Record<string, number>, seed: number) => {
    const { data, truth } = generate(shapes, { knobs, key: key(seed) })
    const [n, s] = data.images.shape as [number, number]
    return {
      n,
      s,
      images: flat(data.images),
      clean: flat((truth.latents as { clean: unknown }).clean),
      masks: flat(data.masks),
      boxes: (data.boxes ?? []).map((b) => flat(b)),
      boxLabels: (data.boxLabels ?? []).map((b) => flat(b)),
      labels: data.labels === undefined ? undefined : flat(data.labels),
      shape: data.images.shape,
    }
  }
  const CASES: Record<string, [Record<string, number>, number]> = {
    defaults: [{ n: 10 }, 5],
    several: [{ n: 8, size: 40, perImage: 4, noise: 0 }, 6],
    small: [{ n: 12, size: 8, perImage: 2, noise: 0.2 }, 7],
    large: [{ n: 4, size: 97, perImage: 3 }, 8],
    single: [{ n: 30, size: 40, perImage: 1, noise: 0 }, 12],
  }

  it.each(Object.entries(CASES))(
    '%s: shapes of everything, the labels, the boxes and the clean image',
    (_name, [knobs, seed]) => {
      const r = run(knobs, seed)
      const per = knobs['perImage'] ?? 1
      const s = knobs['size'] ?? 28
      expect(r.shape).toEqual([knobs['n'], s, s, 1])
      expect(r.masks.length).toBe(r.n * s * s)
      expect(r.boxes.length).toBe(r.n)
      for (const b of r.boxes) expect(b.length).toBe(per * 4)
      for (const b of r.boxLabels) {
        expect(b.length).toBe(per)
        for (const c of b) expect([0, 1, 2]).toContain(c)
      }
      for (const v of r.masks) expect([0, 1, 2, 3]).toContain(v)
      for (const v of [...r.images, ...r.clean]) {
        expect(v).toBeGreaterThanOrEqual(0)
        expect(v).toBeLessThanOrEqual(1)
      }
      // One shape per image: the label is the class of its box; several: no single label.
      if (per === 1) expect(r.labels).toEqual(r.boxLabels.map((b) => b[0]))
      else expect(r.labels).toBeUndefined()
      // Every box has positive size, and a pixel can be coloured only where one of the 2 x 2 samples is inside a box of its image.
      for (let i = 0; i < r.n; i++)
        for (let y = 0; y < s; y++)
          for (let x = 0; x < s; x++) {
            const c = r.clean[(i * s + y) * s + x] as number
            const inABox = (r.boxes[i] as number[]).some((_, q) => {
              if (q % 4 !== 0) return false
              const b = (r.boxes[i] as number[]).slice(q, q + 4) as [number, number, number, number]
              return x + 0.75 >= b[0] && x + 0.25 <= b[2] && y + 0.75 >= b[1] && y + 0.25 <= b[3]
            })
            if (c > 0) expect(inABox, `image ${i} pixel ${x},${y}`).toBe(true)
            // Coverage comes in quarters, times a brightness of 0.6 to 1.
            const m = r.masks[(i * s + y) * s + x] as number
            if (m > 0) expect(c).toBeGreaterThanOrEqual(0.5 * 0.6 - 1e-12)
          }
      // No noise: the images are the clean ones, bit for bit.
      if (knobs['noise'] === 0) expect(r.images).toEqual(r.clean)
    },
  )

  it('a single circle is the pixels whose 2 x 2 samples lie in the disc of its box, a mask where half are, and a square or triangle fills its box', () => {
    const r = run(CASES['single']?.[0] as Record<string, number>, 12)
    const s = r.s
    const seen = new Set<number>()
    for (let i = 0; i < r.n; i++) {
      const [x0, y0, x1, y1] = r.boxes[i] as [number, number, number, number]
      const cls = (r.boxLabels[i] as number[])[0] as number
      seen.add(cls)
      const clean = r.clean.slice(i * s * s, (i + 1) * s * s)
      const mask = r.masks.slice(i * s * s, (i + 1) * s * s)
      if (cls === 0) {
        const cx = (x0 + x1) / 2
        const cy = (y0 + y1) / 2
        const rad = (x1 - x0) / 2
        const disc = {
          inside: (x: number, y: number) => (x - cx) ** 2 + (y - cy) ** 2 <= rad * rad,
          box: [x0, y0, x1, y1] as const,
        }
        for (let y = 0; y < s; y++)
          for (let x = 0; x < s; x++) {
            const cov = coverage(disc, x, y)
            expect(clean[y * s + x], `circle ${i} at ${x},${y}`).toBe(cov)
            expect(mask[y * s + x]).toBe(cov >= 0.5 ? 1 : 0)
          }
      } else {
        // One shape with brightness 1: a pixel is in the mask exactly when at least half its samples are in the shape.
        const w = x1 - x0
        const h = y1 - y0
        let area = 0
        for (let q = 0; q < s * s; q++) {
          expect((clean[q] as number) * 4).toBeCloseTo(Math.round((clean[q] as number) * 4), 12)
          expect(mask[q]).toBe((clean[q] as number) >= 0.5 ? cls + 1 : 0)
          if (mask[q] !== 0) area++
        }
        // A square of circumradius r fills between a half and all of its bounding box; an equilateral triangle between 0.43 and 0.58 of it.
        const [lo, hi] = cls === 1 ? [0.5, 1] : [0.43, 0.58]
        expect(area).toBeGreaterThanOrEqual(lo * w * h - 2 * (w + h))
        expect(area).toBeLessThanOrEqual(hi * w * h + 2 * (w + h))
      }
    }
    expect([...seen].sort()).toEqual([0, 1, 2])
  })

  it('the same key gives the same images, another key other ones, and the clean image of the first scenes does not depend on how many are drawn', () => {
    const a = run({ n: 6, size: 24, noise: 0 }, 21)
    expect(run({ n: 6, size: 24, noise: 0 }, 21).images).toEqual(a.images)
    expect(run({ n: 6, size: 24, noise: 0 }, 22).images).not.toEqual(a.images)
    expect(run({ n: 3, size: 24, noise: 0 }, 21).clean).toEqual(a.clean.slice(0, 3 * 24 * 24))
  })
})

describe('geometricScenes', () => {
  const run = (knobs: Record<string, number | string>, seed: number) => {
    const { data, truth } = generate(geometricScenes, { knobs, key: key(seed) })
    const latents = truth.latents as { edges: unknown; corners: number[][][]; clean: unknown }
    const [n, s] = data.images.shape as [number, number]
    return {
      n,
      s,
      images: flat(data.images),
      regions: flat(data.masks),
      edges: flat(latents.edges),
      clean: flat(latents.clean),
      corners: latents.corners,
    }
  }
  const CASES: Record<string, [Record<string, number | string>, number]> = {
    defaults: [{ n: 8 }, 1],
    rectangles: [{ n: 6, size: 33, polygons: 5, kinds: 'rectangles', noise: 0 }, 2],
    triangles: [{ n: 6, size: 17, polygons: 8, kinds: 'triangles', noise: 0.3 }, 3],
    mixedLarge: [{ n: 5, size: 130, polygons: 4 }, 4],
  }

  it.each(Object.entries(CASES))(
    '%s: grey levels follow the regions, edges are where a 4-neighbour is another region, corners are inside',
    (_name, [knobs, seed]) => {
      const r = run(knobs, seed)
      const s = r.s
      const np = (knobs['polygons'] as number | undefined) ?? 3
      for (let i = 0; i < r.n; i++) {
        for (let y = 0; y < s; y++)
          for (let x = 0; x < s; x++) {
            const at = (i * s + y) * s + x
            const region = r.regions[at] as number
            expect(region).toBeGreaterThanOrEqual(0)
            expect(region).toBeLessThanOrEqual(np)
            // The background is 0.1; polygon p (1 .. np) has the level 0.25 + 0.75 p / np.
            expect(r.clean[at], `clean ${i} ${x},${y}`).toBeCloseTo(
              region === 0 ? 0.1 : 0.25 + (0.75 * region) / np,
              12,
            )
            const at4 = (yy: number, xx: number): number => r.regions[(i * s + yy) * s + xx] as number
            const differs =
              (x > 0 && at4(y, x - 1) !== region) ||
              (x + 1 < s && at4(y, x + 1) !== region) ||
              (y > 0 && at4(y - 1, x) !== region) ||
              (y + 1 < s && at4(y + 1, x) !== region)
            expect(r.edges[at], `edge ${i} ${x},${y}`).toBe(differs ? 1 : 0)
          }
        for (const [x = 0, y = 0] of r.corners[i] as number[][]) {
          // Corners sit on pixel centres inside the image.
          expect(x - Math.floor(x)).toBe(0.5)
          expect(y - Math.floor(y)).toBe(0.5)
          expect(x).toBeGreaterThan(0)
          expect(x).toBeLessThan(s)
          expect(y).toBeGreaterThan(0)
          expect(y).toBeLessThan(s)
        }
      }
      if (knobs['noise'] === 0) expect(r.images).toEqual(r.clean)
      for (const v of r.images) {
        expect(v).toBeGreaterThanOrEqual(0)
        expect(v).toBeLessThanOrEqual(1)
      }
    },
  )

  it('a lone rectangle is the pixels from its first to its last corner, and a lone triangle the pixels its even-odd test accepts', () => {
    const rects = run({ n: 16, size: 40, polygons: 1, kinds: 'rectangles', noise: 0 }, 31)
    let whole = 0
    for (let i = 0; i < rects.n; i++) {
      const corners = rects.corners[i] as number[][]
      if (corners.length !== 4) continue
      whole++
      const xs = corners.map((c) => c[0] as number)
      const ys = corners.map((c) => c[1] as number)
      const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
      for (let y = 0; y < 40; y++)
        for (let x = 0; x < 40; x++) {
          // Pixel centres on the corner coordinates: the first row and column belong to the rectangle, the last do not.
          const inside = x + 0.5 >= x0 && x + 0.5 < x1 && y + 0.5 >= y0 && y + 0.5 < y1
          expect(rects.regions[(i * 40 + y) * 40 + x], `rectangle ${i} at ${x},${y}`).toBe(inside ? 1 : 0)
        }
    }
    expect(whole).toBeGreaterThan(8)
    const tris = run({ n: 16, size: 40, polygons: 1, kinds: 'triangles', noise: 0 }, 32)
    let all = 0
    for (let i = 0; i < tris.n; i++) {
      const corners = tris.corners[i] as [number, number][]
      if (corners.length !== 3) continue
      all++
      const test = polygon(corners)
      for (let y = 0; y < 40; y++)
        for (let x = 0; x < 40; x++)
          expect(tris.regions[(i * 40 + y) * 40 + x], `triangle ${i} at ${x},${y}`).toBe(
            test.inside(x + 0.5, y + 0.5) ? 1 : 0,
          )
    }
    expect(all).toBeGreaterThan(12)
  })

  it('the same key gives the same scenes, and the first scenes do not depend on how many are drawn', () => {
    const a = run({ n: 4, size: 32, noise: 0 }, 41)
    expect(run({ n: 4, size: 32, noise: 0 }, 41).regions).toEqual(a.regions)
    expect(run({ n: 2, size: 32, noise: 0 }, 41).regions).toEqual(a.regions.slice(0, 2 * 32 * 32))
    expect(run({ n: 4, size: 32, noise: 0 }, 42).regions).not.toEqual(a.regions)
  })
})

describe('captionedShapes', () => {
  type Obj = { shape: 'circle' | 'square' | 'triangle'; colour: 'red' | 'green' | 'blue' | 'yellow'; cell: number }
  const RGB = { red: [1, 0.1, 0.1], green: [0.1, 0.8, 0.2], blue: [0.15, 0.25, 1], yellow: [1, 0.9, 0.1] } as const
  const CELLS = ['top left', 'top right', 'bottom left', 'bottom right']
  /** Is the point (dx, dy) from the centre in the shape of radius r: a disc, a square of half-side 0.85 r, an upward triangle. */
  function inside(shape: Obj['shape'], dx: number, dy: number, r: number): boolean {
    if (shape === 'circle') return dx * dx + dy * dy <= r * r
    if (shape === 'square') return Math.abs(dx) <= 0.85 * r && Math.abs(dy) <= 0.85 * r
    return dy >= -r && dy <= r && Math.abs(dx) <= ((dy + r) / (2 * r)) * r
  }
  const run = (knobs: Record<string, number>, seed: number) => {
    const { data, truth } = generate(captionedShapes, { knobs, key: key(seed) })
    const extra = truth.extra as {
      scenes: Obj[][]
      captions: string[]
      questions: { question: string; answer: string }[][]
      vocabulary: string[]
    }
    return { data, extra, pixels: flat(data.images), s: data.images.shape[1] as number }
  }
  const CASES: Record<string, [Record<string, number>, number]> = {
    defaults: [{ n: 10 }, 9],
    four: [{ n: 8, size: 48, maxObjects: 4, noise: 0 }, 10],
    odd: [{ n: 6, size: 17, maxObjects: 3, noise: 0.3 }, 11],
    clean: [{ n: 24, size: 32, maxObjects: 4, noise: 0 }, 13],
  }

  it.each(Object.entries(CASES))(
    '%s: every pixel is the colour of the last object whose shape holds it, or the background',
    (_name, [knobs, seed]) => {
      const { extra, pixels, s } = run(knobs, seed)
      const noise = knobs['noise'] ?? 0.02
      const half = s / 2
      const r = 0.3 * s
      for (const [i, objects] of extra.scenes.entries())
        for (let y = 0; y < s; y++)
          for (let x = 0; x < s; x++) {
            let colour: readonly number[] = [0.05, 0.05, 0.05]
            for (const o of objects) {
              const cx = (o.cell % 2) * half + half / 2
              const cy = Math.floor(o.cell / 2) * half + half / 2
              if (inside(o.shape, x + 0.5 - cx, y + 0.5 - cy, r)) colour = RGB[o.colour]
            }
            for (let c = 0; c < 3; c++) {
              const got = pixels[((i * s + y) * s + x) * 3 + c] as number
              const want = colour[c] as number
              // The noise is uniform with standard deviation 'noise', half-width 1.73 noise, then clipped to [0, 1].
              if (noise === 0) expect(got, `scene ${i} ${x},${y}`).toBe(want)
              else expect(Math.abs(got - Math.min(1, Math.max(0, want)))).toBeLessThanOrEqual(1.73 * noise + 1e-9)
            }
          }
    },
  )

  it.each(Object.entries(CASES))(
    '%s: captions, questions, boxes and vocabulary follow from the listed objects',
    (_name, [knobs, seed]) => {
      const { data, extra } = run(knobs, seed)
      const most = knobs['maxObjects'] ?? 2
      const s = knobs['size'] ?? 32
      const words = new Set(extra.vocabulary)
      expect(extra.vocabulary).toEqual([...words].sort())
      for (const [i, objects] of extra.scenes.entries()) {
        expect(objects.length).toBeGreaterThanOrEqual(1)
        expect(objects.length).toBeLessThanOrEqual(most)
        expect(new Set(objects.map((o) => o.cell)).size).toBe(objects.length)
        // The caption lists the objects by cell: "a red circle at top left, a blue square at top right and a green triangle at bottom left".
        const ordered = [...objects]
          .sort((a, b) => a.cell - b.cell)
          .map((o) => `a ${o.colour} ${o.shape} at ${CELLS[o.cell]}`)
        const caption =
          ordered.length === 1
            ? (ordered[0] as string)
            : `${ordered.slice(0, -1).join(', ')} and ${ordered[ordered.length - 1]}`
        expect(extra.captions[i]).toBe(caption)
        for (const w of caption.replaceAll(',', '').split(' ')) expect(words.has(w), w).toBe(true)
        // Questions: how many shapes, the colour of a shape that occurs once, what is in each cell, a present and an absent pair.
        const qa = new Map((extra.questions[i] ?? []).map((q) => [q.question, q.answer]))
        expect(qa.get('how many shapes are there')).toBe(String(objects.length))
        for (const [cell, name] of CELLS.entries()) {
          const o = objects.find((x) => x.cell === cell)
          expect(qa.get(`what is at ${name}`)).toBe(o === undefined ? 'nothing' : `${o.colour} ${o.shape}`)
        }
        for (const shape of ['circle', 'square', 'triangle'] as const) {
          const of = objects.filter((o) => o.shape === shape)
          expect(qa.get(`what colour is the ${shape}`)).toBe(of.length === 1 ? of[0]?.colour : undefined)
        }
        const first = objects[0] as Obj
        expect(qa.get(`is there a ${first.colour} ${first.shape}`)).toBe('yes')
        for (const [q, a] of qa)
          if (a === 'no') expect(objects.some((o) => q === `is there a ${o.colour} ${o.shape}`)).toBe(false)
        // The box of an object is its cell's square of side 0.6 s about the cell's centre, clipped to the image.
        const boxes = flat((data.boxes as readonly unknown[])[i])
        const labels = flat((data.boxLabels as readonly unknown[])[i])
        for (const [j, o] of objects.entries()) {
          const cx = (o.cell % 2) * (s / 2) + s / 4
          const cy = Math.floor(o.cell / 2) * (s / 2) + s / 4
          const r = 0.3 * s
          expect(boxes.slice(4 * j, 4 * j + 4)).toEqual([
            Math.max(0, cx - r),
            Math.max(0, cy - r),
            Math.min(s, cx + r),
            Math.min(s, cy + r),
          ])
          expect(labels[j]).toBe(['circle', 'square', 'triangle'].indexOf(o.shape))
        }
      }
    },
  )

  it('the same key gives the same scenes, and the first scenes do not depend on how many are drawn', () => {
    const a = run({ n: 4, size: 24, noise: 0 }, 51)
    expect(run({ n: 4, size: 24, noise: 0 }, 51).pixels).toEqual(a.pixels)
    expect(run({ n: 2, size: 24, noise: 0 }, 51).pixels).toEqual(a.pixels.slice(0, 2 * 24 * 24 * 3))
    expect(run({ n: 4, size: 24, noise: 0 }, 52).pixels).not.toEqual(a.pixels)
  })
})
