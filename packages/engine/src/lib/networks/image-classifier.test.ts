import { describe, expect, it } from 'vitest'
import { digits } from '../datasets/index.ts'
import { gradCam } from '../explain/index.ts'
import { key } from '../random/index.ts'
import { div, type Tensor, take, toArray, toFlat } from '../tensor/index.ts'
import { Log } from '../trace/index.ts'
import { imageClassifier, imageNetworkOf } from './image-classifier.ts'

/** The digits as rows of 64 pixels in [0, 1], every fifth row held out. */
function split(): { train: { x: Tensor; y: Tensor }; test: { x: Tensor; y: Tensor } } {
  const d = digits()
  const x = div(d.x, 16) as Tensor
  const y = d.y as Tensor
  const rows = toFlat(y).map((_, i) => i)
  const part = (keep: (i: number) => boolean): { x: Tensor; y: Tensor } => ({
    x: take(x, rows.filter(keep), 0) as Tensor,
    y: take(y, rows.filter(keep), 0) as Tensor,
  })
  return { train: part((i) => i % 5 !== 0), test: part((i) => i % 5 === 0) }
}

/** Sixteen rows of sixteen pixels, bright in the classes' half. */
const left = [1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0]
const right = left.map((v) => 1 - v)
const halves = { x: [left, right, left, right, left, right, left, right], y: [3, 7, 3, 7, 3, 7, 3, 7] }

describe('imageClassifier', () => {
  it('learns the digits with LeNet by name', () => {
    const { train, test } = split()
    const fitted = imageClassifier({
      network: { kind: 'lenet', activation: 'relu', pooling: 'max' },
      epochs: 8,
    }).fit(train, { key: key(0) })
    expect(fitted.score?.(test)).toBeGreaterThan(0.93)
    expect(fitted.classes).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
  })

  it('trains every network of the table and reports each layer of a query by name', () => {
    const layers: Readonly<Record<string, string>> = {
      lenet: 'conv1',
      vgg: 'conv1_2',
      resnet: 'layer1.0',
      vit: 'block1.self_attn.weights',
      gmlp: 'block1.sgu',
    }
    for (const [kind, layer] of Object.entries(layers)) {
      const est = imageClassifier({ network: { kind }, epochs: 3, batchSize: 4 }).withObservables({ predict: 'all' })
      const fitted = est.fit(halves, { key: key(1) })
      expect(fitted.classes).toEqual([3, 7])
      const { observed } = fitted.query(halves.x.slice(0, 2))
      const outputs = new Map(observed['query/layers'].map((l) => [l.layer, l.output]))
      expect(outputs.get(layer)?.shape[0]).toBe(2)
      expect(toArray(observed['query/score'])).toEqual(
        toArray(imageNetworkOf(est.hyper, fitted.params).forward(halves.x.slice(0, 2)) as Tensor),
      )
    }
  })

  it('steps as a session and puts each layer’s size, zeros and gradient on the tape when asked', () => {
    const s = imageClassifier({
      network: { kind: 'lenet', activation: 'relu' },
      epochs: 4,
      batchSize: 4,
    }).session(halves, {
      key: key(2),
      logs: { 'layers/norm': Log(), 'layers/zeros': Log(), 'layers/grad-norm': Log() },
    })
    s.advance({ steps: 3 })
    expect(s.t).toBe(3)
    const at = (path: 'layers/norm' | 'layers/zeros' | 'layers/grad-norm'): Record<string, number> =>
      s.probe(s.t, path) as Record<string, number>
    expect(Object.keys(at('layers/norm'))).toContain('conv2')
    expect(at('layers/zeros')['act1']).toBeGreaterThan(0)
    expect(at('layers/grad-norm')['fc1']).toBeGreaterThan(0)
    // Asked for in `logs`, they are on the tape as well.
    const paths = s.run().events.map((e) => ('name' in e ? e.name : 'kind' in e ? e.kind : e.type))
    expect(paths).toContain('layers/norm')
  })

  it('revives from its parameters', () => {
    const est = imageClassifier({ network: { kind: 'resnet', width: 4 }, epochs: 2, batchSize: 4 })
    const fitted = est.fit(halves, { key: key(3) })
    const again = est.revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(toArray(again.predictProba?.(halves.x) as Tensor)).toEqual(
      toArray(fitted.predictProba?.(halves.x) as Tensor),
    )
  })

  it('gives its network to the attribution methods by cutting it', () => {
    const est = imageClassifier({ epochs: 2, batchSize: 4 })
    const fitted = est.fit(halves, { key: key(4) })
    const { head, tail } = imageNetworkOf(est.hyper, fitted.params).split('act2')
    const [map] = gradCam(head, tail, [left], { target: 0 })
    expect(map?.length).toBe(2)
  })

  it('says what is wrong with rows that are not images', () => {
    expect(() =>
      imageClassifier().fit({
        x: [
          [1, 2, 3],
          [4, 5, 6],
        ],
        y: [0, 1],
      }),
    ).toThrow(/not a square image/)
    expect(() => imageClassifier().fit({ x: [[[1]], [[2]]] as never, y: [0, 1] })).toThrow(/reshape/)
  })
})
