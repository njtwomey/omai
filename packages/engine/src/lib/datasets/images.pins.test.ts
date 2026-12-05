import { describe, expect, it } from 'vitest'
import { bitExact, bitsPin, hashOf } from '../../testing/pins.ts'
import { type Generated, generate, type ImageData } from '../data/index.ts'
import { key } from '../random/index.ts'
import { captionedShapes, geometricScenes, shapes } from './index.ts'

// The three image generators fill their shapes over the shapes' bounding boxes (and the scenes write their edge map in the pass
// that writes the pixels). None of it may move a pixel: each case is the hash, bit for bit, of the images, masks, labels, boxes,
// clean images, edge maps, corners and captions a generator gives for a fixed key, taken from the generators that tested every
// pixel against every shape before the change.

/** The hashes of what a generation holds. */
function pinOf(generated: Generated<ImageData>): Record<string, string> {
  const { data, truth } = generated
  const latents = truth.latents as Record<string, unknown> | undefined
  const out: Record<string, string> = { images: bitsPin([data.images]) }
  if (data.masks !== undefined) out['masks'] = bitsPin([data.masks])
  if (data.labels !== undefined) out['labels'] = bitsPin([data.labels])
  if (data.boxes !== undefined) out['boxes'] = bitsPin(data.boxes)
  if (data.boxLabels !== undefined) out['boxLabels'] = bitsPin(data.boxLabels)
  if (latents?.['clean'] !== undefined) out['clean'] = bitsPin([latents['clean'] as never])
  if (latents?.['edges'] !== undefined) out['edges'] = bitsPin([latents['edges'] as never])
  if (latents?.['corners'] !== undefined) out['corners'] = hashOf(JSON.stringify(latents['corners']))
  if (truth.extra !== undefined) out['extra'] = hashOf(JSON.stringify(truth.extra))
  return out
}

const EXPECTED: Record<string, Record<string, Record<string, string>>> = {
  geometricScenes: {
    defaults: {
      images: '3e68c92c16782434',
      masks: 'f38ca10a6f0b127c',
      clean: 'dede554048e59cee',
      edges: '604efb3f59747bf1',
      corners: 'f281fc0f9085c1a7',
    },
    rectangles: {
      images: '7d5e40328862e73a',
      masks: 'b5b431a3a5ef3c67',
      clean: '7d5e40328862e73a',
      edges: '4687973c16a8fca6',
      corners: '57d1ac99d859d573',
    },
    triangles: {
      images: 'e46ac7301938ac98',
      masks: '2f75570535463d57',
      clean: 'b241da8689599e64',
      edges: '1b97d3e6edf7123c',
      corners: 'b0f6f5f2b6a29a64',
    },
    mixedLarge: {
      images: 'dd2a2b21defc79b7',
      masks: 'f3a46837865ca5ab',
      clean: '85956b6e08944f1a',
      edges: '53b51537a95fa35d',
      corners: 'fc9bd4a00b505f2e',
    },
  },
  shapes: {
    defaults: {
      images: 'aeeda39140409675',
      masks: '70e5c7506a585010',
      labels: '3edc7840600850d0',
      boxes: '76f61524b36ab464',
      boxLabels: '450463033ed30699',
      clean: '1c0b86859c65b0e7',
    },
    several: {
      images: 'bd272184990f451e',
      masks: 'c93772fd9f2e9427',
      boxes: 'c59eb22be1353487',
      boxLabels: '52f521a75a7fa907',
      clean: 'bd272184990f451e',
    },
    small: {
      images: 'ef3f182bf2aa3b3b',
      masks: '5e029f81997ad2e7',
      boxes: 'f8024b8a84009fd6',
      boxLabels: '432c815cbde15d52',
      clean: '7152940d620ae19f',
    },
    large: {
      images: '6f7aad769cebca64',
      masks: 'aa1c3ae397a64a61',
      boxes: '8f41b13b241dd991',
      boxLabels: '0ab22db5490d7ae3',
      clean: 'c7d129e75dae144f',
    },
  },
  captionedShapes: {
    defaults: {
      images: 'e5d0f8df0aaf674d',
      boxes: 'a694f7780f9d720c',
      boxLabels: 'b4cdf2ebe2308aed',
      extra: '60a11f00f99247be',
    },
    four: {
      images: 'bfe579f1bbf11115',
      boxes: 'd10f6668d2273f0a',
      boxLabels: 'eb7c65dc198dfe10',
      extra: '2705416346515c57',
    },
    odd: {
      images: '798169844008ac78',
      boxes: '0c272f8ae55e26b4',
      boxLabels: '8c0e925cc0e34202',
      extra: 'ba26ab782b7b5c6c',
    },
  },
}

const CASES: Record<string, Record<string, () => Generated<ImageData>>> = {
  geometricScenes: {
    defaults: () => generate(geometricScenes, { knobs: { n: 8 }, key: key(1) }),
    rectangles: () =>
      generate(geometricScenes, {
        knobs: { n: 6, size: 33, polygons: 5, kinds: 'rectangles', noise: 0 },
        key: key(2),
      }),
    triangles: () =>
      generate(geometricScenes, {
        knobs: { n: 6, size: 17, polygons: 8, kinds: 'triangles', noise: 0.3 },
        key: key(3),
      }),
    mixedLarge: () => generate(geometricScenes, { knobs: { n: 5, size: 130, polygons: 4 }, key: key(4) }),
  },
  shapes: {
    defaults: () => generate(shapes, { knobs: { n: 10 }, key: key(5) }),
    several: () => generate(shapes, { knobs: { n: 8, size: 40, perImage: 4, noise: 0 }, key: key(6) }),
    small: () => generate(shapes, { knobs: { n: 12, size: 8, perImage: 2, noise: 0.2 }, key: key(7) }),
    large: () => generate(shapes, { knobs: { n: 4, size: 97, perImage: 3 }, key: key(8) }),
  },
  captionedShapes: {
    defaults: () => generate(captionedShapes, { knobs: { n: 10 }, key: key(9) }),
    four: () => generate(captionedShapes, { knobs: { n: 8, size: 48, maxObjects: 4, noise: 0 }, key: key(10) }),
    odd: () => generate(captionedShapes, { knobs: { n: 6, size: 17, maxObjects: 3, noise: 0.3 }, key: key(11) }),
  },
}

describe.skipIf(!bitExact)('the image generators are unchanged, bit for bit', () => {
  for (const [generator, cases] of Object.entries(CASES)) {
    for (const [name, run] of Object.entries(cases)) {
      it(`${generator}: ${name}`, () => {
        expect(pinOf(run())).toEqual(EXPECTED[generator]?.[name])
      })
    }
  }
})
