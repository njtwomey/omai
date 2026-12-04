import { describe, expect, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../../testing/golden.ts'
import { checkPrimitive, grad, vmap } from '../../autodiff/index.ts'
import {
  add,
  type ComplexValue,
  item,
  mul,
  stack,
  sum,
  type Tensor,
  tensor,
  toFlat,
  type Value,
} from '../../tensor/index.ts'
import * as F from './index.ts'

const pair = (z: ComplexValue): Value => stack([z.re, z.im])

describe('Fourier transforms against numpy, scipy.fft and scipy.signal', () => {
  for (const c of loadFixture('numerics/fourier/fourier').cases) {
    it(c.name, () => {
      const t = c.inputs.map((v) => decode(v) as Tensor)
      const p = c.params
      const norm = p['norm'] as F.FftNorm
      const type = p['type'] as F.TrigType
      const z = (): ComplexValue => ({ re: t[0] as Tensor, im: t[1] as Tensor })
      const actual: Value =
        c.fn === 'fft'
          ? pair(F.fft(z(), p['n'] as number | undefined, -1, norm))
          : c.fn === 'ifft'
            ? pair(F.ifft(z(), undefined, -1, norm))
            : c.fn === 'fftAxis0'
              ? pair(F.fft(t[0] as Tensor, undefined, 0))
              : c.fn === 'rfft'
                ? pair(F.rfft(t[0] as Tensor))
                : c.fn === 'rfftNorm'
                  ? pair(F.rfft(t[0] as Tensor, undefined, -1, norm))
                  : c.fn === 'rfftAxis0'
                    ? pair(F.rfft(t[0] as Tensor, undefined, 0))
                    : c.fn === 'irfftNorm'
                      ? F.irfft(z(), p['n'] as number, -1, norm)
                      : c.fn === 'irfftAxis0'
                        ? F.irfft(z(), p['n'] as number, 0)
                        : c.fn === 'irfft'
                          ? F.irfft(z(), p['n'] as number)
                          : c.fn === 'hfft'
                            ? F.hfft(t[0] as Tensor, p['n'] as number)
                            : c.fn === 'fftn'
                              ? pair(F.fftn(t[0] as Tensor))
                              : c.fn === 'fftnShape'
                                ? pair(F.fftn(t[0] as Tensor, [5, 8]))
                                : c.fn === 'fftfreq'
                                  ? F.fftfreq(9, 0.1)
                                  : c.fn === 'rfftfreq'
                                    ? F.rfftfreq(10, 0.1)
                                    : c.fn === 'fftshift'
                                      ? F.fftshift(t[0] as Tensor)
                                      : c.fn === 'ifftshift'
                                        ? F.ifftshift(t[0] as Tensor)
                                        : c.fn === 'nextFastLen'
                                          ? tensor([1, 7, 97, 1000, 1025, 4097].map((v) => F.nextFastLen(v)))
                                          : c.fn === 'nextFastLenReal'
                                            ? tensor([1, 7, 97, 1000, 1025, 4097].map((v) => F.nextFastLen(v, true)))
                                            : c.fn === 'dct'
                                              ? F.dct(t[0] as Tensor, type, { norm })
                                              : c.fn === 'idct'
                                                ? F.idct(t[0] as Tensor, type, { norm })
                                                : c.fn === 'dst'
                                                  ? F.dst(t[0] as Tensor, type, { norm })
                                                  : c.fn === 'idst'
                                                    ? F.idst(t[0] as Tensor, type, { norm })
                                                    : c.fn === 'dctAxis0'
                                                      ? F.dct(t[0] as Tensor, 2, { axis: 0 })
                                                      : c.fn === 'czt'
                                                        ? pair(
                                                            F.czt(
                                                              t[0] as Tensor,
                                                              p['m'] as number,
                                                              [p['w_re'] as number, p['w_im'] as number],
                                                              [p['a_re'] as number, p['a_im'] as number],
                                                            ),
                                                          )
                                                        : c.fn === 'zoomFft'
                                                          ? pair(F.zoomFft(t[0] as Tensor, [0.2, 0.6], 16, 2))
                                                          : c.fn === 'nudft1'
                                                            ? pair(
                                                                F.nudft1(
                                                                  t[0] as Tensor,
                                                                  { re: t[1] as Tensor, im: t[2] as Tensor },
                                                                  p['m'] as number,
                                                                ),
                                                              )
                                                            : c.fn === 'nufft1'
                                                              ? pair(
                                                                  F.nufft1(
                                                                    t[0] as Tensor,
                                                                    { re: t[1] as Tensor, im: t[2] as Tensor },
                                                                    p['m'] as number,
                                                                    {
                                                                      sign: p['sign'] as 1 | -1,
                                                                      tolerance: p['tolerance'] as number,
                                                                    },
                                                                  ),
                                                                )
                                                              : c.fn === 'nufft2'
                                                                ? pair(
                                                                    F.nufft2(
                                                                      t[0] as Tensor,
                                                                      { re: t[1] as Tensor, im: t[2] as Tensor },
                                                                      {
                                                                        sign: p['sign'] as 1 | -1,
                                                                        tolerance: p['tolerance'] as number,
                                                                      },
                                                                    ),
                                                                  )
                                                                : pair(
                                                                    F.nudft2(t[0] as Tensor, {
                                                                      re: t[1] as Tensor,
                                                                      im: t[2] as Tensor,
                                                                    }),
                                                                  )
      expectMatches(actual, c.output, c.rtol, c.atol, c.name)
    })
  }
})

describe('Fourier properties', () => {
  it('the FFT primitive passes the conformance check for radix-2 and Bluestein lengths', () => {
    for (const n of [8, 7]) {
      const re = Array.from({ length: n }, (_, i) => Math.sin(i + 1))
      const im = Array.from({ length: n }, (_, i) => Math.cos(2 * i))
      const report = checkPrimitive(
        (a, b) => add(F.fft({ re: a, im: b }).re, mul(F.fft({ re: a, im: b }).im, 0.5)),
        [re, im],
      )
      expect(report.failures).toEqual([])
    }
    const report = checkPrimitive((x) => F.irfft(F.rfft(x)), [[0.3, -1, 2, 0.5, 0.7]])
    expect(report.failures).toEqual([])
  })

  it('the real transforms pass the conformance check at even and odd lengths, every normalisation and both axes', () => {
    const x = [0.3, -1, 2, 0.5, 0.7, -0.2, 1.1, 0.4, -0.9]
    const weigh = (z: ComplexValue): Value => add(mul(z.re, 0.7), mul(z.im, -1.3))
    for (const n of [9, 8, 2, 1, 12])
      for (const norm of ['backward', 'ortho', 'forward'] as const) {
        const forward = checkPrimitive((v) => weigh(F.rfft(v, n, -1, norm)), [x])
        expect(forward.failures, `rfft n=${n} ${norm}`).toEqual([])
        const half = Math.floor(n / 2) + 1
        const inverse = checkPrimitive(
          (re, im) => F.irfft({ re, im }, n, -1, norm),
          [x.slice(0, half), x.slice(-half).map((v) => v - 0.25)],
        )
        expect(inverse.failures, `irfft n=${n} ${norm}`).toEqual([])
      }
    const grid = [
      [0.3, -1, 2],
      [0.5, 0.7, -0.2],
      [1.1, 0.4, -0.9],
      [0.2, 0.6, -0.4],
      [-0.8, 1.5, 0.1],
    ]
    expect(checkPrimitive((v) => weigh(F.rfft(v, undefined, 0)), [grid]).failures).toEqual([])
    expect(checkPrimitive((v) => F.irfft(F.rfft(v, undefined, 0), 5, 0), [grid]).failures).toEqual([])
  })

  it('the FFT derivative rules for a real part alone (a real tangent, a cotangent wanted for one input) agree with the full rules', () => {
    // With the other part held constant, the tangent is real and only one input needs a cotangent: the rules take the
    // real transforms then, at half the work, and must give what the full complex rules give.
    for (const n of [8, 7, 12]) {
      const re = Array.from({ length: n }, (_, i) => Math.sin(i + 1))
      const im = Array.from({ length: n }, (_, i) => Math.cos(2 * i))
      for (const transform of [F.fft, F.ifft]) {
        const loss = (a: Value, b: Value): Value => {
          const z = transform({ re: a, im: b }, undefined, -1, 'ortho')
          return sum(add(mul(mul(z.re, z.re), 0.5), mul(z.im, add(z.re, 1.5))))
        }
        const both = grad((ab: [Value, Value]) => loss(ab[0], ab[1]))([tensor(re), tensor(im)])
        const onlyRe = grad((a: Value) => loss(a, tensor(im)))(tensor(re))
        const onlyIm = grad((b: Value) => loss(tensor(re), b))(tensor(im))
        toFlat(onlyRe).forEach((g, i) => {
          expect(g).toBeCloseTo(toFlat(both[0])[i] ?? Number.NaN, 12)
        })
        toFlat(onlyIm).forEach((g, i) => {
          expect(g).toBeCloseTo(toFlat(both[1])[i] ?? Number.NaN, 12)
        })
        const real = checkPrimitive(
          (a) => {
            const z = transform({ re: a, im: tensor(im) })
            return add(z.re, mul(z.im, 0.5))
          },
          [re],
        )
        expect(real.failures).toEqual([])
        const imaginary = checkPrimitive(
          (b) => {
            const z = transform({ re: tensor(re), im: b })
            return add(z.re, mul(z.im, -0.5))
          },
          [im],
        )
        expect(imaginary.failures).toEqual([])
      }
    }
  })

  it('vmap over the real transforms matches the transform of the stacked rows', () => {
    const rows = [
      [0.3, -1, 2, 0.5, 0.7, -0.2],
      [1.1, 0.4, -0.9, 0.2, 0.6, -0.4],
    ]
    const batched = vmap((x: Value) => F.rfft(x).im)(tensor(rows)) as Value
    expect(toFlat(batched)).toEqual(toFlat(F.rfft(rows).im))
    const back = vmap((x: Value) => F.irfft(F.rfft(x), 6))(tensor(rows)) as Value
    toFlat(back).forEach((v, i) => {
      expect(v).toBeCloseTo(rows.flat()[i] ?? Number.NaN, 14)
    })
    expect(checkPrimitive((x) => F.dct(x, 4, { norm: 'ortho' }), [[1, 2, -1, 0.5]]).failures).toEqual([])
  })

  it("Parseval's theorem holds and the gradient of the spectral energy is 2 N x", () => {
    const x = [0.5, -1, 2, 0.25, 3, -0.75]
    const energy = (v: Value): Value => {
      const z = F.fft(v)
      return sum(add(mul(z.re, z.re), mul(z.im, z.im)))
    }
    expect(item(energy(tensor(x)))).toBeCloseTo(6 * x.reduce((s, v) => s + v * v, 0), 10)
    toFlat(grad(energy)(tensor(x)) as Value).forEach((g, i) => {
      expect(g).toBeCloseTo(12 * (x[i] ?? 0), 10)
    })
  })

  it('round trips: ifft(fft), irfft(rfft), idct(dct), idst(dst), imdct(mdct)', () => {
    const x = [1, -2, 0.5, 4, 3, -1, 0.25]
    const back = F.ifft(F.fft(x))
    for (const [i, v] of toFlat(back.re).entries()) expect(v).toBeCloseTo(x[i] ?? 0, 12)
    for (const [i, v] of toFlat(F.irfft(F.rfft(x), 7)).entries()) expect(v).toBeCloseTo(x[i] ?? 0, 12)
    for (const type of [1, 2, 3, 4] as const) {
      for (const [i, v] of toFlat(F.idct(F.dct(x, type), type)).entries()) expect(v).toBeCloseTo(x[i] ?? 0, 11)
      for (const [i, v] of toFlat(F.idst(F.dst(x, type, { norm: 'ortho' }), type, { norm: 'ortho' })).entries())
        expect(v).toBeCloseTo(x[i] ?? 0, 11)
    }
    const signal = Array.from({ length: 24 }, (_, i) => Math.sin(i / 3) + 0.1 * i)
    for (const [i, v] of toFlat(F.imdct(F.mdct(signal, 6))).entries()) expect(v).toBeCloseTo(signal[i] ?? 0, 11)
  })

  it('the NUFFT matches the direct NUDFT', () => {
    const x = Array.from({ length: 30 }, (_, i) => Math.sin(i * 7.3) * 3)
    const c = {
      re: Array.from({ length: 30 }, (_, i) => Math.cos(i)),
      im: Array.from({ length: 30 }, (_, i) => Math.sin(2 * i)),
    }
    for (const sign of [1, -1] as const) {
      const fast = F.nufft1(x, c, 20, { sign })
      const slow = F.nudft1(x, c, 20, sign)
      for (const [i, v] of toFlat(fast.re).entries()) expect(v).toBeCloseTo(toFlat(slow.re)[i] ?? 0, 9)
      const f = {
        re: Array.from({ length: 20 }, (_, i) => 1 / (1 + i)),
        im: Array.from({ length: 20 }, (_, i) => Math.cos(i)),
      }
      const fast2 = F.nufft2(x, f, { sign })
      const slow2 = F.nudft2(x, f, sign)
      for (const [i, v] of toFlat(fast2.im).entries()) expect(v).toBeCloseTo(toFlat(slow2.im)[i] ?? 0, 9)
    }
    expect(F.dft([1, 2, 3, 4]).re).toEqual([10, -2, -2, -2])
    expect(toFlat(F.dftMatrix(4, 'sqrtn').re)[0]).toBe(0.5)
  })

  it('the NUFFT meets its tolerance for few modes too, where the grid oversamples by more than 2 (regression)', () => {
    // With few modes the grid is 2 w + 2 points, not 2 M; the Gaussian must be sized from that grid (it was sized for
    // 2 M, which left errors of 1e-5 at M = 8).
    const x = [0.3, 1.7, -2.2, 3, 5.5, -7.1]
    const c = { re: [1, -1, 2, 0.5, 0.25, -3], im: [0, 0.5, -1, 2, 1, 0] }
    for (const m of [1, 2, 5, 8, 16])
      for (const tolerance of [1e-4, 1e-8, 1e-12]) {
        const err = (a: ComplexValue, b: ComplexValue): number => {
          const [ar, ai, br, bi] = [toFlat(a.re), toFlat(a.im), toFlat(b.re), toFlat(b.im)]
          const scale = Math.max(...br.map((v, i) => Math.hypot(v, bi[i] ?? 0)))
          return Math.max(...ar.map((v, i) => Math.hypot(v - (br[i] ?? 0), (ai[i] ?? 0) - (bi[i] ?? 0)))) / scale
        }
        expect(err(F.nufft1(x, c, m, { tolerance }), F.nudft1(x, c, m))).toBeLessThan(tolerance)
        const f = {
          re: Array.from({ length: m }, (_, i) => c.re[i] ?? 1),
          im: Array.from({ length: m }, (_, i) => c.im[i] ?? -1),
        }
        expect(err(F.nufft2(x, f, { tolerance }), F.nudft2(x, f))).toBeLessThan(tolerance)
      }
    expect(() => F.nufft1(x, c, 4, { spread: 0 })).toThrow()
    expect(() => F.nufft2(x, c, { tolerance: 0 })).toThrow()
  })
})
