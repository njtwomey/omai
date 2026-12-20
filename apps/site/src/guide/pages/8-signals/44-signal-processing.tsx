import { normal } from 'omai-engine/dists'
import { key } from 'omai-engine/random'
import { butter, filtfilt } from 'omai-engine/signal'
import { add, linspace, mul, sin } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Signal processing',
  lede: 'Filters, spectra and transforms for sampled signals.',
  body: [
    '`omai-engine/signal` follows scipy.signal: filter design (Butterworth, Chebyshev, elliptic, FIR by windows) and filtering (`lfilter`, `sosfilt`, `filtfilt`), spectra (periodogram, Welch), time-frequency analysis (STFT, spectrograms, wavelets, Wigner-Ville), resampling, peak finding, and audio features. The FFT itself is in `omai-engine/numerics/fourier`.',
    'Below, a 3 Hz sine sampled at 200 Hz for two seconds, with noise of standard deviation 0.5. A fourth-order Butterworth low-pass filter with a cutoff of 10 Hz is run forwards and backwards (`filtfilt`), which cancels its phase delay.',
  ],
  reading: [
    "The filtered signal follows the clean sine closely, with no lag. A single forward pass (`lfilter`) would remove the same noise but shift the curve to the right by the filter's delay.",
  ],
  api: ['signal', 'numerics/fourier'],
  examples: ['signal/fourier'],
  next: [
    'Replace `filtfilt` with `lfilter` and see the delay.',
    "Lower the cutoff to 4 Hz: what happens to the sine's amplitude?",
    "Draw the noisy signal's spectrum with `welch`.",
  ],
}

// region
export function figure(mode: ColourMode) {
  const fs = 200
  const t = linspace(0, 2, 2 * fs)
  const clean = sin(mul(t, 2 * Math.PI * 3))
  const noisy = add(clean, normal(0, 0.5).sample(key(4), [2 * fs]))
  // Cutoff 10 Hz, as a fraction of the Nyquist frequency (fs / 2).
  const lowPass = butter(4, 10 / (fs / 2))
  const filtered = filtfilt(lowPass.num, lowPass.den, noisy)
  const curves = [
    { x: t, y: noisy, name: 'noisy', colour: 'muted', width: 1 },
    { x: t, y: filtered, name: 'filtered (filtfilt)' },
    { x: t, y: clean, name: 'clean', dash: 'dashed' as const },
  ]
  return cartesian([lines(curves, { mode })], {
    mode,
    x: { label: 'time (s)' },
    y: { label: 'value' },
  })
}
// endregion
