import { EXAMPLES, LiveExample } from '../examples/live.tsx'
import type { Slide } from './Carousel.tsx'

/** The carousel's slides: the examples that name a tab in their `meta.home`, in the order of the index. */
export const EXAMPLE_SLIDES: readonly Slide[] = EXAMPLES.filter((e) => e.home !== null).map((entry) => ({
  label: entry.home?.label ?? entry.name,
  blurb: entry.summary,
  duration: (entry.home?.seconds ?? 10) * 1000,
  render: () => <LiveExample entry={entry} />,
}))
