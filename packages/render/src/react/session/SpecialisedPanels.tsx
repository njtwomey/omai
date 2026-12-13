/**
 * The dispatcher of the specialised panel kinds (zoomable picture, loss-landscape slice, stability region, equation
 * against truth, audio, transcript, samples over training, an inner session): each is a small file of its own, and the
 * session panels hand a kind here with the viewed step and the frame's title and file name.
 */

import type { ReactNode } from 'react'
import type { Panel } from './layout.ts'
import {
  AudioPanel,
  EquationPanel,
  LandscapePanel,
  SamplesPanel,
  StabilityPanel,
  TranscriptPanel,
} from './RecordPanels.tsx'
import type { LiveSession } from './useSession.ts'
import { ZoomPanel } from './ZoomPanel.tsx'

/** The kinds of panel this module draws. */
export type SpecialisedPanelSpec = Extract<
  Panel,
  { kind: 'zoom' | 'landscape' | 'stability' | 'equation' | 'audio' | 'transcript' | 'samples' }
>

/**
 * One specialised panel of a session at the viewed step.
 *
 * @param props - The session, the viewed step, the panel and the frame's title and file name.
 * @returns The figure.
 * @index function React component: one specialised panel of a session.
 */
export function SpecialisedPanel(props: {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly live: LiveSession<any, any>
  readonly panel: SpecialisedPanelSpec
  readonly t: number
  readonly title: string
  readonly filename: string
  /** Draw the figure's frame without its buttons (default true; the panel's provider or `PanelFigureProvider` may say). */
  readonly chrome?: boolean
}): ReactNode {
  const { panel, ...common } = props
  switch (panel.kind) {
    case 'zoom':
      return <ZoomPanel {...common} panel={panel} />
    case 'landscape':
      return <LandscapePanel {...common} panel={panel} />
    case 'stability':
      return <StabilityPanel {...common} panel={panel} />
    case 'equation':
      return <EquationPanel {...common} panel={panel} />
    case 'audio':
      return <AudioPanel {...common} panel={panel} />
    case 'transcript':
      return <TranscriptPanel {...common} panel={panel} />
    case 'samples':
      return <SamplesPanel {...common} panel={panel} />
  }
}
