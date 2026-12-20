/**
 * The Guide section: a front page with the parts, a page per part listing its pages, and the pages themselves, with
 * previous and next links in reading order and the parts as folders in the sidebar.
 */
import type { ReactNode } from 'react'
import { Link } from '../shell/Link.tsx'
import { Card, CardGrid, PageHeader, PageSection } from '../shell/layout.tsx'
import { PrevNext } from '../shell/PrevNext.tsx'
import { TocSidebar } from '../shell/TocSidebar.tsx'
import { GuideView } from './GuideView.tsx'
import { ENTRIES, type Entry, GUIDE_HOME, GUIDE_TOC, PARTS_WITH_PAGES } from './registry.ts'

function PageCards(props: { readonly pages: readonly Entry[] }): ReactNode {
  return (
    <CardGrid min={260}>
      {props.pages.map((e) => (
        <Card key={e.path} path={e.path} title={`${e.number}. ${e.title}`} text={e.lede} />
      ))}
    </CardGrid>
  )
}

function GuideHome(props: { readonly nav: ReactNode }): ReactNode {
  return (
    <>
      <PageHeader
        title="Guide"
        actions={props.nav}
        lede={`${ENTRIES.length} short pages. Parts 1 to 3 build up from tensors to a model of your own; parts 4 to 8 visit the library's domains one page each. Every page runs its code in your browser, shows that code, and ends with what to try next.`}
      />
      {PARTS_WITH_PAGES.map((p, i) => (
        <PageSection key={p.id} id={p.id} title={<Link to={p.path}>{`${i + 1}. ${p.title}`}</Link>} blurb={p.blurb}>
          <PageCards pages={p.pages} />
        </PageSection>
      ))}
    </>
  )
}

/** The Guide: the page for a path under /guide. */
export function GuideSection(props: { readonly path: string }): ReactNode {
  const path = props.path.replace(/\/$/, '')
  const nav = <PrevNext nodes={GUIDE_TOC} home={GUIDE_HOME} current={path} compact />
  const entry = ENTRIES.find((e) => e.path === path)
  const part = PARTS_WITH_PAGES.find((p) => p.path === path)
  const page =
    entry !== undefined ? (
      <>
        <PageHeader
          title={`${entry.number}. ${entry.title}`}
          lede={entry.lede}
          eyebrow={{ label: entry.part.title, path: `/guide/${entry.part.id}` }}
          actions={nav}
        />
        <GuideView key={entry.path} entry={entry} />
      </>
    ) : part !== undefined ? (
      <>
        <PageHeader
          title={part.title}
          lede={part.blurb}
          eyebrow={{ label: GUIDE_HOME.title, path: GUIDE_HOME.path }}
          actions={nav}
        />
        <PageCards pages={part.pages} />
      </>
    ) : (
      <GuideHome nav={nav} />
    )
  return (
    <>
      {page}
      <PrevNext nodes={GUIDE_TOC} home={GUIDE_HOME} current={entry || part ? path : GUIDE_HOME.path} />
    </>
  )
}

/** The Guide's sidebar: the parts as folders. */
export function GuideToc(props: { readonly path: string }): ReactNode {
  return (
    <TocSidebar
      nodes={GUIDE_TOC}
      current={props.path.replace(/\/$/, '')}
      home={GUIDE_HOME}
      placeholder="Filter the guide"
    />
  )
}
