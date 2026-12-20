/**
 * Every Guide page, from the files under `pages/`: the metadata loads with the section (`?recipe`,
 * plugins/recipe-meta.ts), the page's code and its source when the page is opened.
 */
import type { Scene } from 'omai-engine/scene'
import type { Chart } from 'omai-render/react'
import type { ColourMode } from 'omai-render/theme'
import type { ComponentProps, ComponentType } from 'react'
import type { PageRef } from '../shell/PrevNext.tsx'
import { snippetOf } from '../shell/snippet.ts'
import type { TocNode } from '../shell/toc.ts'
import { type GuidePage, PARTS, type Part } from './page.ts'

/** What a page file exports besides its metadata: a chart option or a scene for a colour mode, or a component. */
export interface PageModule {
  readonly figure?: (mode: ColourMode) => ComponentProps<typeof Chart>['option']
  readonly scene?: (mode: ColourMode) => Scene
  readonly default?: ComponentType
}

const metas = import.meta.glob<GuidePage>('./pages/*/*.tsx', { eager: true, query: '?recipe', import: 'recipe' })
const modules = import.meta.glob<PageModule>('./pages/*/*.tsx')
const sources = import.meta.glob<string>('./pages/*/*.tsx', { query: '?raw', import: 'default' })

/** A page's code and the snippet shown under it. */
export interface PageCode {
  readonly module: PageModule
  readonly snippet: string
}

/** A Guide page as the section shows it. */
export interface Entry extends GuidePage {
  readonly part: Part
  readonly slug: string
  /** The page: `/guide/<part>/<slug>`. */
  readonly path: string
  /** The number of the page in the Guide, from 1. */
  readonly number: number
  /** The file, relative to the site. */
  readonly file: string
  readonly load: () => Promise<PageCode>
}

const strip = (name: string): string => name.replace(/^\d+-/, '')

function loader(key: string): () => Promise<PageCode> {
  let pending: Promise<PageCode> | undefined
  return () => {
    pending ??= Promise.all([
      (modules[key] as () => Promise<PageModule>)(),
      (sources[key] as () => Promise<string>)(),
    ]).then(
      ([module, source]) => ({ module, snippet: snippetOf(source) }),
      (e: unknown) => {
        pending = undefined
        throw e
      },
    )
    return pending
  }
}

/** Every page, in reading order (the order of the folders and files). */
export const ENTRIES: readonly Entry[] = Object.keys(metas)
  .sort()
  .map((key, i): Entry => {
    const match = /\/pages\/([^/]+)\/([^/]+)\.tsx$/.exec(key)
    const folder = match?.[1] ?? ''
    const name = match?.[2] ?? ''
    const part = PARTS.find((p) => p.id === strip(folder)) ?? { id: strip(folder), title: strip(folder), blurb: '' }
    const slug = strip(name)
    const meta = metas[key]
    if (meta === undefined) throw new Error(`${key}: exports no \`recipe\``)
    return {
      ...meta,
      part,
      slug,
      path: `/guide/${part.id}/${slug}`,
      number: i + 1,
      file: `src/guide/pages/${folder}/${name}.tsx`,
      load: loader(key),
    }
  })

/** The parts that have pages, in order, with their pages. */
export const PARTS_WITH_PAGES: readonly (Part & { readonly path: string; readonly pages: readonly Entry[] })[] =
  PARTS.map((p) => ({ ...p, path: `/guide/${p.id}`, pages: ENTRIES.filter((e) => e.part.id === p.id) })).filter(
    (p) => p.pages.length > 0,
  )

/** The Guide's front page, first in reading order. */
export const GUIDE_HOME: PageRef = { title: 'Guide', path: '/guide' }

/** The contents as the folders: a part with its pages. */
export const GUIDE_TOC: readonly TocNode[] = PARTS_WITH_PAGES.map((p, i) => ({
  id: p.id,
  title: `${i + 1}. ${p.title}`,
  path: p.path,
  children: p.pages.map((e) => ({ id: e.path, title: `${e.number}. ${e.title}`, path: e.path })),
}))
