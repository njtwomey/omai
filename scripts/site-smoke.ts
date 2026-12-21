/**
 * `make site-smoke`: the site's pages opened in a real browser. Visits every page of the Guide, the Examples and the
 * gallery in headless Chrome, waits for each to settle, and records what a reader would meet: uncaught errors and
 * console errors, failed requests, error panels, broken images, whether a figure (a chart, scene, canvas or svg) drew
 * with a non-zero size, and, on a page with a player or controls, whether pressing Play or moving one control changes
 * the figure. Writes `report.json` and a screenshot per page into the output folder.
 *
 *   node scripts/site-smoke.ts                                   every page, from a fresh build served on --port
 *   node scripts/site-smoke.ts --url http://127.0.0.1:5320       from a running server (dev or preview)
 *   node scripts/site-smoke.ts --only guide gallery/axes examples/svm/classification    path prefixes
 *
 * Options: --only <path prefix> ... (without the leading slash); --url <site> (otherwise the site is built into a
 * temporary folder and served with `vite preview` on --port, 5392 by default); --out <folder> (default
 * `<tmp>/omai-site-smoke`); --theme dark|light (default dark); --jobs 3 (tabs at once); --width 1280 --height 900;
 * --timeout 30000 (ms for a page to settle); --scale 0.6 and --max-height 5000 (the screenshot, from the top of the
 * page); --no-shots.
 *
 * A page has an error when the browser reports one (an exception, a console error, a request that failed or answered
 * 400 or more), shows an error panel or a broken image, has a figure of zero size, does not settle, or is a Guide or
 * example page with no figure at all. A page has a warning when a control it pressed changed no figure. The exit code
 * is 1 if any page has an error.
 */
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { type DevToolsEvent, launchChrome, openPage, type Page, SITE, serveBuild, sleep, waitFor } from './headless.ts'

const ROOT = join(import.meta.dirname, '..')
const COLOUR_KEY = 'omai-colour-mode'

const opts = {
  only: [] as string[],
  url: undefined as string | undefined,
  port: 5392,
  out: join(tmpdir(), 'omai-site-smoke'),
  theme: 'dark' as 'dark' | 'light',
  jobs: 3,
  width: 1280,
  height: 900,
  timeout: 30_000,
  scale: 0.6,
  maxHeight: 5000,
  shots: true,
}

const argv = process.argv.slice(2)
for (let i = 0; i < argv.length; i++) {
  const a = argv[i]
  const next = (): string => {
    const v = argv[++i]
    if (v === undefined) throw new Error(`${a} needs a value`)
    return v
  }
  if (a === '--only')
    while (argv[i + 1] !== undefined && !argv[i + 1]?.startsWith('--'))
      opts.only.push((argv[++i] ?? '').replace(/^\/+|\/+$/g, ''))
  else if (a === '--url') opts.url = next().replace(/\/+$/, '')
  else if (a === '--port') opts.port = Number(next())
  else if (a === '--out') opts.out = next()
  else if (a === '--theme') {
    const t = next()
    if (t !== 'light' && t !== 'dark') throw new Error('--theme is light or dark')
    opts.theme = t
  } else if (a === '--jobs') opts.jobs = Math.max(1, Number(next()))
  else if (a === '--width') opts.width = Number(next())
  else if (a === '--height') opts.height = Number(next())
  else if (a === '--timeout') opts.timeout = Number(next())
  else if (a === '--scale') opts.scale = Number(next())
  else if (a === '--max-height') opts.maxHeight = Number(next())
  else if (a === '--no-shots') opts.shots = false
  else throw new Error(`unknown option ${a}`)
}

/** A page to visit: its path, and whether it must show a figure (a Guide page, an example). */
interface Target {
  readonly path: string
  readonly figure: boolean
}

const strip = (name: string): string => name.replace(/\.tsx$/, '').replace(/^\d+-/, '')
const folders = (dir: string): string[] =>
  readdirSync(dir, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .map((d) => d.name)
    .sort()
const tsx = (dir: string): string[] =>
  readdirSync(dir)
    .filter((f) => f.endsWith('.tsx'))
    .sort()

/** Every page of the three sections, in reading order, read off the files the site's registries read. */
function targets(): Target[] {
  const guide = join(SITE, 'src/guide/pages')
  const gallery = join(SITE, 'src/gallery/recipes')
  const examples = (JSON.parse(readFileSync(join(ROOT, 'examples/index.json'), 'utf8')) as { name: string }[]).map(
    (e) => e.name,
  )
  const all: Target[] = [
    { path: '/guide', figure: false },
    ...folders(guide).flatMap((part) => [
      { path: `/guide/${strip(part)}`, figure: false },
      ...tsx(join(guide, part)).map((f) => ({ path: `/guide/${strip(part)}/${strip(f)}`, figure: true })),
    ]),
    { path: '/examples', figure: false },
    ...[...new Set(examples.map((e) => e.split('/')[0] ?? e))].map((f) => ({ path: `/examples/${f}`, figure: false })),
    ...examples.map((e) => ({ path: `/examples/${e}`, figure: true })),
    { path: '/gallery', figure: false },
    ...folders(gallery).flatMap((section) => [
      { path: `/gallery/${section}`, figure: false },
      ...tsx(join(gallery, section)).map((f) => ({ path: `/gallery/${section}/${strip(f)}`, figure: false })),
    ]),
  ]
  if (opts.only.length === 0) return all
  return all.filter((t) => opts.only.some((o) => t.path === `/${o}` || t.path.startsWith(`/${o}/`)))
}

/** What the page shows, as the settle check and the report read it. */
interface Probe {
  readonly ready: boolean
  readonly figures: { readonly kind: string; readonly w: number; readonly h: number }[]
  readonly zero: string[]
  readonly images: number
  readonly broken: string[]
  readonly alerts: string[]
  readonly height: number
  readonly bottom: boolean
}

/** Reads the page: its figures (charts, scenes, canvases, svgs that are not icons), images, error panels and size. */
const PROBE = `(() => {
  const main = document.querySelector('main') ?? document.body
  const icon = (el) => el.closest('button, a, [role="button"], label') !== null
  const size = (el) => { const r = el.getBoundingClientRect(); return { w: Math.round(r.width), h: Math.round(r.height) } }
  const figures = []
  const zero = []
  for (const el of main.querySelectorAll('[data-omai-chart], svg[data-omai-scene]')) {
    const s = size(el)
    figures.push({ kind: el.hasAttribute('data-omai-chart') ? 'chart' : 'scene', ...s })
    if (s.w === 0 || s.h === 0) zero.push(el.hasAttribute('data-omai-chart') ? 'chart' : 'scene')
  }
  for (const el of main.querySelectorAll('canvas, svg')) {
    if (icon(el) || el.closest('[data-omai-chart]') || el.matches('svg[data-omai-scene]')) continue
    if (el.tagName.toLowerCase() === 'svg' && el.parentElement?.closest('svg')) continue
    const s = size(el)
    if (el.tagName.toLowerCase() === 'svg' && s.w < 40 && s.h < 40) continue
    figures.push({ kind: el.tagName.toLowerCase(), ...s })
  }
  const imgs = [...main.querySelectorAll('img')]
  const broken = imgs.filter((i) => i.complete && i.naturalWidth === 0 && i.getAttribute('src')).map((i) => i.getAttribute('src'))
  const alerts = [...main.querySelectorAll('[role="alert"]')].map((a) => a.textContent.trim().slice(0, 300))
  const text = main.innerText
  const WAIT = /Running the page's code|Running the example|Loading the example|Loading…|Running…/
  const waiting = WAIT.test(text)
  // What runs when it comes on screen waits for a reader to look: bring the first such placeholder into view.
  if (waiting) [...main.querySelectorAll('p, span, div')].find((el) => el.children.length === 0 && WAIT.test(el.textContent))?.scrollIntoView({ block: 'center' })
  const busy = document.querySelector('[aria-busy="true"]') !== null
  return {
    ready: document.fonts.status === 'loaded' && !busy && !waiting,
    figures, zero, images: imgs.filter((i) => i.naturalWidth > 0).length, broken, alerts,
    height: document.documentElement.scrollHeight,
    bottom: scrollY + innerHeight >= document.documentElement.scrollHeight - 2,
  }
})()`

/** A small fingerprint of every figure in the page: canvases shrunk to 64 x 64 (small enough to read fast, large enough to see an axis move), svgs by their markup. */
const PRINT = `(() => {
  const main = document.querySelector('main') ?? document.body
  let print = 0
  const mix = (n) => { print = (print * 31 + n) | 0 }
  const small = document.createElement('canvas')
  small.width = small.height = 64
  const g = small.getContext('2d', { willReadFrequently: true })
  for (const c of main.querySelectorAll('canvas')) {
    try {
      g.clearRect(0, 0, 64, 64)
      g.drawImage(c, 0, 0, 64, 64)
      for (const v of g.getImageData(0, 0, 64, 64).data) mix(v)
    } catch { mix(-1) }
  }
  for (const s of main.querySelectorAll('svg')) {
    if (s.closest('button') || s.parentElement?.closest('svg')) continue
    const html = s.outerHTML
    for (let i = 0; i < html.length; i += 3) mix(html.charCodeAt(i))
  }
  // What is drawn as HTML (tables, formulas, a picture's source) counts too; the code shown on the page does not.
  for (const img of main.querySelectorAll('img')) for (let i = 0; i < img.src.length; i += 7) mix(img.src.charCodeAt(i))
  for (const el of main.querySelectorAll('table, [role="img"], .katex, output')) {
    if (el.closest('pre')) continue
    const text = el.textContent
    for (let i = 0; i < text.length; i++) mix(text.charCodeAt(i))
  }
  return print
})()`

/** The controls tried, in order: the player first, then one control of each kind until one is found. */
const PLAY = 'main button[aria-label="Play"]'
const CONTROLS = [
  'main button[aria-label="Next option"]',
  'main button[aria-label="Increase"]',
  'main input[type="checkbox"]',
  'main button[aria-label="Step forward"]',
  'main button[aria-label="Next stage"]',
  'main button[aria-label="Next moment"]',
]

/** Scroll the first enabled, visible match of `selector` into view; returns its label, or null when there is none. */
const FIND = (selector: string): string => `(() => {
  const el = [...document.querySelectorAll(${JSON.stringify(selector)})].find((b) => !b.disabled && b.offsetParent !== null)
  if (!el) return null
  el.scrollIntoView({ block: 'center' })
  window.__smokeTarget = el
  return el.getAttribute('aria-label') ?? el.closest('label')?.textContent?.trim().slice(0, 60) ?? el.tagName
})()`
const CLICK = '(() => { window.__smokeTarget?.click(); return true })()'

/** What pressing one control did. */
interface Interaction {
  readonly control: string
  /** The figure moved on its own before the press, so a change after it proves little. */
  readonly moving: boolean
  readonly changed: boolean
}

/** One page's record. */
interface Visit {
  readonly path: string
  settled: boolean
  ms: number
  pageErrors: string[]
  consoleErrors: string[]
  failedRequests: string[]
  figures: Probe['figures']
  zeroSized: string[]
  images: number
  brokenImages: string[]
  alerts: string[]
  interactions: Interaction[]
  errors: string[]
  warnings: string[]
  screenshot?: string
}

const text = (v: unknown): string => (typeof v === 'string' ? v : JSON.stringify(v))

/** Fold one DevTools event into the record of the page it came from. */
function record(v: Visit, e: DevToolsEvent, urls: Map<string, string>): void {
  const p = e.params
  if (e.method === 'Runtime.exceptionThrown') {
    const d = p['exceptionDetails'] as { text?: string; exception?: { description?: string } }
    v.pageErrors.push((d.exception?.description ?? d.text ?? 'exception').slice(0, 600))
  } else if (e.method === 'Runtime.consoleAPICalled' && p['type'] === 'error') {
    const args = (p['args'] as { value?: unknown; description?: string }[]).map((a) => a.description ?? text(a.value))
    v.consoleErrors.push(args.join(' ').slice(0, 600))
  } else if (e.method === 'Log.entryAdded') {
    const entry = p['entry'] as { level: string; source: string; text: string; url?: string }
    if (entry.level === 'error' && entry.source !== 'network' && entry.source !== 'console-api')
      v.consoleErrors.push(`${entry.source}: ${entry.text}`.slice(0, 600))
  } else if (e.method === 'Network.requestWillBeSent') {
    const r = p['request'] as { url: string }
    urls.set(String(p['requestId']), r.url)
  } else if (e.method === 'Network.responseReceived') {
    const r = p['response'] as { url: string; status: number }
    if (r.status >= 400) v.failedRequests.push(`${r.status} ${r.url}`)
  } else if (e.method === 'Network.loadingFailed') {
    if (p['canceled'] === true || p['errorText'] === 'net::ERR_ABORTED') return
    v.failedRequests.push(`${text(p['errorText'])} ${urls.get(String(p['requestId'])) ?? ''}`)
  }
}

async function main(): Promise<number> {
  const todo = targets()
  if (todo.length === 0) throw new Error(`no page matches ${opts.only.join(' ')}`)
  const base = opts.url ?? (await serveBuild(opts.port, 'site-smoke'))
  await waitFor(`${base}/`, 30_000)
  mkdirSync(opts.out, { recursive: true })
  const port = await launchChrome(opts.width, opts.height)

  /** A tab with the domains the report reads enabled, and a slot for the page it is on. */
  interface Tab {
    readonly page: Page
    current: Visit | undefined
    readonly urls: Map<string, string>
  }
  const openTab = async (): Promise<Tab> => {
    const page = await openPage(port, opts.width, opts.height)
    const tab: Tab = { page, current: undefined, urls: new Map() }
    page.on((e) => {
      if (tab.current !== undefined) record(tab.current, e, tab.urls)
    })
    await page.send('Runtime.enable')
    await page.send('Log.enable')
    await page.send('Network.enable')
    return tab
  }

  /** Whether the figure differs from `print` at any of a few moments in the 2.5 s to come (a short run can play out and end where it started). */
  const changes = async (page: Page, print: number | undefined): Promise<boolean> => {
    for (const wait of [250, 250, 500, 500, 1000]) {
      await sleep(wait)
      if ((await page.eval<number>(PRINT)) !== print) return true
    }
    return false
  }

  /**
   * Press one control; whether the figure changed after, and whether it was moving before. A session that holds a
   * change until Play is pressed ("changes held: press play") gets Play pressed too.
   */
  const press = async (page: Page, selector: string): Promise<Interaction | undefined> => {
    const control = await page.eval<string | null>(FIND(selector))
    if (control === undefined || control === null) return undefined
    await sleep(400)
    const a = await page.eval<number>(PRINT)
    await sleep(400)
    const b = await page.eval<number>(PRINT)
    await page.eval(CLICK)
    if (await changes(page, b)) return { control, moving: a !== b, changed: true }
    if (selector === PLAY || (await page.eval<string | null>(FIND(PLAY))) == null)
      return { control, moving: a !== b, changed: false }
    await page.eval(CLICK)
    return { control: `${control}, then Play`, moving: a !== b, changed: await changes(page, b) }
  }

  const visit = async (tab: Tab, t: Target): Promise<Visit> => {
    const v: Visit = {
      path: t.path,
      settled: false,
      ms: 0,
      pageErrors: [],
      consoleErrors: [],
      failedRequests: [],
      figures: [],
      zeroSized: [],
      images: 0,
      brokenImages: [],
      alerts: [],
      interactions: [],
      errors: [],
      warnings: [],
    }
    const { page } = tab
    const start = Date.now()
    await page.send('Page.navigate', { url: 'about:blank' })
    tab.urls.clear()
    tab.current = v
    await page.send('Page.navigate', { url: `${base}${t.path}` })
    // Settle: ready, the figures' boxes and the page's height the same three polls running. On the way, the page is
    // scrolled to its end once, a screen at a time, so what loads when it comes on screen has loaded.
    const end = Date.now() + opts.timeout
    const seen: string[] = []
    let probe: Probe | undefined
    let scrolled = false
    while (Date.now() < end) {
      await sleep(250)
      probe = await page.eval<Probe>(PROBE)
      if (probe === undefined) continue
      if (!scrolled) {
        if (probe.bottom) {
          scrolled = true
          await page.eval('scrollTo(0, 0)')
        } else await page.eval('scrollBy(0, innerHeight)')
        continue
      }
      seen.push(JSON.stringify([probe.figures, probe.height]))
      if (seen.length > 3) seen.shift()
      if (!probe.ready) seen.length = 0
      if (seen.length === 3 && seen.every((s) => s === seen[0])) {
        v.settled = true
        break
      }
    }
    // Then the player, and one control.
    if (v.settled) {
      const played = await press(page, PLAY)
      if (played !== undefined) v.interactions.push(played)
      for (const selector of CONTROLS) {
        const moved = await press(page, selector)
        if (moved === undefined) continue
        v.interactions.push(moved)
        break
      }
      await sleep(500)
      probe = (await page.eval<Probe>(PROBE)) ?? probe
    }
    if (probe !== undefined) {
      v.figures = probe.figures
      v.zeroSized = probe.zero
      v.images = probe.images
      v.brokenImages = probe.broken
      v.alerts = probe.alerts
    }
    if (opts.shots) {
      await page.eval('scrollTo(0, 0)')
      await sleep(300)
      const height = Math.min(probe?.height ?? opts.height, opts.maxHeight)
      const shot = (await page.send('Page.captureScreenshot', {
        format: 'jpeg',
        quality: 70,
        captureBeyondViewport: true,
        clip: { x: 0, y: 0, width: opts.width, height, scale: opts.scale },
      })) as { data?: string }
      if (shot.data !== undefined) {
        const name = `${t.path.replace(/^\//, '').replaceAll('/', '_')}.jpg`
        writeFileSync(join(opts.out, name), Buffer.from(shot.data, 'base64'))
        v.screenshot = name
      }
    }
    tab.current = undefined
    v.ms = Date.now() - start
    // The verdict.
    if (!v.settled) v.errors.push('did not settle')
    if (v.pageErrors.length > 0) v.errors.push(`${v.pageErrors.length} uncaught`)
    if (v.consoleErrors.length > 0) v.errors.push(`${v.consoleErrors.length} console errors`)
    if (v.failedRequests.length > 0) v.errors.push(`${v.failedRequests.length} failed requests`)
    if (v.alerts.length > 0) v.errors.push(`error panel: ${v.alerts[0]}`)
    if (v.brokenImages.length > 0) v.errors.push(`${v.brokenImages.length} broken images`)
    if (v.zeroSized.length > 0) v.errors.push(`zero-sized ${v.zeroSized.join(', ')}`)
    if (t.figure && v.figures.length === 0) v.errors.push('no figure')
    for (const i of v.interactions) if (!i.changed && !i.moving) v.warnings.push(`${i.control}: no change`)
    return v
  }

  // The colour mode is read before the first paint: write it once (the tabs share it).
  const tabs = await Promise.all(Array.from({ length: Math.min(opts.jobs, todo.length) }, openTab))
  const first = tabs[0]
  if (first !== undefined) {
    await first.page.send('Page.navigate', { url: `${base}/` })
    await sleep(1000)
    await first.page.eval(`localStorage.setItem('${COLOUR_KEY}', '${opts.theme}')`)
  }
  const visits: Visit[] = []
  const queue = [...todo]
  let done = 0
  await Promise.all(
    tabs.map(async (_, i) => {
      for (let t = queue.shift(); t !== undefined; t = queue.shift()) {
        const tab = tabs[i]
        if (tab === undefined) return
        try {
          const v = await visit(tab, t)
          visits.push(v)
          done++
          const mark = v.errors.length > 0 ? 'ERROR' : v.warnings.length > 0 ? 'warn' : 'ok'
          console.log(`[${done}/${todo.length}] ${mark} ${t.path} ${[...v.errors, ...v.warnings].join('; ')}`)
        } catch (e) {
          // A page that never answers (stuck in a script) costs only itself: drop its tab and carry on in a new one.
          const message = e instanceof Error ? e.message : String(e)
          visits.push({ ...(tab.current ?? ({ path: t.path } as Visit)), errors: [`hung: ${message}`] })
          done++
          console.log(`[${done}/${todo.length}] ERROR ${t.path} hung: ${message}`)
          tab.page.close()
          tabs[i] = await openTab()
        }
      }
    }),
  )
  for (const t of tabs) t.page.close()
  const order = new Map(todo.map((t, i) => [t.path, i]))
  visits.sort((a, b) => (order.get(a.path) ?? 0) - (order.get(b.path) ?? 0))
  const withErrors = visits.filter((v) => v.errors.length > 0)
  const withWarnings = visits.filter((v) => v.errors.length === 0 && v.warnings.length > 0)
  const summary = {
    base,
    theme: opts.theme,
    visited: visits.length,
    withErrors: withErrors.length,
    withWarnings: withWarnings.length,
    noFigure: visits.filter((v) => v.figures.length === 0).map((v) => v.path),
  }
  writeFileSync(join(opts.out, 'report.json'), `${JSON.stringify({ summary, visits }, null, 2)}\n`)
  console.log(
    `site-smoke: ${visits.length} pages, ${withErrors.length} with errors, ${withWarnings.length} with warnings; ${join(opts.out, 'report.json')}`,
  )
  for (const v of withErrors) console.log(`  ${v.path}: ${v.errors.join('; ')}`)
  return withErrors.length > 0 ? 1 : 0
}

main().then(
  (code) => process.exit(code),
  (e: unknown) => {
    console.error(e)
    process.exit(1)
  },
)
