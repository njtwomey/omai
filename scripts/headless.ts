/**
 * Headless Chrome for the scripts that open the site: start Chrome on a temporary profile, drive its tabs over the
 * DevTools protocol with Node's WebSocket (no dependency), and build and serve the site with `vite preview` when no
 * running server is given. `scripts/thumbs.ts` (the gallery thumbnails) and `scripts/site-smoke.ts` (the browser
 * check of the site's pages) share it. Everything it starts is stopped, and its temporary folders removed, when the
 * process exits.
 */
import { type ChildProcess, spawn, spawnSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

const ROOT = join(import.meta.dirname, '..')
/** The site's folder. */
export const SITE: string = join(ROOT, 'apps/site')
const CHROME = process.env['CHROME'] ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'

const cleanups: (() => void)[] = []
process.on('exit', () => {
  for (const f of cleanups.splice(0)) f()
})
process.on('SIGINT', () => process.exit(130))
process.on('SIGTERM', () => process.exit(143))

/** Remove a temporary folder, ignoring a failure (Chrome may still be writing to its profile as it exits). */
function remove(dir: string): void {
  try {
    rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 })
  } catch {
    // the system clears the temporary directory
  }
}

/** Resolves after `ms`. */
export const sleep = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms))

/** Wait until `url` answers with a success, or throw after `ms`. */
export async function waitFor(url: string, ms: number): Promise<void> {
  const end = Date.now() + ms
  while (Date.now() < end) {
    try {
      if ((await fetch(url)).ok) return
    } catch {
      // not up yet
    }
    await sleep(250)
  }
  throw new Error(`${url} did not come up in ${ms} ms`)
}

/** Open a WebSocket. */
async function connect(url: string): Promise<WebSocket> {
  const socket = new WebSocket(url)
  await new Promise<void>((resolve, reject) => {
    socket.addEventListener('open', () => resolve())
    socket.addEventListener('error', () => reject(new Error('could not connect to Chrome')))
  })
  return socket
}

/** A DevTools event: its method (`Runtime.exceptionThrown`) and parameters. */
export interface DevToolsEvent {
  readonly method: string
  readonly params: Record<string, unknown>
}

/** A DevTools connection to one page. */
export class Page {
  private id = 0
  private readonly waiting = new Map<number, (r: unknown) => void>()
  private readonly listeners: ((e: DevToolsEvent) => void)[] = []
  private readonly socket: WebSocket
  private readonly targetId: string
  private readonly port: number
  private constructor(socket: WebSocket, port: number, targetId: string) {
    this.socket = socket
    this.port = port
    this.targetId = targetId
    socket.addEventListener('message', (e) => {
      const m = JSON.parse(String(e.data)) as {
        id?: number
        method?: string
        params?: Record<string, unknown>
        result?: unknown
        error?: { message: string }
      }
      if (m.id === undefined) {
        if (m.method !== undefined) for (const f of this.listeners) f({ method: m.method, params: m.params ?? {} })
        return
      }
      const done = this.waiting.get(m.id)
      this.waiting.delete(m.id)
      done?.(m.error === undefined ? m.result : { error: m.error.message })
    })
  }
  /** A tab in a window of its own: tabs sharing a window are hidden but one, and a hidden page stops animating. */
  static async open(port: number): Promise<Page> {
    const version = (await (await fetch(`http://127.0.0.1:${port}/json/version`)).json()) as {
      webSocketDebuggerUrl: string
    }
    const browser = await connect(version.webSocketDebuggerUrl)
    const made = await new Promise<string>((resolve, reject) => {
      browser.addEventListener('message', (e) => {
        const m = JSON.parse(String(e.data)) as { result?: { targetId: string }; error?: { message: string } }
        if (m.result !== undefined) resolve(m.result.targetId)
        else reject(new Error(m.error?.message ?? 'could not open a window'))
      })
      browser.send(
        JSON.stringify({ id: 1, method: 'Target.createTarget', params: { url: 'about:blank', newWindow: true } }),
      )
    })
    browser.close()
    return new Page(await connect(`ws://127.0.0.1:${port}/devtools/page/${made}`), port, made)
  }
  /** Call `f` with every event the page sends (once its domain is enabled: `Runtime.enable`, `Network.enable`). */
  on(f: (e: DevToolsEvent) => void): void {
    this.listeners.push(f)
  }
  /** Send a command; rejects if Chrome has not answered in 30 s (a page stuck in a long script never does). */
  send(method: string, params: object = {}): Promise<Record<string, unknown>> {
    const id = ++this.id
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.waiting.delete(id)
        reject(new Error(`${method} timed out`))
      }, 30_000)
      this.waiting.set(id, (r) => {
        clearTimeout(timer)
        resolve(r as Record<string, unknown>)
      })
      this.socket.send(JSON.stringify({ id, method, params }))
    })
  }
  /** Evaluate an expression in the page and return its value. */
  async eval<T>(expression: string): Promise<T | undefined> {
    const r = (await this.send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true })) as {
      result?: { value?: T }
    }
    return r.result?.value
  }
  /** Close the connection and the tab (a tab stuck in a script is dropped with it). */
  close(): void {
    this.socket.close()
    fetch(`http://127.0.0.1:${this.port}/json/close/${this.targetId}`).catch(() => undefined)
  }
}

/**
 * Start headless Chrome on a temporary profile with a window of `width` x `height`; returns its DevTools port. It is
 * killed, and the profile removed, when the process exits.
 */
export async function launchChrome(width: number, height: number): Promise<number> {
  const profile = mkdtempSync(join(tmpdir(), 'omai-chrome-'))
  const chrome: ChildProcess = spawn(
    CHROME,
    [
      '--headless=new',
      '--remote-debugging-port=0',
      `--user-data-dir=${profile}`,
      '--hide-scrollbars',
      '--no-first-run',
      '--disable-gpu-vsync',
      '--disable-background-timer-throttling',
      '--disable-renderer-backgrounding',
      '--disable-backgrounding-occluded-windows',
      `--window-size=${width},${height}`,
      'about:blank',
    ],
    { stdio: 'ignore' },
  )
  cleanups.push(() => {
    chrome.kill('SIGKILL')
    remove(profile)
  })
  const portFile = join(profile, 'DevToolsActivePort')
  for (let i = 0; i < 100; i++) {
    await sleep(200)
    try {
      const port = Number(readFileSync(portFile, 'utf8').split('\n')[0])
      if (port > 0) return port
    } catch {
      // not written yet
    }
  }
  throw new Error('Chrome did not start')
}

/** Open a tab with a window of `width` x `height` at device scale 1. */
export async function openPage(port: number, width: number, height: number): Promise<Page> {
  const p = await Page.open(port)
  await p.send('Page.enable')
  await p.send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false })
  return p
}

/**
 * Build the site into a temporary folder and serve it with `vite preview` on `port`; returns its address. The server
 * is stopped and the folder removed when the process exits. `label` names the caller in what it prints.
 */
export async function serveBuild(port: number, label: string): Promise<string> {
  const node = process.execPath
  const run = (args: string[], what: string): void => {
    const r = spawnSync(node, args, { cwd: SITE, encoding: 'utf8' })
    if (r.status !== 0) throw new Error(`${what} failed:\n${r.stdout}\n${r.stderr}`)
  }
  const built = mkdtempSync(join(tmpdir(), 'omai-site-'))
  const viteBin = join(SITE, 'node_modules/vite/bin/vite.js')
  console.log(`${label}: building the site`)
  run([join(SITE, 'plugins/build-docs.ts'), '--if-stale'], 'the docs catalogue')
  run([viteBin, 'build', '--outDir', built, '--emptyOutDir'], 'the site build')
  const vite = spawn(node, [viteBin, 'preview', '--outDir', built, '--port', String(port), '--strictPort'], {
    cwd: SITE,
    stdio: 'ignore',
  })
  cleanups.push(() => {
    vite.kill('SIGTERM')
    remove(built)
  })
  const base = `http://localhost:${port}`
  await waitFor(`${base}/`, 30_000)
  return base
}
