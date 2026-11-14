#!/usr/bin/env python3
"""Reads the .dat files, checks completeness, writes map/<domain>.tsv and toc/methods.md."""
import glob, os, re, sys, collections

RC = '/Users/nialltwomey/workspace/whitebox-js/.scratch/side-quests/rust-core'
MT = os.path.dirname(os.path.abspath(__file__))
DOMAINS = ['learn','linear','gam','kernels','kernel-methods','svm','gp','trees','ensembles','rules','patterns','cluster',
           'mixture','decomposition','manifold','covariance','anomaly','survival','embedding','nn','fields','signal',
           'timeseries','dynamics','stochastic','systems']
MINE_PREFIX = ('methods/learn/','methods/nn/','methods/time/','base/functional/')
ALIAS = {'methods/learn/linear/glm/fit.rs': 'methods/learn/linear/core/objective.rs',
         'methods/learn/decomposition/completion.rs': 'methods/learn/decomposition/factor/completion.rs'}
ACTIONS = {'port','merge-into-owner','split','new-shape','drop','host-side'}

errors = []
def err(m): errors.append(m)

# ---- inventory
inv = {}
for d in DOMAINS:
    inv[d] = [l.split('\t')[0] for l in open(f'{RC}/inventory/{d}.tsv').read().splitlines() if l.strip()]
xref = set()
for l in open(f'{RC}/map/_xref-learn.tsv').read().splitlines():
    if l.strip() and not l.startswith('#'):
        xref.add(l.split('\t')[0])
expected = {d: set(v) for d, v in inv.items()}
expected['learn'] -= xref

# ---- dat files
D, M, T = [], [], []
for f in sorted(glob.glob(MT + '/*.dat')):
    for n, line in enumerate(open(f).read().splitlines(), 1):
        if not line.strip() or line.startswith('#'): continue
        parts = [p.strip() for p in line.split('|')]
        k = parts[0]
        if k == 'D':
            D.append((parts[1], parts[2]))
        elif k == 'M':
            path, purpose = parts[1], parts[2]
            flags = parts[3] if len(parts) > 3 else ''
            M.append((path, purpose, [x.strip() for x in flags.split(';') if x.strip()]))
        elif k == 'T':
            if len(parts) < 5: err(f'{os.path.basename(f)}:{n}: T needs 5 fields: {line[:80]}'); continue
            T.append((parts[1], parts[2], parts[3], '|'.join(parts[4:]).strip(), os.path.basename(f)))
        elif k == 'X':
            pass
        else:
            err(f'{os.path.basename(f)}:{n}: unknown kind {k}')

# hints for ode/pde/windows
for l in open(f'{RC}/map/_hints-for-other-agents.tsv').read().splitlines():
    if l.startswith('#') or not l.strip(): continue
    p = l.split('\t')
    if p[0].startswith(('dynamics/ode/','dynamics/pde/','signal/windows/')):
        T.append((p[0], p[1], p[2], p[3] if len(p) > 3 else '', 'hints'))

# ---- check T vs inventory
bydom = collections.defaultdict(list)
seen = collections.Counter()
for ts, rust, act, note, src in T:
    seen[ts] += 1
    dom = ts.split('/')[0]
    if dom not in DOMAINS: err(f'{src}: ts {ts} not in my domains'); continue
    if act not in ACTIONS: err(f'{src}: bad action {act} for {ts}')
    if rust != '-' and act in ('drop','host-side'): err(f'{ts}: {act} with a module')
    if rust == '-' and act not in ('drop','host-side'): err(f'{ts}: no module but action {act}')
    if act == 'split' and ';' not in rust: err(f'{ts}: split with one piece')
    if act == 'drop' and not note: err(f'{ts}: drop without reason')
    bydom[dom].append((ts, rust, act, note))
for ts, c in seen.items():
    if c > 1: err(f'duplicate map entry {ts} x{c}')
for d in DOMAINS:
    have = {t[0] for t in bydom[d]}
    miss = expected[d] - have
    extra = have - set(inv[d])
    if miss: err(f'{d}: missing {sorted(miss)[:6]} ({len(miss)})')
    if extra: err(f'{d}: not in inventory {sorted(extra)[:6]}')
    if d == 'learn':
        bad = have & xref
        if bad: err(f'learn: files owned by workbench: {sorted(bad)}')

# ---- modules
mpaths = [m[0] for m in M]
if len(set(mpaths)) != len(mpaths):
    for p, c in collections.Counter(mpaths).items():
        if c > 1: err(f'duplicate module {p}')
mset = set(mpaths)
dset = {d[0] for d in D}
for ts, rust, act, note, src in T:
    if rust == '-': continue
    for r in rust.split(';'):
        if r.startswith(MINE_PREFIX) and r not in mset:
            err(f'{ts}: module {r} not in the toc')

# other agents' placements into my tier
others = collections.defaultdict(list)   # module -> [(domain, ts)]
for f in glob.glob(RC + '/map/*.tsv'):
    b = os.path.basename(f)
    if b.startswith('_'):
        continue
    dom = b[:-4]
    if dom in DOMAINS: continue
    for l in open(f).read().splitlines():
        p = l.split('\t')
        if len(p) < 2: continue
        for r in p[1].split(';'):
            r = ALIAS.get(r, r)
            if r.startswith(MINE_PREFIX):
                others[r].append((dom, p[0]))
for r in others:
    if r not in mset: err(f'other agent places a file in {r}: not in my toc')
# hints file (placements outside my own maps) already counted via map files

# counts
own = collections.defaultdict(list)
for ts, rust, act, note, src in T:
    if rust == '-': continue
    pieces = rust.split(';')
    for r in pieces:
        own[r].append((ts, act, len(pieces)))
for path, purpose, flags in M:
    if not own[path] and not others[path] and 'NEW' not in flags and not any(x.startswith('x=') for x in flags):
        err(f'module without a source: {path}')
for d in dset:
    if not any(p.startswith(d) for p in mpaths): err(f'empty folder {d}')

def tree(root):
    lines = []
    entries = [('D', p, pu, []) for p, pu in D if p.startswith(root + '/')]
    mods = [('M', p, pu, fl) for p, pu, fl in M if p.startswith(root + '/')]
    # keep file order: rebuild from the original sequence
    seq = []
    return None

def fmt_count(path, flags):
    parts = []
    xs = [f[2:] for f in flags if f.startswith('x=')]
    n = len({t for t, a, k in own[path]})
    merged = sum(1 for t, a, k in own[path] if a == 'merge-into-owner' and k == 1)
    if n:
        s = f'{n} ts file' + ('s' if n != 1 else '')
        if merged: s += f', {merged} merged'
        parts.append(s)
    o = others.get(path, [])
    if o:
        src = sorted({d for d, t in o})
        parts.append(f'+{len(o)} via ' + '/'.join(src))
    if 'NEW' in flags and not n and not o: parts.append('NEW')
    elif 'NEW' in flags: parts.append('NEW')
    for x in xs: parts.append(x.replace('losses/', 'from losses/'))
    if 'core-1' in flags: parts.append('core-1')
    return '[' + '; '.join(parts) + ']' if parts else ''

# sequence of D and M in file order for the tree builder
seq = []
for f in sorted(glob.glob(MT + '/*.dat')):
    for line in open(f).read().splitlines():
        if line.startswith(('D |', 'M |')):
            parts = [p.strip() for p in line.split('|')]
            seq.append(parts)

def make_tree(root):
    out = []
    for parts in seq:
        k, path = parts[0], parts[1]
        if not path.startswith(root + '/'): continue
        rel = path[len(root) + 1:].rstrip('/')
        segs = rel.split('/')
        depth = len(segs) - 1
        # parent folders must exist
        if depth:
            for i in range(1, depth + 1):
                par = root + '/' + '/'.join(segs[:i]) + '/'
                if par not in dset: err(f'missing folder line {par}')
        ind = '  ' * depth
        if k == 'D':
            out.append(f'{ind}{segs[-1]}/  {parts[2]}')
        else:
            flags = [x.strip() for x in (parts[3] if len(parts) > 3 else '').split(';') if x.strip()]
            c = fmt_count(path, flags)
            out.append(f'{ind}{segs[-1]}  {parts[2]}  {c}'.rstrip())
    return out

# ---- per-domain map files
if '--no-write' not in sys.argv:
    for d in DOMAINS:
        rows = sorted(bydom[d], key=lambda r: r[0])
        with open(f'{RC}/map/{d}.tsv', 'w') as fh:
            for ts, rust, act, note in rows:
                fh.write(f'{ts}\t{rust}\t{act}\t{note}\n')

# ---- stats
stats = {}
for d in DOMAINS:
    c = collections.Counter(r[2] for r in bydom[d])
    stats[d] = (len(bydom[d]), c)
totals = collections.Counter()
for d in DOMAINS: totals.update(stats[d][1])
crate_roots = []
tpl = open(MT + '/toc.tpl').read()
roots = re.findall(r'@@TREE (\S+)@@', tpl)
def count_modules(root): return sum(1 for p in mpaths if p.startswith(root + '/'))
def count_folders(root): return sum(1 for p in dset if p.startswith(root + '/'))

def repl(m):
    root = m.group(1)
    t = make_tree(root)
    if not t: err(f'empty tree {root}')
    return '```\n' + root + '/\n' + '\n'.join('  ' + x for x in t) + '\n```'
out = re.sub(r'@@TREE (\S+)@@', repl, tpl)

# stats table
rows = []
rows.append('| domain | files | port | merge | split | new-shape | drop | host |')
rows.append('| --- | --- | --- | --- | --- | --- | --- | --- |')
for d in DOMAINS:
    n, c = stats[d]
    rows.append(f"| {d} | {n} | {c['port']} | {c['merge-into-owner']} | {c['split']} | {c['new-shape']} | {c['drop']} | {c['host-side']} |")
n = sum(v[0] for v in stats.values())
rows.append(f"| **all** | **{n}** | {totals['port']} | {totals['merge-into-owner']} | {totals['split']} | {totals['new-shape']} | {totals['drop']} | {totals['host-side']} |")
out = out.replace('@@STATS@@', '\n'.join(rows))
# group counts
def grp(prefix):
    return (len({r for r in roots if r.startswith(prefix)}), sum(1 for p in mpaths if p.startswith(prefix)))
for key, prefix in [('@@G_LEARN@@','methods/learn/'),('@@G_NN@@','methods/nn/'),('@@G_TIME@@','methods/time/'),('@@G_BASE@@','base/functional/')]:
    c, m = grp(prefix)
    out = out.replace(key, f'{c} crates, {m} modules')
out = out.replace('@@TOTAL_FILES@@', str(n))
out = out.replace('@@N_MODULES@@', str(len(mpaths))).replace('@@N_CRATES@@', str(len(roots)))
out = out.replace('@@N_FOLDERS@@', str(len(dset)))
out = out.replace('@@N_NEW@@', str(sum(1 for m in M if 'NEW' in m[2])))
out = out.replace('@@N_CORE1@@', str(sum(1 for m in M if 'core-1' in m[2])))
out = out.replace('@@N_MULTI@@', str(sum(1 for p in mpaths if len({t for t,a,k in own[p]}) >= 2)))

# outside modules
outside = collections.defaultdict(list)
for ts, rust, act, note, src in T:
    if rust == '-': continue
    for r in rust.split(';'):
        if not r.startswith(MINE_PREFIX):
            key = r
            if r.startswith('base/numerics/ode/'): key = 'base/numerics/ode/*'
            if r.startswith('base/numerics/transform/window/'): key = 'base/numerics/transform/window/*'
            outside[key].append(ts)
ol = []
for k in sorted(outside):
    fl = outside[k]
    if len(fl) > 4: lab = f'{len(fl)} files of ' + ' and '.join(sorted({'/'.join(f.split('/')[:2]) for f in fl}))
    else: lab = ', '.join(fl)
    ol.append(f'{k}  <-  {lab}')
out = out.replace('@@OUTSIDE@@', '```\n' + '\n'.join(ol) + '\n```')
dl = []
for ts, rust, act, note, src in sorted(T):
    if act == 'drop' or act == 'host-side':
        dl.append(f'  - `{ts}`: {note}')
out = out.replace('@@DROPS@@', '\n'.join(dl))
out = out.replace('@@N_DROPS@@', str(len(dl)))
out = out.replace('@@N_MERGED@@', str(totals['merge-into-owner']))
out = out.replace('@@N_OTHERFILES@@', str(sum(len(v) for v in others.values())))
if '--no-write' not in sys.argv:
    open(f'{RC}/toc/methods.md', 'w').write(out)

rootset = set(roots)
for p in mpaths:
    if not any(p.startswith(r + '/') for r in rootset): err(f'module outside every crate root: {p}')
for r in rootset:
    if count_modules(r) < 3: err(f'crate with fewer than 3 modules: {r}')
# every module path appears in the toc output
for p in mpaths:
    rel = p.split('/')[-1]
    if rel not in out: err(f'module file name missing in toc: {p}')

print('domains:', n, 'files mapped; modules', len(mpaths), 'folders', len(dset), 'crates', len(roots))
for d in DOMAINS: print(f'  {d:15s} {stats[d][0]:4d} of {len(expected[d])}')
print('actions:', dict(totals))
print('ERRORS', len(errors))
for e in errors[:60]: print(' -', e)
