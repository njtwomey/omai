#!/usr/bin/env python3
# Independent check: reads only the output files and the inventory. Writes toc/methods.paths.txt.
import re, collections, glob, os
RC = '/Users/nialltwomey/workspace/whitebox-js/.scratch/side-quests/rust-core'
DOMAINS = ['learn','linear','gam','kernels','kernel-methods','svm','gp','trees','ensembles','rules','patterns','cluster','mixture','decomposition','manifold','covariance','anomaly','survival','embedding','nn','fields','signal','timeseries','dynamics','stochastic','systems']
MINE = ('methods/learn/','methods/nn/','methods/time/','base/functional/')
ok = True
xref = {l.split('\t')[0] for l in open(f'{RC}/map/_xref-learn.tsv') if l.strip() and not l.startswith('#')}
allmods = set()
tot = 0
for d in DOMAINS:
    inv = [l.split('\t')[0] for l in open(f'{RC}/inventory/{d}.tsv') if l.strip()]
    want = set(inv) - (xref if d == 'learn' else set())
    rows = [l.rstrip('\n').split('\t') for l in open(f'{RC}/map/{d}.tsv') if l.strip()]
    have = [r[0] for r in rows]
    bad_cols = [r for r in rows if len(r) != 4]
    dup = [k for k, c in collections.Counter(have).items() if c > 1]
    miss = want - set(have); extra = set(have) - want
    acts = {r[2] for r in rows}
    print(f'{d:15s} inventory {len(inv):3d} want {len(want):3d} mapped {len(have):3d} dup {len(dup)} missing {len(miss)} extra {len(extra)} badcols {len(bad_cols)}')
    if dup or miss or extra or bad_cols or not acts <= {'port','merge-into-owner','split','new-shape','drop','host-side'}: ok = False
    tot += len(have)
    for r in rows:
        if r[1] != '-':
            for m in r[1].split(';'): allmods.add(m)
print('files mapped', tot)
# rebuild the tree paths from the toc
text = open(f'{RC}/toc/methods.md').read().split('\n')
paths = set(); folders = set()
i = 0
while i < len(text):
    if text[i].startswith('```') and i + 1 < len(text) and re.match(r'^[a-z_/]+/$', text[i+1]) and text[i+1].count('/') >= 3:
        root = text[i+1].rstrip('/')
        stack = [root]
        j = i + 2
        while j < len(text) and not text[j].startswith('```'):
            line = text[j]
            m = re.match(r'^( *)(\S+)', line)
            depth = len(m.group(1)) // 2   # root children are at 2 spaces
            name = m.group(2)
            stack = stack[:depth]
            if name.endswith('/'):
                stack.append(name.rstrip('/')); folders.add('/'.join(stack))
            else:
                paths.add('/'.join(stack + [name]))
            j += 1
        i = j
    i += 1
mine = {m for m in allmods if m.startswith(MINE)}
print('modules in the toc', len(paths), ' module paths used by the maps in my tier', len(mine))
print('used by maps but not in toc:', sorted(mine - paths)[:10])
print('in toc but unused by maps (NEW, loss, others):', len(paths - mine))
others_used = set()
for f in glob.glob(f'{RC}/map/*.tsv'):
    b = os.path.basename(f)
    if b.startswith('_') or b[:-4] in DOMAINS: continue
    for l in open(f):
        p = l.rstrip('\n').split('\t')
        if len(p) > 1:
            for m in p[1].split(';'):
                if m.startswith(MINE): others_used.add(m)
alias = {'methods/learn/linear/glm/fit.rs':'methods/learn/linear/core/objective.rs','methods/learn/decomposition/completion.rs':'methods/learn/decomposition/factor/completion.rs'}
oth = {alias.get(m, m) for m in others_used}
print('modules placed by other agents:', len(others_used), 'missing from toc:', sorted(oth - paths))
unexpl = sorted(paths - mine - oth)
print('toc modules with no map source:', len(unexpl), unexpl)
if (mine - paths) or (oth - paths): ok = False
open(f'{RC}/toc/methods.paths.txt', 'w').write('\n'.join(sorted(paths)) + '\n')
print('OK' if ok else 'FAIL')
