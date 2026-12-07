"""Keep catalog.bin in step with the Google Drive photo archive.

Decrypts catalog.bin with ALBUM_PASSWORD, re-reads every album folder from Drive (public
"anyone with the link" folders, read through drive.google.com/embeddedfolderview, no API key),
adds new photos/videos, drops deleted ones, and adds new album folders that appear next to
existing albums (e.g. a new event folder inside the year folder). Writes catalog.bin only when
something really changed. Exit code 0 always; prints a short summary.

Usage: ALBUM_PASSWORD=... python tools/sync_catalog.py [site_dir]
"""
import os, sys, json, re, html, time, hashlib, collections, urllib.request, concurrent.futures as cf
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

ROOT = os.environ.get('ALBUM_ROOT', '1Tld4NVddpbZ_9aJI6i6zZFPYkAm9wj5U')  # ארכיון תמונות - ישיבה גבוהה
MAX_DEPTH = 4
IMG = {'jpeg', 'jpg', 'png', 'webp', 'heic', 'heif', 'gif'}
VID = {'mp4', 'quicktime', 'x-msvideo', 'webm', '3gpp', 'x-matroska', 'mpeg', 'x-m4v'}

SITE = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..'))
pw = os.environ['ALBUM_PASSWORD'].strip()
salt = open(os.path.join(SITE, 'salt.bin'), 'rb').read()
KEY = hashlib.pbkdf2_hmac('sha256', pw.encode('utf8'), salt, 200000, 32)


def dec(name):
    b = open(os.path.join(SITE, name), 'rb').read()
    return json.loads(AESGCM(KEY).decrypt(b[:12], b[12:], None))


def enc(obj, name):
    d = json.dumps(obj, ensure_ascii=False, separators=(',', ':')).encode('utf8')
    iv = os.urandom(12)
    open(os.path.join(SITE, name), 'wb').write(iv + AESGCM(KEY).encrypt(iv, d, None))


_cache = {}
def ls(fid):
    """Children of a public folder: [{'id','t','folder','kind'}] or None if the folder could not be read."""
    if fid in _cache: return _cache[fid]
    res = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(f'https://drive.google.com/embeddedfolderview?id={fid}',
                                         headers={'User-Agent': 'Mozilla/5.0', 'Accept-Language': 'he'})
            h = urllib.request.urlopen(req, timeout=40).read().decode('utf8', 'replace')
            if 'flip-entries' not in h and 'flip-entry' not in h: raise ValueError('not a folder page')
            res = []
            for s in h.split('class="flip-entry"')[1:]:
                m = re.search(r'id="entry-([\w-]+)"', s)
                if not m: continue
                href = (re.search(r'href="([^"]+)"', s) or [None, ''])[1]
                icon = (re.search(r'flip-entry-list-icon"><img src="([^"]+)"', s) or [None, ''])[1]
                t = (re.search(r'flip-entry-title">([^<]*)<', s) or [None, ''])[1]
                kind = icon.rsplit('/', 1)[-1].lower() if icon else ''
                folder = '/drive/folders/' in href
                res.append({'id': m[1], 't': html.unescape(t).strip(), 'folder': folder,
                            'kind': 'folder' if folder else ('img' if kind in IMG else 'vid' if kind in VID else 'other')})
            break
        except Exception as e:
            time.sleep(2 + attempt * 3)
    _cache[fid] = res
    return res


def media(items, everything=False):
    if everything: return [[x['id'], 0] for x in items if not x['folder']]
    return [[x['id'], 1] if x['kind'] == 'vid' else [x['id'], 0] for x in items if x['kind'] in ('img', 'vid')]


def media_recursive(fid, depth=0, everything=False):
    items = ls(fid)
    if items is None: return None
    out = media(items, everything)
    if depth < 3:
        for x in items:
            if x['folder']:
                sub = media_recursive(x['id'], depth + 1, everything)
                if sub: out += sub
    return out


A = dec('catalog.bin')
print(f'{len(A)} albums in catalog; album fields: {sorted({k for a in A for k in a})}')
known = {a['id']: a for a in A}

# ---- 1. map the archive: who is the parent of each known album ----
parent_of, children = {}, {}
frontier = [(ROOT, 0)]
while frontier:
    nxt = []
    with cf.ThreadPoolExecutor(6) as ex:
        for (fid, d), items in zip(frontier, ex.map(lambda p: ls(p[0]), frontier)):
            if items is None: continue
            children[fid] = items
            for x in items:
                if not x['folder']: continue
                parent_of.setdefault(x['id'], fid)
                if x['id'] not in known and d + 1 < MAX_DEPTH: nxt.append((x['id'], d + 1))
    frontier = nxt
parents = collections.defaultdict(list)
for a in A:
    if a['id'] in parent_of: parents[parent_of[a['id']]].append(a)
print(f'{len(parents)} folders hold albums; {sum(len(v) for v in parents.values())} of {len(A)} albums located')

changed = False
# ---- 2. refresh existing albums ----
def refresh(a):
    old = a['f']; old_ids = {f[0] for f in old}
    direct = ls(a['id'])
    if direct is None: return None  # Drive unreachable for this folder: keep as is
    cur, present = media(direct), {f[0] for f in media(direct, True)}
    if old_ids and len(old_ids & present) < 0.9 * len(old_ids) and any(x['folder'] for x in direct):
        R, RA = media_recursive(a['id']), media_recursive(a['id'], everything=True)
        if R is not None and RA is not None: cur, present = R, {f[0] for f in RA}
    if old_ids and len(old_ids & present) < 0.5 * len(old_ids):
        return None  # looks like a partial read: never wipe an album
    kept = [f for f in old if f[0] in present]  # a file leaves the album only when it is gone from Drive
    added = [f for f in cur if f[0] not in old_ids]
    nf = kept + added
    return nf if nf != old else None

with cf.ThreadPoolExecutor(6) as ex:
    for a, nf in zip(A, ex.map(refresh, A)):
        if nf is not None:
            print(f'  updated: {a["t"]}  {len(a["f"])} -> {len(nf)}')
            a['f'] = nf; changed = True

# ---- 3. new album folders next to existing albums ----
def majority(vals):
    vals = [v for v in vals if v]
    return collections.Counter(vals).most_common(1)[0][0] if vals else ''

for p, sibs in parents.items():
    for x in children.get(p, []):
        if not x['folder'] or x['id'] in known: continue
        items = ls(x['id'])
        if items is None: continue
        f = media(items)
        if not f and any(i['folder'] for i in items): f = media_recursive(x['id']) or []
        if not f: continue
        album = {k: majority([s.get(k) for s in sibs]) for k in ('y', 'c') if any(k in s for s in sibs)}
        album = {'id': x['id'], 't': x['t'], **album, 'f': f}
        A.insert(A.index(sibs[0]), album); known[x['id']] = album
        print(f'  new album: {x["t"]} ({len(f)} items)'); changed = True

if changed:
    enc(A, 'catalog.bin'); print('catalog.bin updated')
else:
    print('no changes')
