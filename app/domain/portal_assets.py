"""Combine the portal's local assets in order, with content-addressed caching."""

import hashlib
import re
from pathlib import Path
from urllib.parse import urlsplit


class PortalAssets:
    def __init__(self, root, *, watch_mtime=True):
        self.root = Path(root)
        self.watch_mtime = bool(watch_mtime)
        self.bundles = {}
        self._versions = {}

    def _file(self, url):
        path = urlsplit(url).path
        if not path.startswith('/static/'):
            raise ValueError('Portal assets must be local static files')
        result = (self.root / path.lstrip('/')).resolve()
        if not result.is_relative_to((self.root / 'static').resolve()):
            raise ValueError('Asset outside static directory')
        return result

    def version(self, url):
        path = urlsplit(url).path
        cached = self._versions.get(path)
        if cached is not None and not self.watch_mtime:
            return cached[2]
        file = self._file(url)
        if not file.is_file():
            return path
        st = file.stat()
        sig = (st.st_mtime_ns, st.st_size)
        if cached is not None and cached[0] == sig[0] and cached[1] == sig[1]:
            return cached[2]
        digest = hashlib.sha256(file.read_bytes()).hexdigest()[:16]
        stamped = path + '?h=' + digest
        self._versions[path] = (sig[0], sig[1], stamped)
        return stamped

    def stamp_urls(self, document):
        """Append content-derived SHA-256 query hashes to all local /static/ src & href attributes."""
        return re.sub(
            r'((?:src|href)=")(/static/[^"?]+(?:\?[^" ]*)?)(")',
            lambda m: m[0] if '/portal-assets/' in m[2] else m[1] + self.version(m[2]) + m[3],
            document,
        )

    def _css(self, url, stack=()):
        file = self._file(url)
        if file in stack:
            raise ValueError('Circular portal stylesheet import')
        source = file.read_text(encoding='utf-8')
        source = re.sub(r'@import\s+url\(["\']?(/static/[^)"\']+)["\']?\)\s*;',
                        lambda m: self._css(m[1], (*stack, file)), source)
        return re.sub(r'url\((["\']?)(/static/[^)"\']+)\1\)',
                      lambda m: 'url("' + self.version(m[2]) + '")', source)

    def render(self, document):
        style_pattern = r'<link\b(?=[^>]*\brel="stylesheet")(?=[^>]*\bhref="(/static/[^"]+)")[^>]*>'
        styles = re.findall(style_pattern, document)
        scripts = re.findall(r'<script\s+defer\s+src="(/static/[^"]+)"\s*></script>', document)
        for extension, urls in [('css', styles), ('js', scripts)]:
            if not urls:
                continue
            chunks = [self._css(url) if extension == 'css' else self._file(url).read_text(encoding='utf-8') for url in urls]
            payload = ('\n' if extension == 'css' else '\n;\n').join(chunks).encode('utf-8')
            name = hashlib.sha256(payload).hexdigest()[:20] + '.' + extension
            self.bundles[name] = payload
            tag = (f'<link rel="stylesheet" href="/static/portal-assets/{name}" />' if extension == 'css'
                   else f'<script defer src="/static/portal-assets/{name}"></script>')
            pattern = (style_pattern if extension == 'css'
                       else r'<script\s+defer\s+src="/static/[^"]+"\s*></script>')
            first = True
            def replace(match):
                nonlocal first
                result = tag if first else ''
                first = False
                return result
            document = re.sub(pattern, replace, document)
        # Images preload under the same content version used in the merged CSS.
        return re.sub(r'((?:src|href)=")(/static/[^"?]+(?:\?[^" ]*)?)(")',
                      lambda m: m[0] if '/portal-assets/' in m[2] else m[1] + self.version(m[2]) + m[3], document)
