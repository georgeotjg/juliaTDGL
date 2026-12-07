#!/usr/bin/env python3
"""Builds the documentation site of juliaTDGL from the page fragments in src/.

Each fragment starts with one comment line:
    <!-- file: NAME.html | nav: LABEL | title: TITLE | sections: id|Label;id|Label -->
and the rest is the body of the page. This script wraps every body in the same header, side bar (with the sections of the
open page), folding menu for phones, previous/next links and footer, and writes NAME.html next to it. The pages, style.css
and img/ can be used as a static documentation site.
    python3 build.py
"""
import html, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERSION = "2.2.0"
REPO = "https://github.com/georgeotjg/juliaTDGL"
MATHJAX = "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"   # a fixed version

def read_pages():
    pages = []
    for f in sorted((HERE / "src").glob("*.html")):
        text = f.read_text()
        m = re.match(r"<!--(.*?)-->\n", text, re.S)
        if not m:
            raise SystemExit(f"{f.name}: no header comment")
        raw = m.group(1)
        def field(k):
            q = re.search(k + r":\s*(.*?)\s*(?:\| (?:file|nav|title|sections):|$)", raw)
            if q is None:
                raise SystemExit(f"{f.name}: the header comment has no '{k}:' field")
            return q.group(1)
        meta = {"file": field("file"), "nav": field("nav"), "title": field("title")}
        sec_raw = raw.split("sections:", 1)[1].strip() if "sections:" in raw else ""
        sections = [tuple(x.split("|", 1)) for x in sec_raw.split(";") if x.strip()]
        body = text[m.end():]
        # <!--svg:img/NAME.svg--> is replaced by the SVG itself, so that its currentColor follows the theme (an <img> would not)
        body = re.sub(r"<!--svg:([\w/.-]+)-->", lambda q: re.sub(r"^<\?xml[^>]*>\s*", "", (HERE / q.group(1)).read_text()).strip(), body)
        pages.append(dict(file=meta["file"], nav=meta["nav"], title=meta["title"], sections=sections, body=body))
    return pages

def nav(pages, here, sub=False):
    """The pages; with sub (the phone menu) the sections of the open page under it."""
    out = ["<ul>"]
    for p in pages:
        cls = ' class="here"' if p["file"] == here["file"] else ""
        out.append(f'<li{cls}><a href="{p["file"]}">{html.escape(p["nav"])}</a>')
        if sub and p["file"] == here["file"] and p["sections"]:
            out.append('<ul class="sub">' + "".join(f'<li><a href="#{i}">{html.escape(l)}</a></li>' for i, l in p["sections"]) + "</ul>")
        out.append("</li>")
    out.append("</ul>")
    return "\n".join(out)

def toc(p):
    """The right-hand index of the open page: its sections, the one being read lit as the page scrolls."""
    if not p["sections"]:
        return ""
    items = "".join(f'<li><a href="#{i}">{html.escape(l)}</a></li>' for i, l in p["sections"])
    return f'<aside class="toc" aria-label="On this page"><p>On this page</p><ul>{items}</ul></aside>'

# the wordmark inline, so that its colours follow the page's theme (an <img> follows only the system's, and the switch would
# leave a dark "julia" on a dark page): its own colour rules are dropped and style.css colours .k and .b
WORDMARK = re.sub(r"<style>.*?</style>", "", re.sub(r"^<\?xml[^>]*>\s*", "", (HERE / "img" / "logo-wordmark.svg").read_text()), flags=re.S).strip()
WORDMARK = WORDMARK.replace('aria-labelledby="t"', 'class="wm" aria-labelledby="wm-t"').replace('<title id="t">', '<title id="wm-t">')

# the theme switch: system → light → dark, remembered by the browser (the page renders without it)
THEME = """<script>
(() => {
  const b = document.getElementById('theme'), root = document.documentElement, order = ['', 'light', 'dark'];
  const show = () => { const t = root.dataset.theme || ''; b.textContent = t === 'light' ? '☀' : t === 'dark' ? '☾' : '◐';
                       b.title = 'Theme: ' + (t || 'system') + ' (click to change)'; };
  b.addEventListener('click', () => {
    const t = order[(order.indexOf(root.dataset.theme || '') + 1) % order.length];
    if (t) root.dataset.theme = t; else delete root.dataset.theme;
    try { t ? localStorage.setItem('theme', t) : localStorage.removeItem('theme'); } catch (e) {}
    show();
  });
  show();
})();
</script>"""

# the section being read: the last heading of the index whose top has passed below the header
SCROLLSPY = """<script>
(() => {
  const links = [...document.querySelectorAll('aside.toc a')]; if (!links.length) return;
  const heads = links.map(a => document.getElementById(a.hash.slice(1))).filter(Boolean);
  const lit = () => {
    let cur = heads[0];
    for (const h of heads) if (h.getBoundingClientRect().top < 120) cur = h;
    if (innerHeight + scrollY >= document.body.scrollHeight - 4) cur = heads[heads.length - 1];
    links.forEach(a => a.classList.toggle('on', a.hash === '#' + cur.id));
  };
  addEventListener('scroll', lit, { passive: true }); addEventListener('resize', lit); lit();
})();
</script>"""

def page(pages, k):
    version = VERSION
    description = "Three-dimensional multiband superconducting dynamics in Julia."
    p = pages[k]
    prev = pages[k - 1] if k > 0 else None
    nxt = pages[k + 1] if k + 1 < len(pages) else None
    pn = ('<div class="pn">'
          + (f'<a href="{prev["file"]}">← {html.escape(prev["nav"])}</a>' if prev else "<span></span>")
          + (f'<a href="{nxt["file"]}">{html.escape(nxt["nav"])} →</a>' if nxt else "<span></span>")
          + "</div>")
    title = "juliaTDGL" if p["file"] == "index.html" else f'{p["title"]} · juliaTDGL'
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<meta name="description" content="{description}">
<link rel="icon" href="img/favicon.svg" type="image/svg+xml">
<link rel="stylesheet" href="style.css">
<script>try {{ const t = localStorage.getItem('theme'); if (t) document.documentElement.dataset.theme = t; }} catch (e) {{}}</script>
<script>window.MathJax = {{ tex: {{ inlineMath: [['\\\\(', '\\\\)']], displayMath: [['\\\\[', '\\\\]']] }}, chtml: {{ displayAlign: 'left' }} }};</script>
<script defer src="{MATHJAX}"></script>
</head>
<body>
<header class="top">
<a class="name" href="index.html">{WORDMARK}</a><span class="ver">{version}</span>
<button class="theme" id="theme" type="button" title="Theme: system, light or dark">◐</button>
<a class="gh" href="{REPO}">GitHub</a>
</header>
<details class="menu"><summary>Contents</summary>
{nav(pages, p, sub=True)}
</details>
<div class="wrap">
<nav class="side" aria-label="Contents">
{nav(pages, p)}
</nav>
<main><article>
{p["body"].strip()}
{pn}
</article></main>
{toc(p)}
</div>
<footer>© 2026 Jorge Alfredo Robles Calderón · Universidad Nacional de Colombia · MIT License · <a href="{REPO}">{REPO.replace("https://", "")}</a></footer>
{THEME}
{SCROLLSPY if p["sections"] else ""}
</body>
</html>
"""

def main():
    pages = read_pages()
    files = [p["file"] for p in pages]
    if len(set(files)) != len(files):
        raise SystemExit("two fragments write the same page")
    for k, p in enumerate(pages):
        (HERE / p["file"]).write_text(page(pages, k))
    # check: every local link and image exists, every anchor of the side bar is in its page
    bad = []
    for p in pages:
        text = (HERE / p["file"]).read_text()
        for ref in re.findall(r'(?:href|src)="([^"#:]+)(?:#[^"]*)?"', text):
            # (img/ in the public docs/ is this img/ plus documentacion/publico/img/, which exportar.sh copies too)
            if not (HERE / ref).is_file():
                bad.append(f"{p['file']}: missing {ref}")
        for i, _ in p["sections"]:
            if f'id="{i}"' not in text:
                bad.append(f"{p['file']}: no anchor {i}")
    for f in files:
        text = (HERE / f).read_text()
        for page_, anchor in re.findall(r'href="([\w.-]*\.html)?#([\w-]+)"', text):
            target = (HERE / page_).read_text() if page_ else text
            if f'id="{anchor}"' not in target:
                bad.append(f"{f}: broken anchor {page_}#{anchor}")
    print(f"{len(pages)} pages written")
    if bad:
        raise SystemExit("\n".join(bad))

if __name__ == "__main__":
    main()
