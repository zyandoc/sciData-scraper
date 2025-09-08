#!/usr/bin/env python3
"""
sciencealert_paper_extractor.py

- Finds the paper link from a ScienceAlert article.
- Follows DOI redirects and stores the final landing URL (publisher) in JSON.
- Extracts full abstracts via head meta (citation_abstract/dc.Description) +
  site-specific (MDPI/Springer) + JSON-LD + generic selectors + guarded fallback.
- If the landing page blocks HTML (403/429) or abstract is missing, falls back to a real
  browser (Playwright/Chromium) and reads ONLY the Abstract container (e.g., #abstract on MDPI).
- If that still fails, falls back to Crossref (by DOI or article title).
- Optional requests caching.
- Flags to force/skip browser fallback, save raw HTML, adjust UA/timeout.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from typing import Optional, List, Tuple
from urllib.parse import urlparse, urljoin

import requests
from requests.exceptions import HTTPError, RequestException
from bs4 import BeautifulSoup, Tag

# ---------------- Config ----------------

DEFAULT_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/125.0.0.0 Safari/537.36"
)

ACADEMIC_DOMAINS = [
    "mdpi.com", "nature.com", "sciencedirect.com", "cell.com",
    "wiley.com", "onlinelibrary.wiley.com", "springer.com", "link.springer.com",
    "pnas.org", "science.org", "aaas.org", "nejm.org", "thelancet.com", "bmj.com",
    "plos.org", "journals.plos.org", "iopscience.iop.org", "frontiersin.org",
    "arxiv.org", "biorxiv.org", "medrxiv.org", "pubs.acs.org", "tandfonline.com",
    "oxfordacademic.com", "cambridge.org", "royalsocietypublishing.org", "jstor.org",
    "rsc.org", "liebertpub.com", "karger.com", "sagepub.com", "elifesciences.org",
    "aps.org", "doi.org",
]

PUBLISHED_IN_HINTS = re.compile(
    r"\b(?:the\s+)?(?:study|research)\s+was\s+published\s+in\b|\bpublished\s+in\b|\bappeared\s+in\b",
    re.IGNORECASE,
)

# ---------------- Data structures ----------------

@dataclass
class ExtractionResult:
    article_url: str
    original_link: Optional[str]
    publisher_url: Optional[str]
    abstract: Optional[str]

# ---------------- Utilities ----------------

def is_doi_url(url: str) -> bool:
    try:
        u = urlparse(url)
        return u.netloc.lower().endswith("doi.org")
    except Exception:
        return False

def extract_doi_from_url(url: str) -> Optional[str]:
    if not is_doi_url(url):
        return None
    path = urlparse(url).path.lstrip("/")
    return path or None

def session_with_cache(enable_cache: bool) -> requests.Session:
    if enable_cache:
        try:
            import requests_cache  # type: ignore
            requests_cache.install_cache("sa_extractor_cache", backend="sqlite", expire_after=60 * 60 * 12)
        except Exception:
            pass
    return requests.Session()

# ---------------- Fetchers ----------------

def fetch_html(url: str, referer: str | None = None, ua: str = DEFAULT_UA, timeout: int = 30) -> BeautifulSoup:
    session = session_with_cache(False)
    headers = {
        "User-Agent": ua,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Cache-Control": "no-cache",
        "Pragma": "no-cache",
    }
    if referer:
        headers["Referer"] = referer

    last_exc = None
    for attempt in range(3):
        try:
            resp = session.get(url, headers=headers, timeout=timeout, allow_redirects=True)
            resp.raise_for_status()
            return BeautifulSoup(resp.text, "lxml")
        except HTTPError as e:
            if resp is not None and resp.status_code in (403, 429) and attempt < 2:
                time.sleep(1.0 + attempt)
                last_exc = e
                continue
            raise
        except RequestException as e:
            last_exc = e
            if attempt < 2:
                time.sleep(0.5 + attempt * 0.5)
                continue
            raise
    if last_exc:
        raise last_exc

def fetch_html_and_final_url(url: str, referer: str | None = None, ua: str = DEFAULT_UA, timeout: int = 30) -> tuple[BeautifulSoup, str, Optional[int]]:
    """
    Fetch page; return soup, final url after redirects, and best-effort status.
    We return soup even for 403/429 so caller can still try parsing.
    """
    session = session_with_cache(False)
    headers = {
        "User-Agent": ua,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Cache-Control": "no-cache",
        "Pragma": "no-cache",
    }
    if referer:
        headers["Referer"] = referer

    last_exc = None
    for attempt in range(3):
        try:
            resp = session.get(url, headers=headers, timeout=timeout, allow_redirects=True)
            final_url = resp.url
            status_code = resp.status_code
            return BeautifulSoup(resp.text, "lxml"), final_url, status_code
        except RequestException as e:
            last_exc = e
            if attempt < 2:
                time.sleep(0.5 + attempt * 0.5)
                continue
            raise
    if last_exc:
        raise last_exc

def resolve_final_url_through_doi(doi_url: str, ua: str = DEFAULT_UA, timeout: int = 20) -> Optional[str]:
    try:
        r = requests.get(doi_url, headers={"User-Agent": ua}, timeout=timeout, allow_redirects=True)
        return r.url
    except Exception:
        return None

# ---------------- Link discovery ----------------

def is_academic_link(href: str) -> bool:
    try:
        host = urlparse(href).netloc.lower()
    except Exception:
        return False
    return any(host.endswith(d) for d in ACADEMIC_DOMAINS)

def is_internal_sciencealert(href: str) -> bool:
    try:
        host = urlparse(href).netloc.lower()
    except Exception:
        return False
    return host.endswith("sciencealert.com") or host == ""

def find_sciencealert_published_link(article_url: str, soup: BeautifulSoup) -> Optional[str]:
    for text_node in soup.find_all(string=PUBLISHED_IN_HINTS):
        container = text_node.parent
        climb = 0
        while container and container.name not in ("p", "div", "section", "article"):
            container = container.parent
            climb += 1
            if climb > 5:
                break
        if not container:
            continue
        anchors = container.find_all("a", href=True)
        best_href = None
        best_score = -10**9
        for a in anchors:
            href = urljoin(article_url, a["href"])
            score = 0
            if is_academic_link(href):
                score += 10
                if "doi.org" in href:
                    score += 2
            if is_internal_sciencealert(href):
                score -= 10
            anchor_text = a.get_text(strip=True) or ""
            if re.match(r"^[A-Z][A-Za-z&\-\s]{2,}$", anchor_text) and len(anchor_text) <= 80:
                score += 1
            if score > best_score:
                best_score = score
                best_href = href
        if best_href and best_score > 0:
            return best_href
    return None

def find_article_body_links(soup: BeautifulSoup) -> List[Tag]:
    candidates = []
    for sel in ["article a[href]", "main a[href]", "div.post-content a[href]", "div.article-body a[href]"]:
        candidates.extend(soup.select(sel))
    if not candidates:
        candidates = soup.find_all("a", href=True)
    seen = set()
    out = []
    for a in candidates:
        href = a.get("href")
        if href not in seen:
            out.append(a)
            seen.add(href)
    return out

def find_paper_link(article_url: str, ua: str = DEFAULT_UA, timeout: int = 30) -> Optional[str]:
    soup = fetch_html(article_url, ua=ua, timeout=timeout)
    if "sciencealert.com" in urlparse(article_url).netloc:
        link = find_sciencealert_published_link(article_url, soup)
        if link:
            return link
    anchors = find_article_body_links(soup)
    candidates: List[Tuple[int, str, Tag]] = []
    for a in anchors:
        href_raw = a.get("href")
        if not href_raw:
            continue
        href = urljoin(article_url, href_raw)
        if is_internal_sciencealert(href):
            if not PUBLISHED_IN_HINTS.search(a.parent.get_text(" ", strip=True) if a.parent else ""):
                continue
        score = 0
        if is_academic_link(href):
            score += 5
        if a.parent and PUBLISHED_IN_HINTS.search(a.parent.get_text(" ", strip=True)):
            score += 5
        anchor_text = (a.get_text(strip=True) or "")
        if len(anchor_text) <= 80 and re.match(r"^[A-Z][A-Za-z&\-\s]{2,}$", anchor_text):
            score += 1
        if any(bad in href for bad in ["facebook.com", "twitter.com", "x.com", "instagram.com", "youtube.com", "reddit.com"]):
            score -= 10
        if score > 0:
            candidates.append((score, href, a))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (-x[0]))
    return candidates[0][1]

# ---------------- Abstract extraction (parsers) ----------------

def get_article_title_from_sciencealert(article_soup: BeautifulSoup) -> Optional[str]:
    h1 = article_soup.find("h1")
    if h1:
        t = h1.get_text(" ", strip=True)
        return t if t else None
    ogt = article_soup.find("meta", property="og:title")
    if ogt and ogt.get("content"):
        return ogt["content"].strip()
    return None

def crossref_lookup_by_title(title: str, ua: str = DEFAULT_UA, timeout: int = 20) -> tuple[Optional[str], Optional[str]]:
    try:
        r = requests.get(
            "https://api.crossref.org/works",
            params={"query.bibliographic": title, "rows": 5},
            headers={"User-Agent": ua},
            timeout=timeout,
        )
        r.raise_for_status()
        data = r.json()
        items = data.get("message", {}).get("items", [])
        if not items:
            return None, None
        best = next((it for it in items if "abstract" in it), items[0])
        doi = best.get("DOI")
        abstract = best.get("abstract")
        if abstract:
            abstract = re.sub(r"</?jats:[^>]+>", " ", abstract)
            abstract = re.sub(r"<[^>]+>", " ", abstract)
            abstract = re.sub(r"\s+", " ", abstract).strip()
        return doi, abstract
    except Exception:
        return None, None

def crossref_lookup_by_doi(doi: str, ua: str = DEFAULT_UA, timeout: int = 20) -> tuple[Optional[str], Optional[str]]:
    try:
        r = requests.get(f"https://api.crossref.org/works/{doi}", headers={"User-Agent": ua}, timeout=timeout)
        r.raise_for_status()
        msg = r.json().get("message", {})
        url = msg.get("URL")
        abstract = msg.get("abstract")
        if abstract:
            abstract = re.sub(r"</?jats:[^>]+>", " ", abstract)
            abstract = re.sub(r"<[^>]+>", " ", abstract)
            abstract = re.sub(r"\s+", " ", abstract).strip()
        return url, abstract
    except Exception:
        return None, None

def extract_meta_citation_abstract(soup: BeautifulSoup) -> Optional[str]:
    """Prefer clean head meta for abstract if present (MDPI & many others)."""
    for name in ("citation_abstract", "dc.Description", "DC.Description", "description"):
        m = soup.find("meta", attrs={"name": name})
        if m and m.get("content"):
            txt = m["content"].strip()
            txt = re.sub(r"^\s*Abstract\s*[:\-\s]*", "", txt, flags=re.I).strip()
            if len(txt) > 20:
                return txt
    return None

def extract_springer_abstract(soup: BeautifulSoup) -> Optional[str]:
    node = soup.select_one('section#Abs1-content') or soup.select_one('section[data-title="Abstract"]')
    if node:
        ps = node.find_all(["p", "div", "span"], recursive=True)
        text = " ".join(p.get_text(" ", strip=True) for p in ps if p.get_text(strip=True))
        text = re.sub(r"^\s*Abstract\s*[:\-\s]*", "", text, flags=re.I).strip()
        if text:
            return text
    return None

def extract_mdpi_abstract(soup: BeautifulSoup) -> Optional[str]:
    # Only the Abstract container
    node = soup.select_one("div#abstract, section#abstract, div.art-abstract")
    if not node:
        return None
    ps = node.select("p")
    if ps:
        parts = []
        for p in ps:
            t = p.get_text(" ", strip=True)
            if not t or t.lower().startswith("keywords"):
                continue
            parts.append(t)
        text = " ".join(parts).strip()
    else:
        text = node.get_text(" ", strip=True)
    text = re.sub(r"^\s*Abstract\s*[:\-\s]*", "", text, flags=re.I).strip()
    if len(text) > 50 and not re.search(r"\.\s", text):
        return None
    return text or None

def extract_jsonld_abstract(soup: BeautifulSoup) -> Optional[str]:
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or "")
        except Exception:
            continue
        candidates = data if isinstance(data, list) else [data]
        for item in candidates:
            try:
                if isinstance(item, dict) and item.get("@type") in ("ScholarlyArticle", "Article"):
                    desc = item.get("description")
                    if desc and len(desc.split()) > 12:
                        return re.sub(r"\s+", " ", desc).strip()
            except Exception:
                continue
    return None

def extract_plos_elsevier_wiley_generic(soup: BeautifulSoup) -> Optional[str]:
    for selector in [
        "section#Abs1-content",
        "section.Abstract",
        "section.article-section__abstract",
        "div.abstract, div.Abstracts",
        "div#abstract, section#abstract",
    ]:
        node = soup.select_one(selector)
        if node:
            text = node.get_text(" ", strip=True)
            text = re.sub(r"^\s*Abstract\s*[:\-\s]*", "", text, flags=re.I)
            text = re.sub(r"\s+", " ", text).strip()
            if text:
                return text
    return None

def extract_header_following(soup: BeautifulSoup) -> Optional[str]:
    stop_text = re.compile(r"^(keywords?|introduction|materials? and methods?|results?|references?)\b", re.I)
    for header_tag in soup.find_all(["h2", "h3", "h4"]):
        if re.match(r"^\s*Abstract\s*$", header_tag.get_text(strip=True), re.I):
            texts: List[str] = []
            sib = header_tag.find_next_sibling()
            while sib:
                if isinstance(sib, Tag):
                    name = sib.name.lower()
                    if name in ("h2", "h3", "h4", "section"):
                        break
                    t = sib.get_text(" ", strip=True)
                    if stop_text.match(t):
                        break
                    texts.append(t)
                sib = sib.find_next_sibling()
                if len(" ".join(texts)) > 2000:
                    break
            joined = " ".join(t for t in texts if t).strip()
            if joined:
                return joined
    return None

def extract_abstract_generic(soup: BeautifulSoup, paper_url: str) -> Optional[str]:
    host = urlparse(paper_url).netloc.lower()

    # 0) Head meta (cleanest if available)
    head_abs = extract_meta_citation_abstract(soup)
    if head_abs:
        return head_abs

    # 1) Site-specific
    if "link.springer.com" in host:
        abs_text = extract_springer_abstract(soup)
        if abs_text:
            return abs_text
    if "mdpi.com" in host:
        abs_text = extract_mdpi_abstract(soup)
        if abs_text:
            return abs_text

    # 2) JSON-LD
    abs_text = extract_jsonld_abstract(soup)
    if abs_text:
        return abs_text

    # 3) Generic selectors
    abs_text = extract_plos_elsevier_wiley_generic(soup)
    if abs_text:
        return abs_text

    # 4) Guarded header-following (disabled for MDPI)
    if "mdpi.com" not in host:
        abs_text = extract_header_following(soup)
        if abs_text:
            return abs_text

    # 5) OpenGraph fallback
    og = soup.find("meta", property="og:description")
    if og and og.get("content"):
        ogd = og["content"].strip()
        if len(ogd.split()) > 8:
            return ogd
    return None

# ---------------- Browser fallback (Playwright) ----------------

def extract_with_browser(url: str, referer: str | None = None, ua: str = DEFAULT_UA, wait_ms: int = 1200) -> tuple[Optional[str], str]:
    """
    Load with Playwright; prefer meta, then JSON-LD, then only #abstract p; avoid whole-page text.
    """
    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        return None, url

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(user_agent=ua)
        page = context.new_page()
        if referer:
            page.set_extra_http_headers({"Referer": referer})
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
        if wait_ms > 0:
            page.wait_for_timeout(wait_ms)
        final_url = page.url

        # (A) meta[name="citation_abstract"] or dc.Description
        try:
            meta_abs = page.evaluate("""
                () => {
                  const names = ["citation_abstract","dc.Description","DC.Description","description"];
                  for (const n of names) {
                    const m = document.querySelector(`meta[name="${n}"]`);
                    if (m && m.content && m.content.trim().length > 20) return m.content.trim();
                  }
                  return null;
                }
            """)
            if meta_abs:
                meta_abs = re.sub(r"^\s*Abstract\s*[:\-\s]*", "", meta_abs, flags=re.I).strip()
                if len(meta_abs) > 20:
                    browser.close()
                    return meta_abs, final_url
        except Exception:
            pass

        # (B) JSON-LD ScholarlyArticle.description
        try:
            jsonld_abs = page.evaluate("""
                () => {
                  const scripts = Array.from(document.querySelectorAll('script[type="application/ld+json"]'));
                  for (const s of scripts) {
                    try {
                      const data = JSON.parse(s.textContent);
                      const arr = Array.isArray(data) ? data : [data];
                      for (const item of arr) {
                        if (item && typeof item === 'object' && (item['@type']==='ScholarlyArticle' || item['@type']==='Article')) {
                          const d = item.description && String(item.description).trim();
                          if (d && d.length > 20) return d;
                        }
                      }
                    } catch (e) {}
                  }
                  return null;
                }
            """)
            if jsonld_abs:
                jsonld_abs = re.sub(r"^\s*Abstract\s*[:\-\s]*", "", jsonld_abs, flags=re.I).strip()
                if len(jsonld_abs) > 20:
                    browser.close()
                    return jsonld_abs, final_url
        except Exception:
            pass

        # (C) Only the Abstract container paragraphs
        try:
            abstract_text = page.evaluate("""
                () => {
                  const sels = ['#abstract','section#abstract','div.art-abstract'];
                  let node = null;
                  for (const s of sels) { node = document.querySelector(s); if (node) break; }
                  if (!node) return null;
                  const parts = Array.from(node.querySelectorAll('p')).map(p => p.innerText.trim()).filter(Boolean);
                  let joined = parts.join(' ').trim();
                  if (!joined) joined = node.innerText.trim();
                  return joined || null;
                }
            """)
            if abstract_text:
                abstract_text = re.sub(r"^\s*Abstract\s*[:\-\s]*", "", abstract_text, flags=re.I).strip()
                # Guard against citation/export text
                if re.search(r"\b(Cite|Download|Browse Figures|Keywords?)\b", abstract_text, re.I):
                    pass
                elif len(abstract_text) > 20:
                    browser.close()
                    return abstract_text, final_url
        except Exception:
            pass

        html = page.content()
        browser.close()

    soup = BeautifulSoup(html, "lxml")
    abstract = extract_abstract_generic(soup, final_url)
    if abstract:
        abstract = re.sub(r"\s+", " ", abstract).strip()
    return abstract, final_url

# ---------------- High-level orchestration ----------------

def extract_abstract_via_requests_or_browser(
    paper_url: str,
    article_url: str | None = None,
    ua: str = DEFAULT_UA,
    timeout: int = 30,
    use_browser: bool = True,
    save_html: Optional[str] = None
) -> tuple[Optional[str], str, Optional[int]]:
    soup, final_url, status = fetch_html_and_final_url(paper_url, referer=article_url, ua=ua, timeout=timeout)
    abstract = extract_abstract_generic(soup, final_url)

    if (not abstract) and use_browser:
        abstract, final_url2 = extract_with_browser(final_url, referer=article_url, ua=ua)
        if final_url2:
            final_url = final_url2

    if (not abstract) and is_doi_url(final_url):
        doi = extract_doi_from_url(final_url)
        if doi:
            cr_url, cr_abs = crossref_lookup_by_doi(doi, ua=ua)
            if cr_url:
                final_url = cr_url
            if cr_abs:
                abstract = cr_abs

    if abstract:
        abstract = re.sub(r"\s+", " ", abstract).strip()

    if save_html:
        try:
            with open(save_html, "w", encoding="utf-8") as f:
                f.write(str(soup))
        except Exception:
            pass

    return abstract, final_url, status

def run(
    article_url: str,
    ua: str = DEFAULT_UA,
    timeout: int = 30,
    use_cache: bool = False,  # placeholder (cache installed globally if available)
    use_browser: bool = True,
    save_html: Optional[str] = None
) -> ExtractionResult:
    article_soup = fetch_html(article_url, ua=ua, timeout=timeout)

    original_link = find_paper_link(article_url, ua=ua, timeout=timeout)
    final_publisher_url = original_link
    abstract_text: Optional[str] = None

    if original_link:
        try:
            abstract_text, final_publisher_url, _ = extract_abstract_via_requests_or_browser(
                original_link, article_url, ua=ua, timeout=timeout, use_browser=use_browser, save_html=save_html
            )
        except requests.HTTPError:
            pass

    if not abstract_text:
        title = get_article_title_from_sciencealert(article_soup) or ""
        doi, cr_abs = crossref_lookup_by_title(title, ua=ua) if title else (None, None)
        if doi and not final_publisher_url:
            final_publisher_url = f"https://doi.org/{doi}"
        if cr_abs:
            abstract_text = cr_abs

    if final_publisher_url and is_doi_url(final_publisher_url):
        resolved = resolve_final_url_through_doi(final_publisher_url, ua=ua)
        if resolved:
            final_publisher_url = resolved

    return ExtractionResult(
        article_url=article_url,
        original_link=original_link,
        publisher_url=final_publisher_url,
        abstract=abstract_text,
    )

# ---------------- CLI ----------------

def main():
    ap = argparse.ArgumentParser(description="Extract paper link + abstract from a ScienceAlert article.")
    ap.add_argument("article_url", nargs="?", help="ScienceAlert (or similar) article URL")
    ap.add_argument("--out", help="Path to save JSON results", default=None)
    ap.add_argument("--user-agent", help="Custom User-Agent", default=DEFAULT_UA)
    ap.add_argument("--timeout", type=int, help="HTTP timeout (seconds)", default=30)
    ap.add_argument("--browser", dest="browser", action="store_true", help="Enable Playwright fallback (default)")
    ap.add_argument("--no-browser", dest="browser", action="store_false", help="Disable Playwright fallback")
    ap.set_defaults(browser=True)
    ap.add_argument("--save-html", help="Save fetched HTML (requests path) to a file for debugging", default=None)
    ap.add_argument("--cache", action="store_true", help="Enable requests cache (best-effort)")

    args = ap.parse_args()
    article_url = args.article_url or input("Enter a ScienceAlert article URL: ").strip()

    # install cache if requested
    if args.cache:
        try:
            import requests_cache  # type: ignore
            requests_cache.install_cache("sa_extractor_cache", backend="sqlite", expire_after=60 * 60 * 12)
        except Exception:
            pass

    try:
        result = run(
            article_url=article_url,
            ua=args.user_agent,
            timeout=args.timeout,
            use_cache=args.cache,
            use_browser=args.browser,
            save_html=args.save_html
        )
    except Exception as e:
        print(f"[error] {e}", file=sys.stderr)
        sys.exit(2)

    payload = {
        "article_url": result.article_url,
        "original_link": result.original_link,   # as linked from ScienceAlert (may be a DOI)
        "publisher_url": result.publisher_url,   # final resolved publisher landing page
        "abstract": result.abstract,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))

    if args.out:
        try:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[error] failed to write {args.out}: {e}", file=sys.stderr)
            sys.exit(2)

if __name__ == "__main__":
    main()
