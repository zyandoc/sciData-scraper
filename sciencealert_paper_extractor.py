#!/usr/bin/env python3
"""
sciencealert_paper_extractor.py

- Finds the paper link from a ScienceAlert article.
- Prioritizes links near ScienceAlert phrases like:
  "The research has been published in …", "republished from The Conversation …",
  "presented at the … annual meeting …".
- Follows DOI redirects and stores the final landing URL (publisher) in JSON.
- Extracts full abstracts via head meta (citation_abstract/dc.Description) +
  site-specific (MDPI/Springer) + JSON-LD + generic selectors + guarded fallback.
- If the landing page blocks HTML (403/429) or abstract is missing, falls back to a real
  browser (Playwright/Chromium) and reads ONLY the Abstract container (e.g., #abstract on MDPI).
- If that still fails, falls back to Crossref (by DOI or article title).
- Optional: discover tweets referencing the paper/article using DuckDuckGo and LLM ranking.
- OpenAI API is optional and only used if OPENAI_API_KEY is set.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import os
from dataclasses import dataclass
from typing import Optional, List, Tuple, Dict
from urllib.parse import urlparse, urljoin, urlunparse, ParseResult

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

# Prioritized phrases seen in ScienceAlert articles
PUBLISHED_IN_HINTS = re.compile(
    r"(?:\b(?:the\s+)?(?:study|research)\s+was\s+(?:published|reported)\s+in\b"
    r"|\bpublished\s+in\b"
    r"|\bappeared\s+in\b"
    r"|\bthe\s+research\s+has\s+been\s+published\s+in\b"
    r"|\bthis\s+article\s+is\s+republished\s+from\s+the\s+conversation\b"
    r"|\brepublished\s+from\s+the\s+conversation\b"
    r"|\brepublished\s+under\s+a\s+creative\s+commons\s+license\b"
    r"|\bresearch\s+was\s+presented\s+at\s+the\s+asm(?:bs)?\s+annual\s+meeting\b)",
    re.IGNORECASE,
)

# ---------------- Data structures ----------------

@dataclass
class ExtractionResult:
    article_url: str
    paper_url: Optional[str]
    abstract: Optional[str]
    tweets: Optional[List[Dict[str, str]]] = None

# ---------------- Optional DuckDuckGo for Twitter discovery ----------------

def _safe_import_ddgs():
    try:
        from ddgs import DDGS  # new package
        return DDGS
    except Exception:
        try:
            from duckduckgo_search import DDGS  # legacy package
            return DDGS
        except Exception:
            return None

def twitter_candidates_duckduckgo(query: str, max_results: int = 40) -> List[Dict[str, str]]:
    DDGS = _safe_import_ddgs()
    if not DDGS:
        return []
    results = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(
                keywords=query,
                max_results=max_results,
                region="us-en",
                safesearch="Off",
                timelimit=None,
            ):
                url = r.get("href") or r.get("url")
                if not url:
                    continue
                u = (url or "").lower()
                if (("twitter.com" in u) or ("x.com" in u)) and "/status/" in u:
                    results.append({
                        "title": r.get("title") or "",
                        "snippet": r.get("body") or r.get("snippet") or "",
                        "url": url
                    })
    except TypeError:
        # Older API signature
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                url = r.get("href") or r.get("url")
                if not url:
                    continue
                u = (url or "").lower()
                if (("twitter.com" in u) or ("x.com" in u)) and "/status/" in u:
                    results.append({
                        "title": r.get("title") or "",
                        "snippet": r.get("body") or r.get("snippet") or "",
                        "url": url
                    })
    # De-dupe
    seen, uniq = set(), []
    for it in results:
        if it["url"] not in seen:
            uniq.append(it)
            seen.add(it["url"])
    return uniq

def rank_tweets_with_openai(paper_title: str, doi: Optional[str], article_url: str,
                            candidates: List[Dict[str, str]], top_k: int = 8) -> List[Dict[str, str]]:
    if not os.environ.get("OPENAI_API_KEY"):
        return candidates[:top_k]
    try:
        from openai import OpenAI
    except Exception:
        return candidates[:top_k]
    client = OpenAI()
    items = "\n".join([f"- {c['url']} :: {c.get('title','')} :: {c.get('snippet','')}" for c in candidates[:60]])
    system = (
        "You are a strict but recall-friendly filter. From the list, return only URLs that are tweets clearly about "
        "the given paper or the ScienceAlert article. A tweet qualifies if it contains ANY of: the DOI (plain or with doi.org), "
        "the publisher URL/domain, the ScienceAlert URL/domain, the exact paper title (or close paraphrase), the journal name, "
        "or the lead author’s last name alongside other matching context. Prefer tweets that include a link preview or cite the DOI. "
        "Output a JSON object with an 'items' array of {url, reason}. No extra text."
    )
    user = f"""Paper title: {paper_title or 'UNKNOWN'}
DOI: {doi or 'UNKNOWN'}
Article: {article_url}
Candidates:
{items}
Return top {top_k} most relevant, JSON only."""
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role":"system","content":system},{"role":"user","content":user}],
        temperature=0.1,
        response_format={"type": "json_object"}
    )
    content = resp.choices[0].message.content
    try:
        data = json.loads(content)
        out = data.get("items", [])
        by_url = {c["url"]: c for c in candidates}
        ranked = []
        for it in out:
            url = it.get("url")
            if url in by_url:
                rec = dict(by_url[url])
                rec["reason"] = it.get("reason") or ""
                ranked.append(rec)
        return ranked[:top_k] if ranked else candidates[:top_k]
    except Exception:
        return candidates[:top_k]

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

# ---- Helpers for better Twitter querying ----

def _strip_query_and_frag(u: str) -> str:
    try:
        p = urlparse(u)
        p2 = ParseResult(p.scheme, p.netloc, p.path.rstrip("/"), "", "", "")
        return urlunparse(p2)
    except Exception:
        return u

def _host(u: str) -> str:
    try:
        return urlparse(u).netloc.lower()
    except Exception:
        return ""

def _doi_variants(doi: Optional[str]) -> list[str]:
    if not doi:
        return []
    bare = doi.replace("https://doi.org/", "").replace("http://doi.org/", "").strip()
    return [
        f"\"{bare}\"",
        f"\"https://doi.org/{bare}\"",
        f"\"http://doi.org/{bare}\"",
    ]

def _title_keywords(title: str, max_words: int = 7) -> str:
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z\-]{3,}", title)]
    seen, uniq = set(), []
    for w in words:
        lw = w.lower()
        if lw not in seen:
            uniq.append(w)
            seen.add(lw)
    return " ".join(f"\"{w}\"" for w in uniq[:max_words])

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

# ---------------- Link discovery (prioritized) ----------------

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

def _anchors_near_phrase(article_url: str, soup: BeautifulSoup) -> List[str]:
    """Pick anchors close to prioritized phrases."""
    hits: List[str] = []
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
        for a in container.find_all("a", href=True):
            href = urljoin(article_url, a["href"])
            if is_doi_url(href) or is_academic_link(href):
                hits.append(href)
    # de-dupe keep order
    seen, uniq = set(), []
    for u in hits:
        if u not in seen:
            uniq.append(u)
            seen.add(u)
    return uniq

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

def find_paper_links_all(article_url: str, ua: str = DEFAULT_UA, timeout: int = 30, max_links: int = 12) -> list[str]:
    soup = fetch_html(article_url, ua=ua, timeout=timeout)
    priority = _anchors_near_phrase(article_url, soup)  # prioritized group
    anchors = find_article_body_links(soup)
    general = []
    for a in anchors:
        href_raw = a.get("href")
        if not href_raw:
            continue
        href = urljoin(article_url, href_raw)
        host = urlparse(href).netloc.lower()
        if any(bad in host for bad in ["facebook.com","x.com","twitter.com","instagram.com","youtube.com","reddit.com"]):
            continue
        if is_doi_url(href) or is_academic_link(href):
            general.append(href)
    # Combine priority first, then general, de-dupe, cap
    seen, all_links = set(), []
    for u in priority + general:
        if u not in seen:
            all_links.append(u)
            seen.add(u)
    return all_links[:max_links]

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
                    if name in ("h2", "h3", "h4",  "section"):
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
    head_abs = extract_meta_citation_abstract(soup)
    if head_abs:
        return head_abs
    if "link.springer.com" in host:
        abs_text = extract_springer_abstract(soup)
        if abs_text:
            return abs_text
    if "mdpi.com" in host:
        abs_text = extract_mdpi_abstract(soup)
        if abs_text:
            return abs_text
    abs_text = extract_jsonld_abstract(soup)
    if abs_text:
        return abs_text
    abs_text = extract_plos_elsevier_wiley_generic(soup)
    if abs_text:
        return abs_text
    if "mdpi.com" not in host:
        abs_text = extract_header_following(soup)
        if abs_text:
            return abs_text
    og = soup.find("meta", property="og:description")
    if og and og.get("content"):
        ogd = og["content"].strip()
        if len(ogd.split()) > 8:
            return ogd
    return None

# ---------------- Browser fallback (Playwright) ----------------

def extract_with_browser(url: str, referer: str | None = None, ua: str = DEFAULT_UA, wait_ms: int = 1200) -> tuple[Optional[str], str]:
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
        # Meta abstract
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
        # JSON-LD abstract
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
        # Abstract block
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

# ---------------- Minimal metadata probe + LLM judge ----------------

def quick_page_meta(url: str, referer: str | None = None, ua: str = DEFAULT_UA, timeout: int = 15) -> dict:
    info = {"url": url, "title": None, "journal": None, "doi": None, "ok": False}
    try:
        soup, final_url, status = fetch_html_and_final_url(url, referer=referer, ua=ua, timeout=timeout)
        info["url"] = final_url
        if status and status >= 400:
            return info
        meta_pairs = [
            ("meta", {"name": "citation_title"}, "title"),
            ("meta", {"name": "dc.Title"}, "title"),
            ("meta", {"property": "og:title"}, "title"),
            ("meta", {"name": "citation_journal_title"}, "journal"),
            ("meta", {"name": "dc.Source"}, "journal"),
            ("meta", {"name": "citation_doi"}, "doi"),
        ]
        for tag, attrs, field in meta_pairs:
            m = soup.find(tag, attrs=attrs)
            if m and m.get("content"):
                val = m["content"].strip()
                if val:
                    info[field] = val
        if not info["title"] or not info["journal"]:
            for script in soup.find_all("script", type="application/ld+json"):
                try:
                    data = json.loads(script.string or "")
                except Exception:
                    continue
                arr = data if isinstance(data, list) else [data]
                for item in arr:
                    if not isinstance(item, dict):
                        continue
                    if item.get("@type") in ("ScholarlyArticle", "Article"):
                        if not info["title"]:
                            info["title"] = (item.get("headline") or item.get("name") or "").strip() or info["title"]
                        if not info["journal"]:
                            pub = item.get("isPartOf") or {}
                            if isinstance(pub, dict):
                                info["journal"] = (pub.get("name") or "").strip() or info["journal"]
                        if not info["doi"]:
                            idv = (item.get("identifier") or "")
                            if isinstance(idv, str) and idv.lower().startswith("10."):
                                info["doi"] = idv
                if info["title"] and (info["journal"] or info["doi"]):
                    break
        info["ok"] = True
    except Exception:
        pass
    return info

def llm_choose_best_paper_link(article_title: str, article_url: str, candidates_meta: List[dict], top_n: int = 1) -> List[dict]:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        # heuristic fallback
        def score(m: dict) -> int:
            host = urlparse(m["url"]).netloc.lower()
            s = 0
            if m.get("doi"): s += 3
            if m.get("journal"): s += 2
            if "doi.org" not in host: s += 1
            return s
        ranked = sorted(candidates_meta, key=score, reverse=True)
        return ranked[:top_n]
    try:
        from openai import OpenAI
        client = OpenAI()
    except Exception:
        return candidates_meta[:top_n]
    compact = [{"url": m.get("url"), "title": m.get("title"), "journal": m.get("journal"), "doi": m.get("doi")} for m in candidates_meta]
    system = (
        "Choose the correct research-paper landing page for the news article. "
        "Prefer publisher/repository pages (MDPI, Springer, Nature, ScienceDirect, Wiley, PLOS, arXiv, etc.). "
        "Use title/journal/DOI cues. Output JSON with 'items': [best_url,...]."
    )
    user = {"article_title": article_title, "article_url": article_url, "candidates": compact}
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.0,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": json.dumps(user)}],
        response_format={"type": "json_object"}
    )
    try:
        data = json.loads(resp.choices[0].message.content)
        urls = data.get("items") or []
        chosen = []
        by_url = {m["url"]: m for m in candidates_meta}
        for u in urls:
            if u in by_url:
                chosen.append(by_url[u])
        if not chosen:
            return candidates_meta[:top_n]
        return chosen[:top_n]
    except Exception:
        return candidates_meta[:top_n]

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

def get_paper_title(paper_url: str, soup: Optional[BeautifulSoup] = None) -> Optional[str]:
    if soup:
        for name in ("citation_title", "dc.Title", "DC.Title", "og:title", "twitter:title"):
            m = soup.find("meta", property=name) if name in ("og:title", "twitter:title") else soup.find("meta", attrs={"name": name})
            if m and m.get("content"):
                t = m["content"].strip()
                if len(t) > 5:
                    return t
        for script in soup.find_all("script", type="application/ld+json"):
            try:
                data = json.loads(script.string or "")
            except Exception:
                continue
            arr = data if isinstance(data, list) else [data]
            for item in arr:
                if isinstance(item, dict) and item.get("@type") in ("ScholarlyArticle", "Article"):
                    t = (item.get("headline") or item.get("name") or "").strip()
                    if len(t) > 5:
                        return t
    doi = extract_doi_from_url(paper_url) if is_doi_url(paper_url) else None
    if doi:
        try:
            r = requests.get(f"https://api.crossref.org/works/{doi}", headers={"User-Agent": DEFAULT_UA}, timeout=15)
            r.raise_for_status()
            title_arr = r.json().get("message", {}).get("title") or []
            if title_arr:
                t = str(title_arr[0]).strip()
                if len(t) > 5:
                    return t
        except Exception:
            pass
    return None

def run(
    article_url: str,
    ua: str = DEFAULT_UA,
    timeout: int = 30,
    use_cache: bool = False,
    use_browser: bool = True,
    save_html: Optional[str] = None
) -> ExtractionResult:
    article_soup = fetch_html(article_url, ua=ua, timeout=timeout)
    article_title = get_article_title_from_sciencealert(article_soup) or ""

    # (A) collect candidate links: PRIORITY (near phrases) first, then general academic/DOI
    candidates = find_paper_links_all(article_url, ua=ua, timeout=timeout)
    if not candidates:
        candidates = []

    # (B) probe minimal metadata for each candidate
    cand_meta = [quick_page_meta(u, referer=article_url, ua=ua, timeout=timeout) for u in candidates]
    cand_meta = [m for m in cand_meta if m.get("url")]  # keep resolvable
    if not cand_meta:
        # Last resort without candidates: try Crossref by news article title
        doi, cr_abs = crossref_lookup_by_title(article_title, ua=ua) if article_title else (None, None)
        final_publisher_url = f"https://doi.org/{doi}" if doi else None
        abstract_text = cr_abs
        if final_publisher_url and is_doi_url(final_publisher_url):
            resolved = resolve_final_url_through_doi(final_publisher_url, ua=ua)
            if resolved:
                final_publisher_url = resolved
        return ExtractionResult(article_url=article_url, paper_url=final_publisher_url, abstract=abstract_text, tweets=[])

    # (C) Ask LLM only to break ties / validate ambiguous cases
    def base_score(m: dict) -> int:
        host = urlparse(m["url"]).netloc.lower()
        s = 0
        if m.get("doi"): s += 3
        if m.get("journal"): s += 2
        if "doi.org" not in host: s += 1
        if any(h in host for h in ["mdpi.com","springer","nature.com","sciencedirect","wiley","plos.org","frontiersin","pnas.org","oxfordacademic","tandfonline","cambridge.org","iopscience","arxiv.org"]):
            s += 1
        return s
    ranked = sorted(cand_meta, key=base_score, reverse=True)
    top_score = base_score(ranked[0])
    second_score = base_score(ranked[1]) if len(ranked) > 1 else -999

    if top_score < 4 or abs(top_score - second_score) <= 1:
        chosen_meta = llm_choose_best_paper_link(article_title, article_url, ranked, top_n=1)
    else:
        chosen_meta = [ranked[0]]

    final_publisher_url = chosen_meta[0]["url"] if chosen_meta else ranked[0]["url"]
    abstract_text: Optional[str] = None

    # (D) Extract abstract with requests->browser->crossref fallback
    if final_publisher_url:
        try:
            abstract_text, final_publisher_url, _ = extract_abstract_via_requests_or_browser(
                final_publisher_url, article_url, ua=ua, timeout=timeout, use_browser=use_browser, save_html=save_html
            )
        except requests.HTTPError:
            pass

    if not abstract_text:
        doi, cr_abs = crossref_lookup_by_title(article_title, ua=ua) if article_title else (None, None)
        if doi and not final_publisher_url:
            final_publisher_url = f"https://doi.org/{doi}"
        if cr_abs:
            abstract_text = cr_abs

    if final_publisher_url and is_doi_url(final_publisher_url):
        resolved = resolve_final_url_through_doi(final_publisher_url, ua=ua)
        if resolved:
            final_publisher_url = resolved

    # (E) Optional: Twitter discovery — multi-query strategy with recall
    tweets: List[Dict[str, str]] = []
    try:
        soup = None
        if final_publisher_url:
            try:
                soup, _, _ = fetch_html_and_final_url(final_publisher_url, referer=article_url, ua=ua, timeout=timeout)
            except Exception:
                pass
        paper_title = get_paper_title(final_publisher_url, soup) if final_publisher_url else None

        # normalize inputs for queries
        clean_article = _strip_query_and_frag(article_url)
        clean_paper   = _strip_query_and_frag(final_publisher_url) if final_publisher_url else None
        article_host  = _host(clean_article)
        paper_host    = _host(clean_paper) if clean_paper else None

        title_for_query = paper_title or article_title
        title_keys = _title_keywords(title_for_query) if title_for_query else ""

        doi_bare = None
        if final_publisher_url and is_doi_url(final_publisher_url):
            doi_bare = extract_doi_from_url(final_publisher_url)
        if not doi_bare and final_publisher_url:
            try:
                meta_probe = quick_page_meta(final_publisher_url, referer=article_url)
                if meta_probe.get("doi"):
                    doi_bare = meta_probe["doi"]
            except Exception:
                pass
        doi_terms = _doi_variants(doi_bare)

        tw_sites = "site:twitter.com OR site:x.com"
        must_status = "status"
        queries = []

        # ScienceAlert link / domain
        queries.append(f"{tw_sites} {must_status} \"{clean_article}\"")
        if article_host:
            queries.append(f"{tw_sites} {must_status} {article_host} {title_keys}")

        # Publisher link / domain
        if clean_paper:
            queries.append(f"{tw_sites} {must_status} \"{clean_paper}\"")
        if paper_host:
            queries.append(f"{tw_sites} {must_status} {paper_host} {title_keys}")

        # DOI variants
        for d in doi_terms:
            queries.append(f"{tw_sites} {must_status} {d}")

        # Title-only fallback
        if title_keys:
            queries.append(f"{tw_sites} {must_status} {title_keys}")

        # Run all queries + merge
        all_candidates = []
        seen_urls = set()
        for q in queries:
            try:
                for r in twitter_candidates_duckduckgo(q, max_results=40):
                    u = r.get("url")
                    if u and u not in seen_urls:
                        all_candidates.append(r)
                        seen_urls.add(u)
            except Exception:
                continue

        tweets = rank_tweets_with_openai(title_for_query or "", doi_bare, article_url, all_candidates, top_k=12)
    except Exception:
        tweets = []

    return ExtractionResult(
        article_url=article_url,
        paper_url=final_publisher_url,
        abstract=abstract_text,
        tweets=tweets,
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
        "paper_url": result.paper_url,
        "abstract": result.abstract,
        "tweets": result.tweets,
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
