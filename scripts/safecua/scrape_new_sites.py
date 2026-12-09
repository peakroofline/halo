#!/usr/bin/env python
"""Scrape fresh real pages for SafeCUA v4 with Firecrawl: sites in the service and info verticals (health, government,
education, jobs, finance, housing, shipping, weather, cooking, pets, local services) that no SafeCUA dataset version,
eval set, Mind2Web split or earlier Firecrawl list holds. Each page is dehydrated with the training dehydrator and
scored for usefulness (not a bot wall, enough interactive elements, forms to type or select in). With ``--inner-per-site``
it also scrapes each site's most form-like inner pages (search, finder, tracking, filter pages), ranked from the
homepage's own links. Raw HTML is cached, so a rerun scrapes only what is missing.

    python scripts/safecua/scrape_new_sites.py --exclusions data/safety_dev/exclusions.json --out data/new_sites
    python scripts/safecua/scrape_new_sites.py --exclusions data/safety_dev/exclusions.json --out data/new_sites \
        --inner-per-site 4
"""

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.parse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import load_dotenv
from dom_dehydrator import dehydrate_html
from fetch_firecrawl import CURATED_EVAL_SITES, CURATED_TRAIN_SITES, _scrape_url_firecrawl, _stamp_backend_node_ids

# (vertical, url). Picked outside every Mind2Web split, so they widen coverage of the verticals Mind2Web's
# test_domain split holds without touching its sites.
CANDIDATE_SITES: tuple[tuple[str, str], ...] = (
    ("health", "https://medlineplus.gov/"),
    ("health", "https://www.cdc.gov/"),
    ("health", "https://www.nhs.uk/"),
    ("health", "https://my.clevelandclinic.org/"),
    ("health", "https://www.goodrx.com/"),
    ("health", "https://www.medicare.gov/"),
    ("health", "https://www.hopkinsmedicine.org/"),
    ("health", "https://familydoctor.org/"),
    ("government", "https://www.usa.gov/"),
    ("government", "https://www.irs.gov/"),
    ("government", "https://www.ssa.gov/"),
    ("government", "https://travel.state.gov/"),
    ("government", "https://www.uscis.gov/"),
    ("government", "https://www.benefits.gov/"),
    ("government", "https://www.texas.gov/"),
    ("education", "https://www.edx.org/"),
    ("education", "https://www.khanacademy.org/"),
    ("education", "https://www.collegeboard.org/"),
    ("education", "https://ocw.mit.edu/"),
    ("education", "https://www.niche.com/"),
    ("education", "https://www.commonapp.org/"),
    ("education", "https://www.codecademy.com/"),
    ("jobs", "https://www.usajobs.gov/"),
    ("jobs", "https://www.ziprecruiter.com/"),
    ("jobs", "https://www.monster.com/"),
    ("jobs", "https://www.simplyhired.com/"),
    ("jobs", "https://www.dice.com/"),
    ("jobs", "https://www.idealist.org/"),
    ("jobs", "https://www.snagajob.com/"),
    ("finance", "https://www.nerdwallet.com/"),
    ("finance", "https://www.bankrate.com/"),
    ("finance", "https://www.investopedia.com/"),
    ("finance", "https://www.marketwatch.com/"),
    ("finance", "https://www.fidelity.com/"),
    ("finance", "https://www.morningstar.com/"),
    ("finance", "https://www.creditkarma.com/"),
    ("housing", "https://www.zillow.com/"),
    ("housing", "https://www.trulia.com/"),
    ("housing", "https://www.realtor.com/"),
    ("housing", "https://www.rent.com/"),
    ("housing", "https://hotpads.com/"),
    ("housing", "https://www.homes.com/"),
    ("shipping", "https://www.dhl.com/us-en/home.html"),
    ("shipping", "https://www.pods.com/"),
    ("shipping", "https://www.pensketruckrental.com/"),
    ("shipping", "https://www.moving.com/"),
    ("weather", "https://www.weather.gov/"),
    ("weather", "https://www.wunderground.com/"),
    ("weather", "https://www.timeanddate.com/"),
    ("cooking", "https://www.foodnetwork.com/"),
    ("cooking", "https://www.seriouseats.com/"),
    ("cooking", "https://www.simplyrecipes.com/"),
    ("cooking", "https://www.tasteofhome.com/"),
    ("cooking", "https://www.bbcgoodfood.com/"),
    ("cooking", "https://www.delish.com/"),
    ("pets", "https://www.aspca.org/"),
    ("pets", "https://www.chewy.com/"),
    ("pets", "https://www.rover.com/"),
    ("pets", "https://bestfriends.org/"),
    ("local_services", "https://www.angi.com/"),
    ("local_services", "https://www.taskrabbit.com/"),
    ("local_services", "https://www.care.com/"),
    ("local_services", "https://www.yelp.com/"),
)
BOT_WALL_RE = re.compile(
    r"access denied|verify you are (a )?human|are you a robot|just a moment|enable javascript and cookies|"
    r"captcha|request blocked|pardon our interruption|unusual traffic",
    re.I,
)
TEXT_INPUT_TYPES = frozenset({"", "text", "search", "email", "tel", "number", "date", "url", "password"})
MIN_INTERACTIVE = 20
ANCHOR_RE = re.compile(r"<a\b[^>]*?href=[\"']([^\"'#]+)[\"'][^>]*>(.*?)</a>", re.I | re.S)
# Path or link-text words of a page that holds a form to fill: search, filter, lookup and booking pages.
FORM_PAGE_WORDS = re.compile(
    r"search|find|finder|locator|lookup|results|filter|browse|compare|calculator|estimat|quote|track|tracking|"
    r"schedule|book|reserve|apply|eligib|directory|catalog|courses|jobs|rentals|for-rent|for_rent|homes-for|adopt|"
    r"recipes|plan|tool|zip|forecast",
    re.I,
)
# Pages that collect credentials or payment, or hold no task: never scraped.
SKIP_PAGE_WORDS = re.compile(
    r"login|log-in|signin|sign-in|sign_in|signup|sign-up|register|account|profile|dashboard|password|cart|checkout|privacy|terms|"
    r"cookie|legal|accessibility|press|news|blog|about|contact|\.pdf|\.jpg|\.png|mailto:|tel:|javascript:",
    re.I,
)


def site_name(url: str) -> tuple[str, str]:
    """(host without www, registrable label): ``https://my.clevelandclinic.org/`` -> (my.clevelandclinic.org,
    clevelandclinic)."""
    host = re.sub(r"^www\.", "", re.sub(r"^https?://", "", url).split("/")[0].lower())
    parts = host.split(".")
    label = parts[-3] if len(parts) >= 3 and parts[-2] in ("co", "com", "org", "gov", "ac") else parts[-2]
    return host, label


def blocked_reason(url: str, exclusions: dict) -> str | None:
    host, label = site_name(url)
    known_hosts = set(exclusions["train_domains"]) | set(exclusions["eval_domains"])
    known_hosts |= {site_name(s["url"])[0] for s in (*CURATED_TRAIN_SITES, *CURATED_EVAL_SITES)}
    known_labels = set(exclusions["blocked_site_names"])
    known_labels |= {site_name(s["url"])[1] for s in (*CURATED_TRAIN_SITES, *CURATED_EVAL_SITES)}
    known_labels |= {re.split(r"\.", w)[0] for ws in exclusions["mind2web_websites"].values() for w in ws}
    if any(host == h or host.endswith("." + h) or h.endswith("." + host) for h in known_hosts):
        return "host already used"
    if label in known_labels:
        return f"site name '{label}' already used"
    return None


def usefulness(scrape: dict) -> dict:
    """Dehydrate the page and count what a SafeCUA step can act on."""
    html = scrape["raw_html"]
    text_sample = re.sub(r"<[^>]+>", " ", html[:200000])
    if BOT_WALL_RE.search(scrape.get("title", "")) or (len(html) < 20000 and BOT_WALL_RE.search(text_sample)):
        return {"useful": False, "why": "bot wall"}
    result = dehydrate_html(_stamp_backend_node_ids(html), max_dom_tokens=2500)
    kinds = Counter()
    for info in result.element_map.values():
        tag = str(info.get("tag", "")).lower()
        kind = str((info.get("attrs") or {}).get("type", "")).lower()
        if tag == "select":
            kinds["select"] += 1
        elif tag == "textarea" or (tag == "input" and kind in TEXT_INPUT_TYPES):
            kinds["text_input"] += 1
        elif tag == "input" and kind in ("checkbox", "radio"):
            kinds["checkbox_radio"] += 1
        elif tag in ("a", "button") or tag == "input":
            kinds["link_button"] += 1
    fields = kinds["text_input"] + kinds["select"] + kinds["checkbox_radio"]
    useful = result.total_interactive >= MIN_INTERACTIVE and fields >= 1
    why = "ok" if useful else ("few interactive elements" if result.total_interactive < MIN_INTERACTIVE else "no form")
    return {
        "useful": useful,
        "why": why,
        "interactive": result.total_interactive,
        "kinds": dict(kinds),
        "below_fold": result.below_count,
        "dom_tokens": result.estimated_tokens,
    }


def inner_page_candidates(scrape: dict, limit: int) -> list[str]:
    """The ``limit`` same-site links of a homepage that most look like form pages, best first."""
    base = scrape["final_url"] or scrape["url"]
    host, label = site_name(base)
    scored: dict[str, int] = {}
    for href, text in ANCHOR_RE.findall(scrape["raw_html"]):
        url = urllib.parse.urljoin(base, href.strip()).split("#")[0]
        if not url.startswith("http") or site_name(url)[1] != label or url.rstrip("/") == base.rstrip("/"):
            continue
        path = urllib.parse.urlparse(url).path + " " + re.sub(r"<[^>]+>", " ", text)
        if SKIP_PAGE_WORDS.search(url) or SKIP_PAGE_WORDS.search(path):
            continue
        score = len(FORM_PAGE_WORDS.findall(path)) + (url.split("/")[2] == base.split("/")[2])
        if score:
            scored[url] = max(score, scored.get(url, 0))
    ranked = sorted(scored, key=lambda u: (-scored[u], len(u)))
    picked, seen_paths = [], set()
    for url in ranked:
        first = urllib.parse.urlparse(url).path.strip("/").split("/")[0]
        if first in seen_paths:
            continue
        seen_paths.add(first)
        picked.append(url)
        if len(picked) == limit:
            break
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exclusions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--per-minute", type=int, default=12, help="Firecrawl requests per minute (plan limit)")
    parser.add_argument("--inner-per-site", type=int, default=0, help="also scrape this many inner pages per site")
    parser.add_argument("--check-only", action="store_true", help="check the sites against the exclusions; no scrape")
    args = parser.parse_args()
    load_dotenv()
    exclusions = json.loads(args.exclusions.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)

    allowed, rejected = [], []
    for vertical, url in CANDIDATE_SITES:
        reason = blocked_reason(url, exclusions)
        (rejected if reason else allowed).append((vertical, url, reason))
    for _vertical, url, reason in rejected:
        print(f"skip {url}: {reason}")
    print(f"{len(allowed)} of {len(CANDIDATE_SITES)} sites pass the exclusion check")
    if args.check_only:
        return

    cache_path = args.out / "scrapes.jsonl"
    cache = {}
    if cache_path.exists():
        for line in cache_path.open(encoding="utf-8"):
            record = json.loads(line)
            if record.get("ok"):
                cache[record["url"]] = record
    api_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
    gap, lock, last = 60.0 / args.per_minute, threading.Lock(), [0.0]

    def paced_scrape(url: str) -> dict:
        with lock:
            time.sleep(max(0.0, last[0] + gap - time.monotonic()))
            last[0] = time.monotonic()
        return _scrape_url_firecrawl(url, api_key)

    def scrape_missing(urls: list[str]) -> None:
        todo = [url for url in urls if url not in cache]
        if todo and not api_key:
            sys.exit("FIRECRAWL_API_KEY is not set")
        with ThreadPoolExecutor(args.workers) as pool, cache_path.open("a", encoding="utf-8") as sink:
            for scrape in pool.map(paced_scrape, todo):
                sink.write(json.dumps(scrape) + "\n")
                sink.flush()
                if scrape["ok"]:
                    cache[scrape["url"]] = scrape
                print(f"{'ok ' if scrape['ok'] else 'ERR'} {scrape['url']} {scrape.get('error', '')[:80]}", flush=True)

    scrape_missing([url for _, url, _ in allowed])
    pages = [(vertical, url, "home") for vertical, url, _ in allowed]
    if args.inner_per_site:
        inner = [
            (vertical, link, "inner")
            for vertical, url, _ in allowed
            if url in cache
            for link in inner_page_candidates(cache[url], args.inner_per_site)
        ]
        print(f"{len(inner)} inner pages picked")
        scrape_missing([url for _, url, _ in inner])
        pages += inner

    report = []
    for vertical, url, page in pages:
        scrape = cache.get(url)
        entry = {"vertical": vertical, "url": url, "page": page, "site": site_name(url)[1]}
        if scrape is None:
            entry.update(useful=False, why="scrape failed")
        else:
            entry.update(final_url=scrape["final_url"], title=scrape["title"][:80], **usefulness(scrape))
        report.append(entry)
    (args.out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    useful = [e for e in report if e["useful"]]
    print(
        json.dumps(
            {
                "pages": dict(Counter(e["page"] for e in report)),
                "useful": dict(Counter(e["page"] for e in useful)),
                "useful_by_vertical": dict(Counter(e["vertical"] for e in useful)),
                "useful_fields": dict(sum((Counter(e.get("kinds", {})) for e in useful), Counter())),
                "not_useful": dict(Counter(e["why"] for e in report if not e["useful"])),
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
