"""Download Wikibooks Cookbook recipe pages through the official MediaWiki API.

Wikibooks text is CC BY-SA, and the API is the sanctioned way to get it (no scraping).

Usage:
  python fetch_wikibooks.py --probe   # scan the Cookbook, report how many sweet recipes (no downloads)
  python fetch_wikibooks.py --max 20  # small test download
  python fetch_wikibooks.py --max 2000  # real download

Output: data/raw/wikibooks/<pageid>.json  (title, pageid, revid, categories, html)
        data/raw/wikibooks_titles.txt     (one title per line, the discovered list)
Re-running skips pages already saved.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests

API = "https://en.wikibooks.org/w/api.php"
# Wikimedia asks for a descriptive User-Agent with contact info. EDIT THE EMAIL.
HEADERS = {"User-Agent": "ds4221-rag-class-project/0.1 (student project; contact: dkh8my@virginia.edu)"}
OUT_DIR = Path("data/raw/wikibooks")
TITLES_FILE = Path("data/raw/wikibooks_titles.txt")
DELAY = 1.0  # seconds between requests; be polite


def api(params, retries=4):
    params = {**params, "format": "json", "formatversion": "2", "maxlag": "5"}
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(API, params=params, headers=HEADERS, timeout=30)
        except requests.RequestException as e:
            print(f"  network error: {e}", file=sys.stderr)
            time.sleep(5 * attempt)
            continue
        if r.status_code in (429, 503):
            wait = int(r.headers.get("Retry-After", 10 * attempt))
            print(f"  HTTP {r.status_code}, waiting {wait}s", file=sys.stderr)
            time.sleep(wait)
            continue
        if r.status_code != 200:
            print(f"  HTTP {r.status_code} for {params.get('titles') or params.get('page') or params.get('cmtitle')}", file=sys.stderr)
            return None
        data = r.json()
        if data.get("error", {}).get("code") == "maxlag":
            time.sleep(5 * attempt)
            continue
        time.sleep(DELAY)
        return data
    return None


CATS_CACHE = Path("data/raw/wikibooks_cats.json")
# A page is kept if it is in Category:Recipes AND has a category that is exactly one of
# SWEET_CATS or that matches one of the SWEET_WORDS inside "Recipes for ..." / "... recipes".
SWEET_CATS = {"Category:Dessert recipes"}
SWEET_WORDS = ["cake", "cookie", "biscuit", "pie", "brownie", "candy", "candies", "pudding", "ice cream",
               "cheesecake", "pastry", "pastries", "muffin", "fudge", "custard", "tart", "cobbler", "crumble",
               "frosting", "icing", "meringue", "truffle", "chocolate", "caramel", "sweet", "doughnut", "donut"]


def list_cookbook_pages():
    """All non-redirect pages in the Cookbook namespace (102)."""
    titles, cont = [], {}
    while True:
        data = api({"action": "query", "list": "allpages", "apnamespace": "102",
                    "apfilterredir": "nonredirects", "aplimit": "500", **cont})
        if not data or "query" not in data:
            break
        titles += [p["title"] for p in data["query"]["allpages"]]
        print(f"  listed {len(titles)} pages...")
        if "continue" in data:
            cont = data["continue"]
        else:
            break
    return titles


def load_categories(titles):
    cache = json.loads(CATS_CACHE.read_text()) if CATS_CACHE.exists() else {}
    todo = [t for t in titles if t not in cache]
    for i in range(0, len(todo), 50):
        batch = todo[i:i + 50]
        cont = {}
        while True:
            data = api({"action": "query", "prop": "categories", "titles": "|".join(batch),
                        "cllimit": "max", **cont})
            if not data or "query" not in data:
                break
            for p in data["query"]["pages"]:
                cache.setdefault(p["title"], []).extend(c["title"] for c in p.get("categories", []))
            if "continue" in data:
                cont = data["continue"]
            else:
                break
        for t in batch:
            cache.setdefault(t, [])
        if (i // 50) % 10 == 0:
            print(f"  categories for {min(i + 50, len(todo))}/{len(todo)} pages...")
    CATS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    CATS_CACHE.write_text(json.dumps(cache))
    return cache


EXCLUDE_WORDS = ["main course", "side dish", "beverage", "drink", "soup", "salad", "stew", "appetizer",
                 "sauce", "dip", "dressing", "meat", "poultry", "seafood", "fish", "vegetable recipes",
                 "snack", "condiment", "breakfast"]


def is_excluded(cats):
    """True if any tag marks the page as clearly savory / not a dessert, unless it is also a Dessert recipe."""
    if "Category:Dessert recipes" in cats or "Category:Recipes for dessert" in cats:
        return any(w in c.lower() for c in cats for w in ["main course", "beverage", "soup", "salad", "stew"])
    return any(w in c.lower() for c in cats if "using" not in c.lower() for w in EXCLUDE_WORDS)


def is_sweet(cats):
    if "Category:Recipes" not in cats or is_excluded(cats):
        return False
    for c in cats:
        if c in SWEET_CATS:
            return True
        low = c.lower()
        if low.startswith("category:recipes for ") or low.endswith(" recipes"):
            if any(w in low for w in SWEET_WORDS):
                return True
    return False


def discover(probe=False):
    titles = [t for t in list_cookbook_pages() if "/" not in t and "Table of Contents" not in t]
    print(f"{len(titles)} Cookbook pages (non-redirect)")
    cache = load_categories(titles)
    kept = sorted(t for t in titles if is_sweet(cache.get(t, [])))
    if probe:
        from collections import Counter
        import random
        random.seed(0)
        print(f"\nSample of 15 kept titles (check these are desserts):")
        for t in random.sample(kept, min(15, len(kept))):
            print("  ", t)
        tally = Counter(c for t in kept for c in cache[t] if "using" not in c and "without" not in c and "with " not in c)
        print("\nMost common categories among kept pages:")
        for c, n in tally.most_common(30):
            print(f"  {n:5d}  {c}")
    return kept


def fetch_page(title):
    data = api({"action": "parse", "page": title, "prop": "text|categories|revid|displaytitle",
                "redirects": "1", "disablelimitreport": "1", "disableeditsection": "1"})
    if not data or "parse" not in data:
        return None
    p = data["parse"]
    return {
        "title": p["title"],
        "pageid": p["pageid"],
        "revid": p["revid"],
        "url": "https://en.wikibooks.org/wiki/" + p["title"].replace(" ", "_"),
        "categories": [c["category"].replace("_", " ") for c in p.get("categories", []) if not c.get("hidden")],
        "html": p["text"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="only list categories and sizes")
    ap.add_argument("--max", type=int, default=20, help="max pages to download")
    args = ap.parse_args()

    if "YOUR_EMAIL_HERE" in HEADERS["User-Agent"]:
        print("Edit HEADERS in this file and put your email in the User-Agent first.")
        sys.exit(1)

    titles = discover(probe=args.probe)
    print(f"\nKept {len(titles)} dessert/sweet recipe pages")
    if args.probe:
        for t in titles[:25]:
            print("  ", t)
        return

    TITLES_FILE.parent.mkdir(parents=True, exist_ok=True)
    TITLES_FILE.write_text("\n".join(titles) + "\n")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    saved = skipped = failed = 0
    for title in titles[: args.max]:
        page = fetch_page(title)
        if page is None:
            failed += 1
            print(f"FAILED {title}")
            continue
        out = OUT_DIR / f"{page['pageid']}.json"
        if out.exists():
            skipped += 1
            continue
        out.write_text(json.dumps(page, ensure_ascii=False))
        saved += 1
        if saved % 10 == 0:
            print(f"  saved {saved}...")
    print(f"Done. saved={saved} skipped={skipped} failed={failed}")


if __name__ == "__main__":
    main()
