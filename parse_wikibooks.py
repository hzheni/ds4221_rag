"""Parse downloaded Wikibooks Cookbook pages (data/raw/wikibooks/*.json) into structured documents.

Usage:
  python parse_wikibooks.py                      # parse everything in data/raw/wikibooks
  python parse_wikibooks.py data/raw/wikibooks/4696.json   # one file

Output: data/parsed/wikibooks/<pageid>.json, one per recipe, holding document metadata
(documents table) and a list of sections (input to chunking). Chunking is a separate step.
Source text is CC BY-SA; keep url/title for attribution.
"""
import json
import re
import sys
from pathlib import Path

from bs4 import BeautifulSoup

RAW_DIR = Path("data/raw/wikibooks")
OUT_DIR = Path("data/parsed/wikibooks")

DIETARY = {"Vegetarian recipes": "vegetarian", "Vegan recipes": "vegan", "Gluten-free recipes": "gluten-free",
           "Lactose-free recipes": "dairy-free", "Dairy-free recipes": "dairy-free"}
DIFFICULTY_RE = re.compile(r"^(Very Easy|Easy|Medium Difficulty|Difficult|Very Difficult) recipes$", re.I)
SKIP_HEADINGS = {"references", "see also", "external links", "footnotes", "notes and references"}


def clean(t):
    return re.sub(r"\s+", " ", (t or "").replace("\xa0", " ")).strip()


def section_type(heading):
    h = heading.lower()
    if h.startswith("ingredient"):
        return "ingredients"
    if any(w in h for w in ("procedure", "preparation", "method", "instructions", "directions", "assembly", "bake", "cooking")):
        return "procedure"
    if "note" in h or "tip" in h or "variation" in h:
        return "notes"
    if "equipment" in h:
        return "equipment"
    return "other"  # sub-recipe parts such as Topping, Filling, Frosting


def parse_infobox(soup):
    info = {"servings": None, "prep_time": None, "total_time": None, "time_text": None, "difficulty": None, "yield": None}
    box = soup.find("table", class_="infobox")
    if not box:
        return info
    for row in box.find_all("tr"):
        th, td = row.find("th"), row.find("td")
        if not th or not td:
            continue
        label = clean(th.get_text()).lower()
        if label in ("servings", "serves"):
            info["servings"] = clean(td.get_text())
        elif label == "yield":
            info["yield"] = clean(td.get_text())
        elif label == "time":
            info["time_text"] = clean(td.get_text(" | "))
        elif label == "difficulty":
            img = td.find("img")
            info["difficulty"] = clean(img.get("alt")) if img and img.get("alt") else clean(td.get_text())
    return info


def table_items(table):
    """Turn an ingredient table into lines like 'Butter: Count 1½ sticks; Volume ¾ cup; Weight 175 grams'."""
    rows = [[clean(c.get_text(" ")) for c in r.find_all(["th", "td"])] for r in table.find_all("tr")]
    rows = [r for r in rows if any(r)]
    if not rows:
        return []
    header = rows[0] if table.find("tr").find("th") else None
    data = rows[1:] if header else rows
    out = []
    for r in data:
        name, rest = r[0], r[1:]
        if len(r) == 1:
            out.append(name)  # a one-cell row, e.g. a subgroup label
            continue
        if header and len(header) == len(r):
            parts = [f"{h} {v}" for h, v in zip(header[1:], rest) if v]
        else:
            parts = [v for v in rest if v]
        out.append(f"{name}: " + "; ".join(parts) if parts else name)
    return out


def items_text(el):
    if el.name == "table":
        return table_items(el)
    if el.name in ("ul", "ol"):
        return [clean(li.get_text(" ")) for li in el.find_all("li", recursive=False) if clean(li.get_text(" "))]
    return [clean(el.get_text(" "))] if clean(el.get_text(" ")) else []


def parse_recipe(raw):
    soup = BeautifulSoup(raw["html"], "html.parser")
    for t in soup.find_all(["style", "script", "sup"]):
        t.decompose()
    for t in soup.select(".mw-editsection, .noprint, .navbox, .reference, figure, .thumb"):
        t.decompose()
    info = parse_infobox(soup)
    box = soup.find("table", class_="infobox")
    if box:
        box.decompose()

    cats = raw.get("categories", [])
    dietary = sorted({v for c in cats for k, v in DIETARY.items() if c.lower() == k.lower()})
    cuisines = [re.sub(r" recipes$", "", c) for c in cats
                if c.endswith(" recipes") and not c.startswith(("Recipes", "Easy", "Medium", "Difficult", "Very", "Baking", "Baked",
                                                                "Vegetarian", "Vegan", "Gluten", "Inexpensive", "Kid", "Holiday",
                                                                "Christmas", "Dessert", "Main", "Breakfast", "Deep", "Pan"))]
    difficulty = info["difficulty"]
    if not difficulty:
        for c in cats:
            m = DIFFICULTY_RE.match(c)
            if m:
                difficulty = m.group(1)
    kinds = [c[len("Recipes for "):] for c in cats if c.startswith("Recipes for ")]
    uses = [c[len("Recipes using "):] for c in cats if c.startswith("Recipes using ")]

    title = re.sub(r"^Cookbook:", "", raw["title"])
    root = soup.find("div", class_="mw-parser-output") or soup

    # Walk top-level children; split on h2 headings. Text before the first h2 is the intro.
    sections, cur = [], {"heading": "Introduction", "sub": None, "els": []}
    blocks = []
    for el in root.find_all(["div", "p", "ul", "ol", "dl", "table", "h2", "h3", "h4"], recursive=True):
        if el.name == "div" and "mw-heading" in (el.get("class") or []):
            h = el.find(["h2", "h3", "h4"])
            if h:
                blocks.append(("h" + h.name[1], clean(h.get_text())))
            continue
        if el.name in ("h2", "h3", "h4"):
            if el.parent is not None and "mw-heading" in (el.parent.get("class") or []):
                continue
            blocks.append(("h" + el.name[1], clean(el.get_text())))
        elif el.name in ("p", "ul", "ol", "dl", "table"):
            if el.find_parent(["ul", "ol", "dl", "table"]):
                continue
            blocks.append(("body", el))
    heading, sub, buf = "Introduction", None, []

    def flush():
        if buf:
            sections.append({"heading": heading, "subgroup": sub, "els": list(buf)})
            buf.clear()

    for kind, val in blocks:
        if kind == "h2":
            flush()
            heading, sub = val, None
        elif kind in ("h3", "h4"):
            flush()
            sub = val
        else:
            if val.name == "p" and val.find("a", href=re.compile(r"Cookbook:Table_of_Contents")):
                continue  # navigation bar
            buf.append(val)
    flush()

    out_sections, idx = [], 0
    for s in sections:
        if s["heading"].lower() in SKIP_HEADINGS:
            continue
        typ = "intro" if s["heading"] == "Introduction" else section_type(s["heading"])
        items = []
        for el in s["els"]:
            items += items_text(el)
        if not items:
            continue
        is_list = any(e.name in ("ul", "ol", "table") for e in s["els"])
        if typ in ("procedure",) and any(e.name == "ol" for e in s["els"]):
            text = "\n".join(f"{n}. {t}" for n, t in enumerate(items, 1))
        elif is_list:
            text = "\n".join(f"- {t}" for t in items)
        else:
            text = "\n".join(items)
        out_sections.append({
            "section_index": idx, "section_type": typ, "heading": s["heading"], "subgroup": s["subgroup"],
            "items": items, "text": text,
        })
        idx += 1

    warnings = []
    types = [s["section_type"] for s in out_sections]
    if "ingredients" not in types:
        warnings.append("no ingredients section")
    if "procedure" not in types:
        warnings.append("no procedure section")

    return {
        "source": "wikibooks",
        "doc_id": f"wikibooks:{raw['pageid']}",
        "source_id": str(raw["pageid"]),
        "title": title,
        "url": raw["url"],
        "revision_id": raw["revid"],
        "license": "CC BY-SA",
        "servings": info["servings"],
        "yield": info["yield"],
        "time_text": info["time_text"],
        "difficulty": difficulty,
        "dietary_tags": dietary,
        "cuisines": cuisines,
        "dessert_kinds": kinds,
        "ingredient_tags": uses,
        "categories": cats,
        "sections": out_sections,
        "warnings": warnings,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    args = sys.argv[1:]
    files = [Path(a) for a in args] if args else sorted(RAW_DIR.glob("*.json"))
    n_sec = n_warn = 0
    for f in files:
        doc = parse_recipe(json.loads(f.read_text()))
        (OUT_DIR / f"{doc['source_id']}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2))
        counts = {}
        for s in doc["sections"]:
            counts[s["section_type"]] = counts.get(s["section_type"], 0) + 1
        n_sec += len(doc["sections"])
        w = f"  WARN: {'; '.join(doc['warnings'])}" if doc["warnings"] else ""
        n_warn += bool(doc["warnings"])
        print(f"{doc['title'][:48]:48s} {len(doc['sections']):2d} sections {counts}{w}")
    print(f"\nParsed {len(files)} file(s), {n_sec} sections, {n_warn} with warnings -> {OUT_DIR}/")


if __name__ == "__main__":
    main()
