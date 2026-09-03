"""Barcode detection + a three-source lookup fallback chain -- this is Task 1
from the original spec, finally built. For anything with a working barcode,
this is strictly better than the vision classifier: near-instant,
near-perfect accuracy, zero training required.

lookup_barcode() tries, in order, until one succeeds:
  1. Open Food Facts (OFF) -- primary, best food coverage.
  2. Open Products Facts (OPF) -- same organization/software as OFF, same
     request/response shape, just a different host and a non-food catalog
     (hygiene products, cleaning supplies) -- a pantry sometimes stocks those
     too, and this is the cheap second try since it's structurally identical
     to the OFF call.
  3. USDA FoodData Central (FDC) -- reads USDA_FDC_API_KEY from the
     environment (via core.paths' .env loading) and is skipped entirely
     (not an error, not a miss -- see usage/models.py's ApiCallRecord
     docstring on why "not_configured" is tracked separately) if that key
     isn't set. FDC has no dedicated barcode endpoint, so this is a fuzzy
     text search verified after the fact against the candidate's gtinUpc
     field -- see _find_usda_gtin_match()'s docstring.
  4. UPCitemdb -- last resort, and the only one of the four that isn't
     food-specific: a general retail barcode database (scraped marketplace
     listings), so it's what actually catches a barcode that's never going
     to be in a *food* database because the item isn't food at all (a live
     test scanned a gaming mouse box; this is what would have identified
     it instead of burning a slow, costly Gemini vision call on it). Uses
     the free "trial" endpoint -- no signup/API key needed, rate-limited to
     roughly 100 lookups/day.

Every source actually tried (i.e. not skipped for lack of config) gets its
own row in the usage ledger (usage/store.py) via usage.tracking.track_call,
whether it hits or misses -- that's the whole point of Part 2 of this
change: a source that's tried-and-missed hundreds of times a day matters for
budget tracking exactly as much as one that hits.

Also does double duty for the vision side: when a barcode lookup succeeds and
the winning source has a product photo, that photo is legitimately usable
training data for the *category* classifier (unlike raw produce, a can's
label/packaging photo IS what the can looks like on a pantry shelf) -- so
every successful barcode scan quietly grows the visual model's coverage too.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
import time

import cv2
import numpy as np
import requests
from pyzbar.pyzbar import ZBarSymbol
from pyzbar.pyzbar import decode as zbar_decode

from core.paths import ML_ROOT  # noqa: F401 -- import-time side effect: loads .env before USDA_FDC_API_KEY is read (see _lookup_usda), same fix streaming/gemini_fallback.py needed for GEMINI_API_KEY.
from usage.tracking import track_call

# One pooled connection per host (OFF, OPF, USDA, UPCitemdb), reused across
# every lookup for the lifetime of the process -- a fresh requests.get()
# call pays a new TCP+TLS handshake every single time, which on a scan-heavy
# session adds up to real, avoidable latency against hosts we hit
# constantly. Sharing one Session across the ThreadPoolExecutor workers
# below is safe: urllib3's underlying connection pool is thread-safe, and
# nothing here mutates the Session's own state (headers/cookies) mid-flight.
_session = requests.Session()

# Retail product barcodes only -- restricting the symbology set avoids zbar
# wasting time (and occasionally emitting harmless internal assertion
# warnings to stderr) trying to decode formats like PDF417/QRCODE that never
# appear on grocery/pantry packaging.
_RETAIL_SYMBOLS = [
    ZBarSymbol.EAN13, ZBarSymbol.EAN8, ZBarSymbol.UPCA, ZBarSymbol.UPCE,
    ZBarSymbol.CODE128, ZBarSymbol.CODE39, ZBarSymbol.DATABAR, ZBarSymbol.DATABAR_EXP,
]

CACHE_PATH = os.path.join(ML_ROOT, "cache", "barcode_products.json")
OFF_TIMEOUT_S = 5
# Open Food Facts' edge/CDN rejects requests with the default "python-requests/x.y"
# User-Agent (403) -- they require one identifying the app, per their API docs.
# Open Products Facts is the same organization/software, so the same
# requirement (and header) applies there too.
HEADERS = {"User-Agent": "SmartInventoryScanner/1.0 (food pantry inventory tool)"}

OFF_URL = "https://world.openfoodfacts.org/api/v2/product/{barcode}.json"
OPF_URL = "https://world.openproductsfacts.org/api/v2/product/{barcode}.json"
OFF_SEARCH_URL = "https://world.openfoodfacts.org/cgi/search.pl"
USDA_SEARCH_URL = "https://api.nal.usda.gov/fdc/v1/foods/search"
UPCITEMDB_TRIAL_URL = "https://api.upcitemdb.com/prod/trial/lookup"


def detect_barcodes(image_bgr: np.ndarray) -> list[dict]:
    """Return every barcode found in the frame: [{"type": "EAN13", "data": "..."}]."""
    results = zbar_decode(image_bgr, symbols=_RETAIL_SYMBOLS)
    return [{"type": r.type, "data": r.data.decode("utf-8", errors="replace")} for r in results]


def _load_cache() -> dict:
    if not os.path.exists(CACHE_PATH):
        return {}
    with open(CACHE_PATH) as f:
        return json.load(f)


def _save_cache(cache: dict) -> None:
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    with open(CACHE_PATH, "w") as f:
        json.dump(cache, f, indent=2)


def _simplify_category(categories_tags: list[str]) -> str | None:
    """Open Food Facts categories are a granular hierarchy (e.g.
    en:canned-foods -> en:canned-vegetables -> en:canned-green-beans), mixed
    across languages and of wildly varying quality -- a real product's tag
    list can end with junk like "de:Other" rather than anything descriptive.
    We want pantry-shelf-level categories, not exact-SKU level, so this
    prefers the *deepest english-language* tag (most specific, most
    consistent) as a reasonable default -- imperfect for some products, but a
    sane starting point that a human can rename later (renaming just means
    onboarding under a different class_name going forward; nothing here is a
    one-way door)."""
    if not categories_tags:
        return None
    en_tags = [t for t in categories_tags if t.startswith("en:")]
    candidates = en_tags if en_tags else categories_tags

    # OFF's real taxonomy tags are clean lowercase-hyphenated slugs
    # (en:chicken-and-vegetables-soup); occasionally a messy free-text tag
    # gets appended after them (en:Meals  Soups, de:Other) which would
    # otherwise win by being "deepest". Prefer well-formed slugs when any
    # exist, since those are consistently the more specific/reliable ones.
    well_formed = [t for t in candidates if re.fullmatch(r"[a-z]{2}:[a-z0-9]+(-[a-z0-9]+)*", t)]
    ranked = well_formed if well_formed else candidates

    # Deliberately go BROAD, not deep: the vision fallback only needs to
    # roughly place an item on the shelf (soup vs. beans vs. pasta) -- exact
    # identity is the barcode path's job, which already ran and failed here.
    # Category hierarchies get more specific as the list goes on, so take an
    # early-ish entry rather than the deepest one, while skipping the very
    # first (often a broad umbrella like "en:meals" that's too vague to be
    # useful on its own).
    if len(ranked) >= 2:
        pick_idx = min(1, len(ranked) - 1)
    else:
        pick_idx = 0
    chosen = ranked[pick_idx]

    name = chosen.split(":", 1)[-1]  # strip language prefix
    name = re.sub(r"[-_\s]+", " ", name).strip()
    return name.title() if name else None


def _specific_category(categories_tags: list[str]) -> str | None:
    """The deepest well-formed tag in the hierarchy -- e.g. "Potato Crisps"
    or "Salty Snacks" rather than _simplify_category()'s deliberately broad
    "Plant Based Foods" for the same product. Exists for a different
    consumer than _simplify_category(): that one labels VISION TRAINING
    DATA and weight-profile groupings, where broad is correct on purpose
    (a live test's docstring rationale: the vision model can't reliably
    tell apart dozens of hyper-specific snack varieties from a photo, and
    shouldn't be asked to). This one is for a human reading the resolved
    item's category in the UI/ledger, where "Plant Based Foods" for a bag
    of chips was reported as not useful -- a live test scanned Boulder
    Canyon's "Spicy Green Chili Flavored Kettle Style Potato Chips" and
    _simplify_category() returned "Plant Based Foods" (true, but so broad
    it's meaningless next to the exact product name); this returns "Potato
    Crisps" for the same tag list."""
    if not categories_tags:
        return None
    en_tags = [t for t in categories_tags if t.startswith("en:")]
    candidates = en_tags if en_tags else categories_tags
    well_formed = [t for t in candidates if re.fullmatch(r"[a-z]{2}:[a-z0-9]+(-[a-z0-9]+)*", t)]
    ranked = well_formed if well_formed else candidates
    if not ranked:
        return None

    chosen = ranked[-1]  # deepest/most specific -- the opposite end from _simplify_category()
    name = chosen.split(":", 1)[-1]
    name = re.sub(r"[-_\s]+", " ", name).strip()
    return name.title() if name else None


def _normalize_off_family_product(barcode: str, product: dict, source: str) -> dict | None:
    """OFF and OPF return the identical product JSON shape (same
    organization/software) -- this is the one normalization shared by both.
    None if the product has no usable name (nothing worth returning even
    though the API technically found *a* record).

    Carries both `category` (broad -- vision training / weight-profile use,
    see _simplify_category()) and `specific_category` (deep -- human-facing
    display, see _specific_category()) since those two consumers genuinely
    want different granularity from the same tag list."""
    name = product.get("product_name") or None
    if not name:
        return None
    categories_tags = product.get("categories_tags", [])
    brands = product.get("brands") or None
    brand = brands.split(",")[0].strip() if brands else None
    return {
        "barcode": barcode,
        "name": name,
        "brand": brand,
        "category": _simplify_category(categories_tags),
        "specific_category": _specific_category(categories_tags),
        "image_url": product.get("image_url"),
        "off_quantity": product.get("quantity"),
        "source": source,
        "cached_at": time.time(),
    }


def _lookup_off_family(barcode: str, base_url: str, source: str) -> dict | None:
    """Shared GET + parse for Open Food Facts and Open Products Facts.
    Records exactly one usage-ledger row for this attempt (hit/miss/error)
    via track_call, then returns the normalized result dict on a hit or
    None otherwise -- callers never need to know which."""
    with track_call(source, "barcode_lookup", query=barcode, suppress=True) as call:
        resp = _session.get(
            base_url.format(barcode=barcode),
            params={"fields": "product_name,categories_tags,brands,image_url,quantity"},
            headers=HEADERS,
            timeout=OFF_TIMEOUT_S,
        )
        call.http_status = resp.status_code
        resp.raise_for_status()
        data = resp.json()

        if data.get("status") != 1:
            call.mark("miss")
            return None

        result = _normalize_off_family_product(barcode, data.get("product", {}), source)
        if result is None:
            call.mark("miss")
            return None

        call.mark("hit")
        return result

    # Only reached if the `with` block above raised (network error, bad
    # status, unparseable JSON) -- track_call recorded it as outcome="error"
    # and swallowed it (suppress=True); the fallback chain treats an error
    # the same as a miss and just moves on to the next source.
    return None


def _lookup_off(barcode: str) -> dict | None:
    return _lookup_off_family(barcode, OFF_URL, "openfoodfacts")


def _lookup_opf(barcode: str) -> dict | None:
    return _lookup_off_family(barcode, OPF_URL, "openproductsfacts")


def _normalize_gtin(gtin: str | None) -> str:
    """Strip whitespace and leading zeros for comparison. UPC-A codes are
    routinely zero-padded to EAN-13 length (and vice versa) by different
    systems/scanners -- comparing raw strings would reject a lot of genuine
    matches over that purely cosmetic difference."""
    if not gtin:
        return ""
    return gtin.strip().lstrip("0")


def _find_usda_gtin_match(foods: list[dict], barcode: str) -> dict | None:
    """USDA FDC's /foods/search is a fuzzy text search, not a barcode
    lookup -- the barcode string matching *something* about a candidate
    (brand, description, an unrelated numeric field) is not proof that
    candidate actually *is* the scanned product. gtinUpc is the one field
    that can actually confirm it, so every candidate is checked against it;
    anything without a matching gtinUpc is discarded, never returned as a
    guessed/best-effort match."""
    target = _normalize_gtin(barcode)
    if not target:
        return None
    for food in foods:
        if _normalize_gtin(food.get("gtinUpc")) == target:
            return food
    return None


def _lookup_usda(barcode: str) -> dict | None:
    """USDA FoodData Central has no dedicated barcode endpoint, so this
    fuzzy-searches /foods/search using the barcode digits as the free-text
    query (dataType restricted to "Branded", the only FDC category that
    carries a gtinUpc at all), then verifies the result via
    _find_usda_gtin_match() before accepting it -- a search hit that fails
    verification is discarded and recorded as a miss for this source, never
    silently returned as a possibly-wrong product.

    Skipped entirely -- no request made, outcome="not_configured" -- if
    neither USDA_FDC_API_KEY nor FDA_API_KEY is set in the environment
    (accepting the second name is just a convenience for anyone who labels
    their .env entry "FDA" -- confirmed by testing that the two are NOT
    interchangeable in practice: openFDA (api.fda.gov, food recalls/
    enforcement) and USDA FoodData Central (api.nal.usda.gov, the grocery
    UPC/GTIN catalog this module actually needs) are separate agencies with
    separate keys. A key that only works against openFDA will still be
    tried here and will correctly fail/skip -- it does not silently work
    just because the env var happened to be named right). That is
    deliberately distinct from a miss: the source was never actually
    consulted, so it shouldn't read as "asked and it didn't know this
    barcode", and it shouldn't count against USDA's own rate-limit budget."""
    api_key = os.environ.get("USDA_FDC_API_KEY") or os.environ.get("FDA_API_KEY")
    with track_call("usda_fdc", "barcode_lookup", query=barcode, suppress=True) as call:
        if not api_key:
            call.mark("not_configured", error_message="USDA_FDC_API_KEY is not set.")
            return None

        resp = _session.get(
            USDA_SEARCH_URL,
            params={"query": barcode, "dataType": ["Branded"], "api_key": api_key, "pageSize": 5},
            headers=HEADERS,
            timeout=OFF_TIMEOUT_S,
        )
        call.http_status = resp.status_code
        resp.raise_for_status()
        data = resp.json()

        match = _find_usda_gtin_match(data.get("foods", []), barcode)
        if match is None:
            call.mark("miss")
            return None

        name = match.get("description") or None
        if not name:
            call.mark("miss")
            return None

        result = {
            "barcode": barcode,
            "name": name,
            "category": match.get("brandedFoodCategory") or match.get("foodCategory"),
            "image_url": None,  # FDC branded-food records don't carry a product photo
            "off_quantity": match.get("packageWeight"),  # free text like OFF's "quantity", e.g. "15.5 OZ" -- parse_off_quantity_to_grams() handles it the same way
            "source": "usda_fdc",
            "cached_at": time.time(),
        }
        call.mark("hit")
        return result

    return None


def _simplify_upcitemdb_category(category: str | None) -> str | None:
    """UPCitemdb's `category` field is free text, sometimes a '>'-delimited
    hierarchy (e.g. "Health & Beauty > Personal Care > ...") contributed by
    whichever marketplace listing it was scraped from -- inconsistent
    depth/quality across items, so this just takes the first (broadest,
    most reliably present) segment. Same "good enough to place it on a
    shelf, exact identity already came from the barcode itself" bar
    _simplify_category() applies to Open Food Facts' taxonomy."""
    if not category:
        return None
    first = category.split(">")[0].strip()
    return first or None


def _lookup_upcitemdb(barcode: str) -> dict | None:
    """General (non-food) UPC/barcode lookup -- the catch-all for whatever
    OFF/OPF/USDA don't carry, since none of those three are meant to cover
    electronics, household goods, or anything else that isn't groceries.
    Uses the free "trial" endpoint: no API key or signup required, but
    rate-limited (roughly 100 lookups/day, shared across every trial user
    hitting it from this network) -- fine for a pantry's occasional
    non-food scan, not meant for high volume. A paid key would need
    different auth (a `user_key`/`key_type` header pair per UPCitemdb's
    docs, not just a query param) -- deliberately not wired up here since
    getting that wrong would fail silently; add it later against the
    current docs if the trial tier's ceiling actually becomes a problem."""
    with track_call("upcitemdb", "barcode_lookup", query=barcode, suppress=True) as call:
        resp = _session.get(
            UPCITEMDB_TRIAL_URL,
            params={"upc": barcode},
            headers=HEADERS,
            timeout=OFF_TIMEOUT_S,
        )
        call.http_status = resp.status_code
        resp.raise_for_status()
        data = resp.json()

        code = data.get("code")
        if code != "OK":
            # Trial-tier throttling ("OVER_QUOTA_...") and bad-input
            # responses come back as HTTP 200 with a non-"OK" code, not a
            # 4xx/5xx -- this is a failed attempt (we don't actually know
            # whether the source has the product), not a clean "doesn't
            # have it", so it's tracked as an error, not a miss.
            call.mark("error", error_message=data.get("message") or f"UPCitemdb returned code={code!r}")
            return None

        items = data.get("items") or []
        if not items:
            call.mark("miss")
            return None

        item = items[0]
        name = item.get("title") or item.get("description") or None
        if not name:
            call.mark("miss")
            return None

        images = item.get("images") or []
        result = {
            "barcode": barcode,
            "name": name,
            "category": _simplify_upcitemdb_category(item.get("category")),
            "image_url": images[0] if images else None,
            "off_quantity": None,  # no field here reliably maps to a parseable mass -- see parse_off_quantity_to_grams()'s conservatism note
            "source": "upcitemdb",
            "cached_at": time.time(),
        }
        call.mark("hit")
        return result

    return None


# A miss/error just isn't cached to disk at all (unlike a hit -- see
# lookup_barcode()'s cache above): a food-only miss today could become a
# hit tomorrow as OFF/OPF/USDA's catalogs grow, so it's never treated as a
# permanent negative. But within a short window, the SAME barcode getting
# re-detected across nearby boundary events (an item held/re-approached,
# or -- the case a live test surfaced -- several separate resolution
# attempts a few seconds/minutes apart for one item that just isn't going
# to resolve) was re-running the full 4-source external chain from
# scratch every single time. This process-lifetime, in-memory dict (not
# persisted -- deliberately short-lived, unlike the hit cache) remembers
# "already tried and missed" per barcode for RECENT_MISS_WINDOW_S so a
# repeat within that window skips straight to "still nothing" instead of
# re-querying every source.
RECENT_MISS_WINDOW_S = 10.0
_recent_misses: dict[str, float] = {}


def lookup_barcode(barcode: str, use_cache: bool = True) -> dict | None:
    """Local cache -> Open Food Facts -> Open Products Facts -> USDA
    FoodData Central -> UPCitemdb. Returns None if none of the four has it
    (caller should fall back to the manual/onboarding flow, or
    search_off_by_text() below if OCR read anything usable off the
    packaging). See the module docstring for the full rationale and the
    usage-tracking contract, and RECENT_MISS_WINDOW_S above for the
    short-lived miss dedup.

    OFF and OPF -- both free, unlimited, same organization/software, and
    the two most likely to actually have a pantry item -- are queried
    CONCURRENTLY rather than one after another: previously a miss on OFF
    paid its full timeout before OPF's own timeout even started, which on
    an item neither source recognizes was the dominant chunk of the actual
    live complaint that prompted this ("barcode takes really long").
    Priority is still exact (an OFF hit wins over an OPF hit even if OPF's
    response lands first) -- concurrency only changes when OPF's request
    goes out, never whether its result can win.

    USDA and UPCitemdb deliberately stay sequential, each only attempted if
    every source before it missed, exactly as before: UPCitemdb's free tier
    is capped at roughly 100 lookups/day (see its own docstring), so firing
    it alongside USDA "just in case" would mean paying that quota on every
    scan USDA alone would have answered, not only the ones that genuinely
    need it.
    """
    cache = _load_cache()
    if use_cache and barcode in cache:
        return cache[barcode]

    if use_cache:
        missed_at = _recent_misses.get(barcode)
        if missed_at is not None and time.time() - missed_at < RECENT_MISS_WINDOW_S:
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        off_future = executor.submit(_lookup_off, barcode)
        opf_future = executor.submit(_lookup_opf, barcode)
        off_result = off_future.result()
        opf_result = opf_future.result()

    for result in (off_result, opf_result):
        if result is not None:
            cache[barcode] = result
            _save_cache(cache)
            _recent_misses.pop(barcode, None)
            return result

    for source_fn in (_lookup_usda, _lookup_upcitemdb):
        result = source_fn(barcode)
        if result is not None:
            cache[barcode] = result
            _save_cache(cache)
            _recent_misses.pop(barcode, None)
            return result

    _recent_misses[barcode] = time.time()
    return None


def search_off_by_text(query_text: str, verify_barcode: str | None = None) -> dict | None:
    """Free-text product search against Open Food Facts, for when a
    barcode was either undecodable or decoded but not recognized by
    lookup_barcode()'s four sources, yet OCR still read usable text off
    the packaging (brand, product name) -- see
    streaming/parallel_resolve.py's resolution_source="ocr_search" for
    where this gets called. This is a fuzzier signal than an exact barcode
    match (a text search can return a similarly-named but wrong product),
    so a plain hit here should be treated as a suggestion needing a human's
    confirmation, not auto-accepted.

    The one exception: pass `verify_barcode` (the digits actually decoded
    off the packaging, even though lookup_barcode() didn't recognize them)
    and, if any candidate the search turns up carries that exact code in
    its own `code` field, this returns that candidate with
    result["verified_by_barcode"] = True -- same verification pattern
    _find_usda_gtin_match() already uses for USDA. That's no longer a fuzzy
    text guess: a barcode WAS read, OFF's search index just happens to be
    where the record for it turned up (its dedicated /product/{barcode}
    lookup can miss a barcode that a broader search still finds, e.g. under
    a slightly different stored code), so it's as trustworthy as an
    ordinary barcode hit and callers may treat it that way.
    """
    if not query_text or not query_text.strip():
        return None
    with track_call("openfoodfacts", "text_search", query=query_text, suppress=True) as call:
        resp = _session.get(
            OFF_SEARCH_URL,
            params={
                "search_terms": query_text,
                "search_simple": 1,
                "action": "process",
                "json": 1,
                "page_size": 5,
            },
            headers=HEADERS,
            timeout=OFF_TIMEOUT_S,
        )
        call.http_status = resp.status_code
        resp.raise_for_status()
        data = resp.json()

        products = data.get("products") or []
        if not products:
            call.mark("miss")
            return None

        chosen = products[0]
        verified = False
        if verify_barcode:
            target = _normalize_gtin(verify_barcode)
            for candidate in products:
                if target and _normalize_gtin(candidate.get("code")) == target:
                    chosen = candidate
                    verified = True
                    break

        result = _normalize_off_family_product(
            chosen.get("code") or verify_barcode or "", chosen, "openfoodfacts_text_search"
        )
        if result is None:
            call.mark("miss")
            return None
        result["verified_by_barcode"] = verified

        call.mark("hit")
        return result

    return None


# Grams-per-unit for every mass unit this parses. Deliberately narrow:
# volumes (ml/l/etc) are NOT here -- converting those to mass needs a
# density we don't have and shouldn't assume, so a volume-only quantity
# string simply fails to match and parse_off_quantity_to_grams() returns
# None for it, same as anything else unparseable.
_UNIT_TO_GRAMS_PER = {
    "g": 1.0, "gram": 1.0, "grams": 1.0,
    "kg": 1000.0, "kgs": 1000.0, "kilogram": 1000.0, "kilograms": 1000.0,
    "oz": 28.3495, "ozs": 28.3495, "ounce": 28.3495, "ounces": 28.3495,
    "lb": 453.592, "lbs": 453.592, "pound": 453.592, "pounds": 453.592,
}
# Longest alternatives first so e.g. "kgs" doesn't get short-matched as "kg"
# and left with a trailing "s" that then fails the \b boundary check.
_UNIT_ALTERNATION = "|".join(sorted(_UNIT_TO_GRAMS_PER, key=len, reverse=True))
_QUANTITY_RE = re.compile(rf"(\d+(?:[.,]\d+)?)\s*({_UNIT_ALTERNATION})\b")
# Multipacks ("24x330ml", "6 x 100g", even "1 x 400g") -- bail out rather
# than guess which number is the per-unit weight and which is the count.
_MULTIPACK_RE = re.compile(r"\d+\s*[x×]\s*\d")


def parse_off_quantity_to_grams(quantity_str: str | None) -> float | None:
    """Best-effort parse of Open Food Facts' free-text `quantity` field
    (e.g. "400 g", "1 kg", "12 oz") into a single mass in grams.

    Deliberately conservative: `quantity` is free text entered by OFF
    volunteers with wildly inconsistent formatting, and a wrong parse
    silently poisons a class's real weight profile with a bad number --
    much harder to notice or undo than just skipping the sample. So this
    only handles the unambiguous case (one number, one recognized mass
    unit) and returns None for everything else: multipacks, volumes with no
    density conversion (ml/L), and anything missing or unparseable.
    """
    if not quantity_str or not isinstance(quantity_str, str):
        return None

    text = quantity_str.strip().lower()
    if not text:
        return None

    if _MULTIPACK_RE.search(text):
        return None

    match = _QUANTITY_RE.search(text)
    if not match:
        return None

    try:
        number = float(match.group(1).replace(",", "."))
    except ValueError:
        return None

    grams = number * _UNIT_TO_GRAMS_PER[match.group(2)]
    return round(grams, 2)


def fetch_product_image(image_url: str) -> np.ndarray | None:
    """Download a product's OFF photo, decoded and ready to feed into the
    training pipeline as a whole-frame example (not run through the
    top-view GrabCut segmentation built for fruit -- OFF photos have
    arbitrary framing/background, so they're used as-is, category-labeled)."""
    if not image_url:
        return None
    try:
        resp = _session.get(image_url, headers=HEADERS, timeout=OFF_TIMEOUT_S)
        resp.raise_for_status()
    except requests.RequestException:
        return None
    arr = np.frombuffer(resp.content, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)
