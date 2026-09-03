# Smart Inventory Scanner

A camera + scale based scanner for food-pantry inventory: point a phone at an item, and it identifies the product, cross-checks its weight, and logs a check-in/check-out event — with a second mode for teaching it brand-new products it's never seen.

Built around the [PseudoAugment](PseudoAugment_Enabling_Smart_Checkout_Adoption_for_New_Classes_Without_Human_Annotation.pdf) paper's approach to onboarding new classes without manual annotation, extended well past its original 5-apple-variety scope into fruits, vegetables, and packaged/canned goods.

## What it does

- **Identifies items several ways**, raced in priority order: a decoded barcode (Open Food Facts → Open Products Facts, checked concurrently, then USDA FoodData Central → UPCitemdb) always wins if recognized; otherwise a confident trained vision classifier; otherwise the OCR-read brand/product text is searched against Open Food Facts directly (auto-resolved if it also confirms a barcode that was decoded but not recognized, otherwise a suggestion); otherwise a less-confident vision guess, or OCR fuzzy-matched against locally-known categories; otherwise a constrained Gemini Vision call as the last resort.
- **Cross-validates with weight** — a connected scale (or a typed-in reading) is fused with the vision guess, and used to figure out *how many* units are on the scale (a bag of 5 apples isn't 5 identical apples).
- **Two modes**: **Online Mode** for everyday fast scanning (non-blocking — start the next item without waiting on one that's still unsure), and **Training Mode** for deliberately teaching it a new product with multiple physical specimens.
- **Learns as it goes** — a barcode match, or anything a human confirms, becomes new training data. New classes need an explicit retrain (incremental or full) before Online Mode recognizes them.
- **Runs on ordinary hardware** — CPU-only inference, a phone browser as the client (no app install), an ESP32 + load cell as the optional scale.

## How an item resolves

```mermaid
flowchart TD
    A[Frame window arrives] --> B["Crop to object bbox\n(core/object_bbox.py)"]
    B --> C1["Barcode: detect + lookup\n(OFF+OPF concurrent, then USDA, then UPCitemdb)"]
    B --> C2[Vision: classify × weight]
    B --> C3["OCR: extract text\n(local, free)"]
    C1 --> D1{Barcode recognized?}
    D1 -- yes --> R1([RESOLVED — barcode wins, conf 1.0])
    D1 -- no --> D2{Vision ≥ 0.85?}
    C2 --> D2
    D2 -- AUTO_ACCEPT --> R2([RESOLVED — vision confident])
    D2 -- no --> D3{"OCR text →\nsearch Open Food Facts?"}
    C3 --> D3
    D3 -- "hit, verified by a decoded barcode" --> R3([RESOLVED — barcode-equivalent, conf 1.0])
    D3 -- "hit, unverified" --> P1([Pending tray — source=ocr_search])
    D3 -- miss/no text --> D4{Vision ≥ 0.50?}
    D4 -- CONFIRM --> P2([Pending tray — source=vision])
    D4 -- no --> D5{OCR match ≥0.6 vs. known classes?}
    D5 -- yes --> P3([Pending tray — source=ocr])
    D5 -- no --> G["Gemini fallback\n(+ OCR text as hint)"]
    G -- hit --> P4([Pending tray — source=gemini])
    G -- fail/unconfigured --> N([needs_human — no suggestion])
```

Barcode, vision, and OCR run **concurrently** (a 3-thread pool) on every frame window; the OCR-driven Open Food Facts search only runs if barcode search came up empty and vision didn't already auto-accept, so it never adds latency to the common case. Every frame is cropped to the object's bounding box first (fast edge-detection localization, not full segmentation) before any of the three run — this both improves OCR/barcode legibility and narrows the gap between the vision model's tightly-cropped training photos and a real camera pointed at a cluttered countertop. A published, more detailed version of this diagram: [Item Resolution Pipeline](https://claude.ai/code/artifact/34b56339-e8d7-4918-b33d-6d989dfeb56a).

## Project layout

```
ml/
  api/server.py            FastAPI app -- REST endpoints + the /ws/scan WebSocket protocol
  core/
    infer.py                Load the trained checkpoint, classify a frame
    barcode_lookup.py        Barcode decode + 3-source lookup fallback chain (OFF -> OPF -> USDA FDC)
    ocr_lookup.py             Local OCR text extraction + fuzzy category matching (RapidOCR/ONNX)
    object_bbox.py            Fast per-frame bounding-box localization (edge detection, not GrabCut)
    pseudo_label.py            GrabCut-based object segmentation -- for onboarding photos, not live frames
    weight_profile.py          Per-class weight stats (median/LL/UL/range), vision+weight fusion
    quantity.py                 Multi-item bag cross-validation (vision instance count vs weight)
    resolve.py                   AUTO_ACCEPT / CONFIRM / UNKNOWN decision fusion
    onboard_new_product.py        Pseudo-labeling + weight filtering for a newly taught product
    frame_log.py                   Rolling raw-frame archive (throttled, auto-pruned) for diagnosis
    dataset.py, model.py, augment.py, video_utils.py   Training-data plumbing
  streaming/
    session.py                Session: per-connection state, dispatches to the active mode's controller
    boundary.py                 Dual-trigger item-boundary detection (weight-settle OR visual/barcode change)
    buffer.py                    Rolling frame buffer with backtrack-by-timestamp
    parallel_resolve.py           Crop -> race barcode/vision/OCR concurrently -> tie-break
    resolution_chain.py            The shared barcode->vision->OCR->Gemini naming chain (both modes call this)
    gemini_fallback.py              Constrained VLM identification, last resort only
  modes/
    online_mode.py            Boundary event -> quantity -> naming chain -> resolve/tray, non-blocking
    training_mode.py            Human-paced multi-specimen capture, no automatic cutoff
  inventory/                 Append-only check-in/check-out ledger (SQLite); current stock computed on read
  usage/                     External API call tracking (hit/miss/error/not_configured) for budget visibility
  settings/                  Runtime-tunable boundary-detection constants (JSON file, admin-editable)
  training/                  train.py (from scratch), finetune.py (incremental, frozen-backbone), retrain_manager.py (background job)
  static/                    index.html (scanner client), admin.html (admin console)
  scripts/                   run_server.ps1 / stop_server.ps1 / generate_dev_cert.ps1, dataset seeding scripts
  tests/                     unit/ (18 files) + system/ (7 files) -- pytest
esp32-scale/                 HX711 load-cell firmware, serves weight as JSON over local WiFi
Start Scanner.bat / Stop Scanner.bat   Double-click launchers (project root)
```

## Setup

```bash
cd ml
pip install -r requirements.txt
```

Copy `.env.example` (project root) to `.env` and fill in whichever keys you have — `.env` is never committed, see `.gitignore`:

```
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-2.5-flash-lite
USDA_FDC_API_KEY=...     # from fdc.nal.usda.gov/api-key-signup.html -- NOT an openFDA key, different agency
```

All three are optional — the barcode chain degrades gracefully through OFF → OPF → USDA → UPCitemdb (skipping whichever isn't configured), and Gemini's absence just means `needs_human` instead of a suggested guess.

## Running it

**Windows, double-click:** `Start Scanner.bat` / `Stop Scanner.bat` at the project root. These wrap `ml/scripts/run_server.ps1` / `stop_server.ps1`, which:
- generate (or refresh) a self-signed dev HTTPS cert at `ml/cache/tls/` covering `localhost` + this machine's current LAN IP(s) — see `ml/scripts/generate_dev_cert.ps1`; a fresh clone starts with none at all (`ml/cache/` is gitignored), and this step is what makes phone camera access over LAN work with no manual setup. Needs OpenSSL, which it looks for on PATH and then at Git for Windows' bundled copy — if truly neither is found it prints why and moves on, falling back to plain HTTP (fine from the same machine, but a phone's browser will then refuse camera access — `getUserMedia` needs a secure context on a non-localhost origin),
- kill anything stale already on port 8000,
- print the local + LAN URLs and log to `ml/cache/server.{out,err}.log`.

**Manually:**
```bash
cd ml
uvicorn api.server:app --host 0.0.0.0 --port 8000
```

Then open `https://<your-ip>:8000/app/index.html` (scanner) or `.../app/admin.html` (admin console) — the admin page has a **Stop server** button as an alternative to the `.bat` file.

## Testing

```bash
cd ml
pytest
```

25 test files: 18 unit (isolated, mocked external calls) + 7 system/e2e (full WebSocket protocol scripted end-to-end via FastAPI's in-process TestClient — no real network, no browser). Every ML_ROOT-derived module is reloaded against a scratch directory per test file (`SCANNER_ML_ROOT` env override) so tests never touch the real `ml/cache/` or `ml/checkpoints/`.

## The admin console

`admin.html` — four sections:
- **Model & Retraining** — deployed vs. pending (untrained) classes, start an incremental or full retrain, live job status/log.
- **Boundary Settings** — the five dual-trigger tuning constants (`settle_window`, `settle_tolerance_g`, `weight_min_change_g`, `visual_diff_threshold`, `coalesce_window_s`), editable at runtime with bounds/descriptions, no restart needed.
- **API Usage** — external call volume (Open Food Facts / Open Products Facts / USDA FDC / Gemini), hit/miss/error/not_configured breakdown, all-time and last-24h, for budget/rate-limit visibility.
- **Inventory** — current stock snapshot, CSV export.

Debug endpoints beyond the UI: `/debug/api-usage*`, `/debug/frame-log` (rolling raw-frame archive stats — file count, disk usage, retention).

## The ESP32 scale (optional)

`esp32-scale/` — HX711 load-cell firmware serving `http://<hostname>.local/weight` as JSON over local WiFi. Tare/calibrate once over serial (`t`, `c<grams>`, `p`); values persist in flash. Not required — the scanner works fine with a manually typed weight or none at all, just with less accuracy.

## Known limitations (as of this commit)

- **Studio-vs-real domain gap**: the Fruits-360-derived classes were trained on white-background studio photos; a live test surfaced real vision misses on countertop lighting/framing for otherwise-known classes (banana, avocado). The bbox-crop step narrows this but doesn't eliminate it — a proper fix is a "deep" partially-unfrozen retrain on a handful of real-condition specimens per class, not yet done.
- **Confident-wrong short-circuit**: if vision confidently predicts its own negative class (`unknown_other`), that resolves the chain immediately — OCR and Gemini never get consulted even though they already ran on the same frames. Not yet fixed.
- **Single-process server**: everything (HTTP, WebSocket, barcode/vision/OCR inference) runs on one Python process's event loop. Heavy per-frame CPU work can starve other requests; a client's network drop can occasionally kill the whole accept loop (a Windows/asyncio ProactorEventLoop quirk) rather than just that connection.
- **No auth** on any endpoint — deliberately deferred, single-instance local deployment only.
- Full ~15-category bulk pull for packaged/canned goods has been scaffolded (`scripts/seed_category_classes.py`) but not run at scale.
