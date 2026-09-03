"""Online Mode orchestration: boundary event -> quantity cross-validation
-> the shared naming chain (streaming/resolution_chain.py) -> inventory
write, used by streaming.session.Session when mode="online".

This module never touches Session's own bookkeeping (buffer/boundary/
pending_tray/results_feed) directly except through the dict/list mutations
below -- Session.push_frame()/push_weight()/confirm_pending_item() are thin
dispatches straight into OnlineModeController's methods of the same name;
this is where the actual decision logic (what counts as "resolved", what
goes to the tray, what gets onboarded) lives, kept out of session.py so
that file stays pure bookkeeping/dispatch.

Non-blocking by construction: push_frame()/push_weight() only ever append
to the buffer, run the boundary detector, and -- if a boundary just
closed -- resolve *that one item* synchronously in-process (no network
round-trip to a human is ever awaited here). An item that cannot resolve
outright is filed into the pending tray and returned to; the calling
Session is completely free to keep taking new push_frame() calls for the
next item regardless of how many items are already sitting in the tray.
"""
from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import cv2

from core import barcode_lookup as bl
from core import onboard_new_product as onboard_mod
from core import weight_profile as wp
from core.quantity import QuantityResult, resolve_quantity
from inventory import store as inv_store
from inventory.models import InventoryEvent
from modes._onboard_bridge import onboard_frames
from streaming.resolution_chain import ChainResult, run_naming_chain, slugify

# Boundary events fire once weight/visual settling has already lagged
# behind the item actually appearing (see streaming/buffer.py's module
# docstring) -- this covers that lag plus a little slack for a slow
# placement, without reaching back far enough to pull in the *previous*
# item's tail frames too.
DEFAULT_WINDOW_LOOKBACK_S = 3.0

_SOURCE_LABELS = {
    "barcode": "barcode_match",
    "ocr": "ocr_confirmed",
    "ocr_search": "ocr_search_confirmed",
    "gemini": "gemini_confirmed",
    "none": "human_manual",
}


def _add_barcode_image_as_training_data(product: dict) -> bool:
    """Save Open Food Facts' product photo as a training example for its
    category. Ported from the retired scan_pipeline.py's identically-named
    helper -- this is real functionality (every barcode match quietly grows
    visual training coverage too), not dead code, so it moved here rather
    than being dropped along with that module. Not run through the
    fruit-oriented GrabCut segmentation -- OFF photos have arbitrary
    framing/background, so the whole photo is used as-is (full opacity),
    category-labeled. Keyed by barcode so re-scanning the same product
    doesn't keep piling up duplicate copies."""
    category = product.get("category")
    image_url = product.get("image_url")
    if not category or not image_url:
        return False

    img = bl.fetch_product_image(image_url)
    if img is None:
        return False

    # Read via the module reference (not a name imported once at module load)
    # so this always sees onboard_mod's current CROP_CACHE_DIR, including in
    # tests that reload core.onboard_new_product after scratch_ml_root sets
    # SCANNER_ML_ROOT -- see tests/system/test_online_mode_e2e.py's
    # _reload_ml_modules() docstring for why that matters.
    out_dir = os.path.join(onboard_mod.CROP_CACHE_DIR, slugify(category))
    os.makedirs(out_dir, exist_ok=True)
    rgba = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = 255
    cv2.imwrite(os.path.join(out_dir, f"off_{product['barcode']}.png"), rgba)
    return True


def _add_off_quantity_as_weight_sample(product: dict) -> float | None:
    """Open Food Facts' declared package weight (product["off_quantity"],
    e.g. "400 g"), when it parses cleanly to a single mass, is a real
    per-item weight measurement for this category -- feed it into the
    weight profile the same way a confirmed onboarding scan would, just
    from a different source. Ported from scan_pipeline.py's
    identically-named helper for the same reason as
    _add_barcode_image_as_training_data above. Caller is expected to have
    already checked product["category"] is set."""
    grams = bl.parse_off_quantity_to_grams(product.get("off_quantity"))
    if grams is None:
        return None

    profiles = wp.load_profiles()
    wp.add_samples(profiles, slugify(product["category"]), [grams], source="off_declared_weight")
    wp.save_profiles(profiles)
    return grams


@dataclass
class PendingItem:
    """One boundary-segmented item sitting in the tray, waiting on a human:
    either to tap-confirm a CONFIRM-level vision guess or a Gemini guess
    (reason="needs_confirm"), or to type in a name outright because neither
    vision nor Gemini produced anything usable (reason="needs_human")."""

    item_id: str
    created_at: float
    frames: list
    weight_g: float | None
    chain_result: ChainResult
    quantity_detail: QuantityResult | None
    reason: str


@dataclass
class ResolvedItem:
    """One item that made it into the session's results feed -- either
    auto-resolved (barcode match / confident vision, no human involved:
    auto=True) or resolved via a tray confirmation (auto=False)."""

    item_id: str
    class_name: str
    quantity: int
    weight_g: float | None
    source: str
    confidence: float
    auto: bool
    inventory_event_id: int
    quantity_detail: QuantityResult | None
    onboarded: bool
    resolved_at: float = field(default_factory=time.time)
    trace: list = field(default_factory=list)  # ChainResult.trace -- what the backend actually did for this item


class OnlineModeController:
    def __init__(
        self,
        classifier: Any,
        category_list: list[str] | None = None,
        gemini_fn=None,
        detect_barcodes_fn=None,
        lookup_barcode_fn=None,
        search_text_fn=None,
        window_lookback_s: float = DEFAULT_WINDOW_LOOKBACK_S,
    ):
        self.classifier = classifier
        self.category_list = category_list
        self.gemini_fn = gemini_fn
        self.detect_barcodes_fn = detect_barcodes_fn
        self.lookup_barcode_fn = lookup_barcode_fn
        self.search_text_fn = search_text_fn
        self.window_lookback_s = window_lookback_s

    # -- Session dispatch entry points ------------------------------------

    def push_frame(self, session, frame, weight_g=None, timestamp=None):
        entry = session.buffer.push(frame, weight_g, timestamp)
        event = session.boundary.observe(frame=frame, weight_g=weight_g, timestamp=entry.timestamp)
        if event is not None:
            self._handle_boundary_event(session, event)
        return entry

    def push_weight(self, session, weight_g, timestamp=None):
        entry = session.buffer.push(None, weight_g, timestamp)
        event = session.boundary.observe(frame=None, weight_g=weight_g, timestamp=entry.timestamp)
        if event is not None:
            self._handle_boundary_event(session, event)
        return entry

    def flush(self, session):
        """Force out a still-pending boundary event (e.g. end of stream)
        rather than silently losing it."""
        event = session.boundary.flush()
        if event is not None:
            self._handle_boundary_event(session, event)

    def confirm_pending_item(self, session, item_id, class_name=None, quantity=None, accept=True):
        pending = session.pending_tray.get(item_id)
        if pending is None:
            raise KeyError(f"No pending item with id {item_id!r}.")

        if not accept:
            del session.pending_tray[item_id]
            return None

        final_class_name = class_name or pending.chain_result.class_name
        if not final_class_name:
            raise ValueError(
                "This pending item has no suggested class_name (Gemini was "
                "unavailable or failed) -- confirm_pending_item() needs an "
                "explicit class_name for it."
            )

        resolved = self._finalize_item(
            session,
            item_id=item_id,
            frames=pending.frames,
            weight_g=pending.weight_g,
            chain_result=pending.chain_result,
            quantity_detail=pending.quantity_detail,
            quantity_override=quantity,
            class_name_override=final_class_name,
            human_confirmed=True,
        )
        del session.pending_tray[item_id]
        return resolved

    # -- internal machinery ------------------------------------------------

    def _handle_boundary_event(self, session, event) -> None:
        window = session.boundary.window_for(event, session.buffer, lookback_s=self.window_lookback_s)
        frames = [e.frame for e in window if e.frame is not None]

        weight_g = event.weight_g
        if weight_g is None:
            weights = [e.weight_g for e in window if e.weight_g is not None]
            weight_g = weights[-1] if weights else None

        profiles = wp.load_profiles()

        # Quantity cross-validation runs first, same order core.resolve's
        # resolve_scan() uses: a bag's *total* weight is not comparable to
        # a single class's per-unit weight profile, so a per-unit weight is
        # derived before the naming chain's own vision/weight fusion runs
        # -- feeding it the raw total instead would make an ordinary
        # multi-item bag look like one wildly-overweight outlier item.
        quantity_detail: QuantityResult | None = None
        unit_weight_g = weight_g
        if weight_g is not None and frames:
            quantity_detail = resolve_quantity(frames[-1], weight_g, self.classifier, profiles)
            unit_weight_g = weight_g / quantity_detail.quantity

        chain_result = run_naming_chain(
            frames,
            self.classifier,
            weight_g=unit_weight_g,
            profiles=profiles,
            category_list=self.category_list,
            gemini_fn=self.gemini_fn,
            detect_barcodes_fn=self.detect_barcodes_fn,
            lookup_barcode_fn=self.lookup_barcode_fn,
            search_text_fn=self.search_text_fn,
        )

        item_id = uuid.uuid4().hex
        if chain_result.status == "resolved":
            self._finalize_item(
                session,
                item_id=item_id,
                frames=frames,
                weight_g=weight_g,
                chain_result=chain_result,
                quantity_detail=quantity_detail,
                quantity_override=None,
                class_name_override=None,
                human_confirmed=False,
            )
        else:
            session.pending_tray[item_id] = PendingItem(
                item_id=item_id,
                created_at=time.time(),
                frames=frames,
                weight_g=weight_g,
                chain_result=chain_result,
                quantity_detail=quantity_detail,
                reason=chain_result.status,
            )

    def _finalize_item(
        self,
        session,
        item_id: str,
        frames: list,
        weight_g: float | None,
        chain_result: ChainResult,
        quantity_detail: QuantityResult | None,
        quantity_override: int | None,
        class_name_override: str | None,
        human_confirmed: bool,
    ) -> ResolvedItem:
        raw_class_name = class_name_override or chain_result.class_name
        if not raw_class_name:
            raise ValueError("Cannot finalize an item with no resolved class_name.")
        class_name = slugify(raw_class_name)

        quantity = quantity_override if quantity_override is not None else (
            quantity_detail.quantity if quantity_detail is not None else 1
        )

        if chain_result.source == "vision":
            source_label = "vision_confirmed_by_human" if human_confirmed else "vision_match"
        else:
            source_label = _SOURCE_LABELS.get(chain_result.source, "human_manual")

        # Onboarding mirrors scan_pipeline.py's two learning branches: a
        # barcode match always contributes its own scan frames as extra
        # training data for that category (same as
        # scan_pipeline._add_scan_frames_as_training_data), and any item
        # that needed a human's involvement (a CONFIRM-level vision guess,
        # a Gemini guess, or a bare manual name) is uncertain/new enough to
        # run full onboarding on, same as scan_pipeline's
        # "learned_new_class" branch. A confident, unaided AUTO_ACCEPT
        # vision match needs neither -- the model was already sure, so
        # there's nothing new to learn from this particular scan.
        # Vision training data is labeled by the BROAD category, not the
        # exact-SKU class_name a barcode match now resolves to (see
        # streaming/resolution_chain.py's barcode branch) -- onboarding a
        # vision class per exact product ("Spicy Green Chili Flavored
        # Kettle Style Potato Chips" as its own class with a handful of
        # crops) would fragment training data the classifier could never
        # usefully discriminate; core.barcode_lookup._simplify_category()
        # exists specifically to keep this grouping broad. Non-barcode
        # sources (a human confirming a CONFIRM/Gemini guess, or typing a
        # bare name) have no separate category concept -- class_name IS
        # the right label there, same as before this split.
        onboarded = False
        if frames and (chain_result.source == "barcode" or human_confirmed):
            training_label = class_name
            if chain_result.source == "barcode" and chain_result.barcode_product:
                training_label = slugify(chain_result.barcode_product.get("category") or class_name)
            try:
                onboard_frames(frames, training_label, weight_g)
                onboarded = True
            except ValueError:
                onboarded = False

        # A barcode match also quietly seeds two more sources of real
        # training data, same as scan_pipeline.py used to before it was
        # retired: Open Food Facts' own product photo for the category, and,
        # when OFF's declared package weight parses cleanly, a real
        # weight-profile sample for that category. Both are free side
        # effects of a barcode already being trusted at confidence 1.0,
        # independent of whether the user's own scan frames onboarded above.
        if chain_result.source == "barcode" and chain_result.barcode_product:
            product = chain_result.barcode_product
            _add_barcode_image_as_training_data(product)
            if product.get("category"):
                _add_off_quantity_as_weight_sample(product)

        event = InventoryEvent(
            station_id=session.station_id,
            class_name=class_name,
            event_type=session.direction,
            quantity=quantity,
            barcode=chain_result.barcode,
            weight_g=weight_g,
            source=source_label,
            confidence=chain_result.confidence,
        )
        event_id = inv_store.append_event(event)

        resolved = ResolvedItem(
            item_id=item_id,
            class_name=class_name,
            quantity=quantity,
            weight_g=weight_g,
            source=source_label,
            confidence=chain_result.confidence,
            auto=not human_confirmed,
            inventory_event_id=event_id,
            quantity_detail=quantity_detail,
            onboarded=onboarded,
            trace=chain_result.trace,
        )
        session.results_feed.append(resolved)
        return resolved
