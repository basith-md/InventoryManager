"""Training Mode orchestration: the shared naming chain
(streaming/resolution_chain.py) resolved synchronously up front, then a
human-paced, no-early-cutoff multi-specimen capture loop, then one
onboarding call across every specimen's frames, then an optional inventory
check-in -- used by streaming.session.Session when mode="training".

Unlike Online Mode, nothing here reacts to a BoundaryDetector -- specimen
boundaries are entirely human-driven (next_specimen()/finish_capture()).
That's the whole point of this mode: the human is deliberately showing one
physical unit at a time and saying so out loud (well, via a button press),
not relying on an automatic weight/visual segmentation heuristic that might
cut a capture short the moment it *thinks* it recognizes the item -- the
goal here is collecting real training data, not a fast answer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core import weight_profile as wp
from core.quantity import QuantityResult, resolve_quantity
from inventory import store as inv_store
from inventory.models import InventoryEvent
from modes._onboard_bridge import onboard_frames
from streaming.resolution_chain import ChainResult, run_naming_chain, slugify


@dataclass
class Specimen:
    frames: list = field(default_factory=list)
    weight_g: float | None = None


class TrainingModeController:
    def __init__(
        self,
        classifier: Any,
        category_list: list[str] | None = None,
        gemini_fn=None,
        detect_barcodes_fn=None,
        lookup_barcode_fn=None,
        search_text_fn=None,
    ):
        self.classifier = classifier
        self.category_list = category_list
        self.gemini_fn = gemini_fn
        self.detect_barcodes_fn = detect_barcodes_fn
        self.lookup_barcode_fn = lookup_barcode_fn
        self.search_text_fn = search_text_fn

        self.naming_result: ChainResult | None = None
        self.class_name: str | None = None
        self.specimens: list[Specimen] = []
        self._current = Specimen()
        self._capture_done = False

    # -- naming: same chain as Online Mode, resolved synchronously up front

    def resolve_name(self, session, frames: list, weight_g: float | None = None) -> ChainResult:
        profiles = wp.load_profiles()
        chain_result = run_naming_chain(
            frames,
            self.classifier,
            weight_g=weight_g,
            profiles=profiles,
            category_list=self.category_list,
            gemini_fn=self.gemini_fn,
            detect_barcodes_fn=self.detect_barcodes_fn,
            lookup_barcode_fn=self.lookup_barcode_fn,
            search_text_fn=self.search_text_fn,
        )
        self.naming_result = chain_result
        if chain_result.status == "resolved":
            self.class_name = chain_result.class_name
        return chain_result

    def confirm_name(self, class_name: str) -> str:
        """Human confirms (or overrides, or supplies outright when the
        chain came back needs_confirm/needs_human) the final name."""
        self.class_name = slugify(class_name)
        return self.class_name

    # -- guided capture, no early cutoff ------------------------------------

    def push_frame(self, session, frame, weight_g=None, timestamp=None):
        if self._capture_done:
            raise RuntimeError("Capture already finished for this session -- open a new session to capture more.")
        session.buffer.push(frame, weight_g, timestamp)
        self._current.frames.append(frame)
        if weight_g is not None:
            self._current.weight_g = weight_g

    def push_weight(self, session, weight_g, timestamp=None):
        if self._capture_done:
            raise RuntimeError("Capture already finished for this session -- open a new session to capture more.")
        session.buffer.push(None, weight_g, timestamp)
        self._current.weight_g = weight_g

    def next_specimen(self) -> None:
        """Human signals: this physical specimen is done, the next frames
        pushed belong to a new one. No early/automatic version of this call
        exists anywhere in this class -- that's the point."""
        if not self._current.frames:
            raise ValueError("No frames captured yet for the current specimen -- push_frame() first.")
        self.specimens.append(self._current)
        self._current = Specimen()

    def finish_capture(self, session, write_checkin: bool = False, quantity: int | None = None) -> dict:
        if self._current.frames:
            self.next_specimen()  # auto-close a final specimen the human didn't explicitly close
        if not self.specimens:
            raise ValueError("No specimens captured -- push_frame()/next_specimen() at least once first.")
        if not self.class_name:
            raise ValueError("No class_name resolved/confirmed yet -- call resolve_name()/confirm_name() first.")

        all_frames = [f for specimen in self.specimens for f in specimen.frames]
        specimen_weights = [s.weight_g for s in self.specimens if s.weight_g is not None]
        total_weight_g = sum(specimen_weights) if specimen_weights else None

        onboard_result = onboard_frames(all_frames, self.class_name, total_weight_g)
        self._capture_done = True

        checkin: dict | None = None
        if write_checkin:
            qty = quantity
            quantity_detail: QuantityResult | None = None
            if qty is None:
                if total_weight_g is not None:
                    profiles = wp.load_profiles()
                    quantity_detail = resolve_quantity(all_frames[-1], total_weight_g, self.classifier, profiles)
                    qty = quantity_detail.quantity
                else:
                    qty = len(self.specimens)  # count-based good, no weight signal at all
            event = InventoryEvent(
                station_id=session.station_id,
                class_name=self.class_name,
                event_type="check_in",
                quantity=qty,
                weight_g=total_weight_g,
                source="training_onboarding",
                confidence=1.0,
            )
            event_id = inv_store.append_event(event)
            checkin = {"inventory_event_id": event_id, "quantity": qty, "quantity_detail": quantity_detail}

        result = {
            "class_name": self.class_name,
            "specimens_captured": len(self.specimens),
            "frames_used": len(all_frames),
            "total_weight_g": total_weight_g,
            "onboard_result": onboard_result,
            "checkin": checkin,
        }
        session.results_feed.append(result)
        return result
