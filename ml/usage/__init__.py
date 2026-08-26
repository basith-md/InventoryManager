"""External API call usage tracking: every request this project makes to a
third-party service (Open Food Facts, Open Products Facts, USDA FoodData
Central, Gemini) gets one ApiCallRecord logged to a small SQLite ledger, so a
human can watch call volume against free-tier/rate-limit budgets and debug
failures. See usage/store.py for the design rationale (it mirrors
inventory/store.py's append-only SQLite pattern) and usage/tracking.py for
the track_call() helper call sites use to record a call with minimal
boilerplate.
"""
