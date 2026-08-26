"""Mode-specific orchestration for the continuous camera stream.

streaming/session.py's Session class owns the shared bookkeeping (the
FrameBuffer, the pending tray, the results feed) and dispatches every call
to one of these mode controllers depending on which mode the session was
opened in:

  - online_mode.py    fast, non-blocking, many-items-per-session: boundary
                       detection -> the shared naming chain
                       (streaming/resolution_chain.py) -> quantity
                       cross-validation -> inventory write, per item,
                       without ever blocking on a human.
  - training_mode.py   deliberate, one-product-at-a-time: the same shared
                       naming chain resolved synchronously up front, then a
                       human-paced multi-specimen capture loop with no
                       early cutoff, then one onboarding call across every
                       specimen's frames.

Neither module talks to a transport layer (WebSocket bytes, JSON) -- that's
a later stage; these operate purely on in-memory frames/dicts, same as
Session itself.
"""
