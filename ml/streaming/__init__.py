"""Speed-oriented primitives for the continuous-camera "Online Mode".

The live product is moving from record-a-video/upload/process-once to a
continuous stream where items get identified as fast as possible. This
package holds the standalone building blocks that a later streaming
session/mode module will wire together:

  - buffer.py           rolling frame+weight ring buffer with backtracking
  - boundary.py          dual-trigger (weight-settle + visual/barcode) item
                          boundary detection, with short-window coalescing
  - parallel_resolve.py  concurrent barcode-vs-vision resolution over a
                          fixed frame window, with a barcode-always-wins
                          tie-break
  - gemini_fallback.py   constrained VLM identification as a last resort

None of these modules open a real socket/session yet -- they operate on
frame lists / incremental push calls fed by the caller. Wiring them into an
actual live session is a later stage, not this package's job.
"""
