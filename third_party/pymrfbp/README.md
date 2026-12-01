# Author source snapshots

The active implementation loads `v1_0`, pinned to author tag v1.0, commit `5c231a73aa4e8ea1b01dc9d0b574ab64d13b4bee`. Source bytes are unchanged and checked against `v1_0/UPSTREAM.json`. Tests also check the original example phantom's hash.

The top-level `astra_plugin.py` and `UPSTREAM.json` describe a later snapshot retained for the version audit. That plugin is not loaded by the current reconstruction path.

Compatibility code is outside the snapshots, in `Solver/mrFBPReference.py`. See the project's `MRFBP.md` for changes and validation limits. License: GPL-3.0-or-later; see `COPYING` and retained source headers.
