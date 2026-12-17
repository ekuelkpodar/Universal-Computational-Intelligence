# SLICOT CAREX / DAREX example definitions

`validation/carex.py` transcribes example definitions and closed-form solutions from SLICOT's benchmark
generators BB01AD (CAREX) and BB02AD (DAREX), read in the SLICOT reference library
(https://github.com/SLICOT/SLICOT-Reference) at commit 5eeb845d84f5a60f6069754b7819dad468951933.
No SLICOT source file or data file is stored in this repository. SLICOT is distributed under the
BSD-3-Clause licence reproduced in `LICENSE` in this folder (Copyright (c) 1996-2026, The SLICOT Team).

Each transcribed example is checked in `validation/carex.py`: its exact solution must satisfy its
Riccati equation to 1e-30 relative in 50-digit arithmetic and must be the stabilizing solution.
