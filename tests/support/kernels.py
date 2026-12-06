"""The source of genomics-interval-kernels at the revision pinned in Cargo.lock.

The Flight transport of result mode stream and the execution nodes of the plans live in the
kernels crate. The tests that check this repository against that code (the end marker of a
stream, the copy audit of TECHNICAL.md) read it from the git checkout cargo made for the build:
`$CARGO_HOME/git/checkouts/genomics-interval-kernels-<hash>/<first 7 digits of the rev>`.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

BALLISTA_DIR = Path(__file__).resolve().parent.parent.parent


def locked_kernels_rev() -> str:
    """The revision of genomics-interval-kernels pinned in Cargo.lock (a git dependency)."""
    lock = (BALLISTA_DIR / "Cargo.lock").read_text()
    block = re.search(r'\[\[package\]\]\nname = "genomics-interval-kernels"\nversion = "[^"]+"\n(source = "[^"]+")?', lock)
    assert block, "genomics-interval-kernels is not in Cargo.lock"
    source = re.search(r'source = "git\+https://github\.com/mkowalewski1282/genomics-interval-kernels\?rev=([0-9a-f]{40})#([0-9a-f]{40})"', block.group(0))
    assert source, f"genomics-interval-kernels is not a git dependency with a pinned rev: {block.group(0)}"
    assert source.group(1) == source.group(2), block.group(0)
    return source.group(2)


def kernels_dir() -> Path:
    """The checkout of the pinned revision (it exists once the binaries are built)."""
    rev = locked_kernels_rev()
    checkouts = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")) / "git" / "checkouts"
    found = sorted(checkouts.glob(f"genomics-interval-kernels-*/{rev[:7]}"))
    assert found, f"no checkout of genomics-interval-kernels {rev[:7]} in {checkouts} (build first: cargo build --bins --locked)"
    return found[0]
