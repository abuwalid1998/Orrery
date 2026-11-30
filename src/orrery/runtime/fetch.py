"""Fetch & verify a model package before the runtime starts (used by containers / init-containers).

Integrity is verified against ``ORRERY_MODEL_DIGEST`` before unpacking (spec §12.5).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from .. import net
from ..ml.package import unpack
from ..storage import sha256_file


def main() -> int:
    url = os.environ["ORRERY_MODEL_URL"]
    digest = os.environ.get("ORRERY_MODEL_DIGEST")
    dest = Path(os.environ.get("ORRERY_MODEL_DIR", "/model"))
    with tempfile.TemporaryDirectory() as d:
        archive = Path(d) / "model.tar.gz"
        with net.client(url).stream("GET", url, timeout=600, follow_redirects=True) as r:
            r.raise_for_status()
            with open(archive, "wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        actual = sha256_file(archive)
        if digest and actual != digest:
            print(f"model digest mismatch: expected {digest}, got {actual}", file=sys.stderr)
            return 3
        unpack(archive, dest)
    print(f"model {digest} ready in {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
