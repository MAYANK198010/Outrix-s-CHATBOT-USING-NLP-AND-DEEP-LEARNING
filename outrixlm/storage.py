"""Safe publication of a fully written directory on a local filesystem."""
import os
from pathlib import Path
import time


# Windows scanners/indexers can briefly hold newly written files open.
# Retry only recognized access/sharing/lock errors, not arbitrary IO failures.
WINDOWS_TRANSIENT_ERRORS = frozenset({5, 32, 33})
RETRY_DELAYS = (0.05, 0.1, 0.2, 0.4, 0.8, 1.0, 1.0, 1.0)


def publish_directory(stage, output):
    """Publish a staged directory with a bounded retry for Windows lock errors.

    Call only after all staged streams are closed. The rename stays on the
    existing filesystem; never copy partial contents or replace an existing
    output. A permanent permission problem is raised after bounded retries.
    """
    stage, output = Path(stage), Path(output)
    for attempt in range(len(RETRY_DELAYS) + 1):
        # lexists also detects a dangling symlink. Recheck after every delay.
        if os.path.lexists(output):
            raise FileExistsError(f"Choose a new output directory: {output}")
        try:
            stage.rename(output)
            return
        except PermissionError as exc:
            if (getattr(exc, "winerror", None) not in WINDOWS_TRANSIENT_ERRORS
                    or attempt == len(RETRY_DELAYS)):
                raise
            time.sleep(RETRY_DELAYS[attempt])
