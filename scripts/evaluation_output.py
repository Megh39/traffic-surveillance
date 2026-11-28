
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT / "benchmark_evaluation"
)


def create_run_directory(
    dataset_name: str,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
) -> Path:
    """
    Create a new, isolated directory for one evaluation run.

    Existing directories are never reused or overwritten.
    """

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ"
    )

    unique_id = uuid4().hex[:8]

    run_name = (
        f"run_{timestamp}_{unique_id}"
    )

    dataset_directory = (
        Path(output_root) / dataset_name
    )

    run_directory = (
        dataset_directory / run_name
    )

    # exist_ok=False ensures that an existing run
    # directory causes an error instead of reuse.
    run_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    return run_directory
