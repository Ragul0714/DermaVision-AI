"""
DermaVision AI V17 — Archived Legacy Script Guard.
`scripts/init_checkpoint.py` was archived to `archive/legacy/v17_0/init_checkpoint.py`
during V17.0 because it could overwrite `artifacts/checkpoints/best_model.pt` with
untrained weights and hardcoded placeholder metrics.

Use `scripts/train_full.py` for isolated model training instead.
"""


def main() -> None:
    raise RuntimeError(
        "scripts/init_checkpoint.py has been archived (see archive/legacy/v17_0/init_checkpoint.py) "
        "to protect the V16 champion checkpoint and prohibit fabricated metrics. "
        "Run 'scripts/train_full.py --experiment-id <id>' to train in an isolated directory."
    )


if __name__ == "__main__":
    main()
