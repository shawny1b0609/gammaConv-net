"""Repeat the Archdale replay across three seeds, with unchanged settings."""

from pathlib import Path

import pandas as pd

from gammaconv.hourly.experiment import run


def main():
    out = Path("runs/sensitivity")
    scores = []
    for seed in (17, 42, 99):
        df = run(
            data=Path("data/hourly/archdale.csv"),
            out=out / str(seed),
            validation="2024-05-01T00:00Z",
            test="2024-07-01T00:00Z",
            epochs=80,
            seed=seed,
        )
        scores.append(df.assign(seed=seed))
    table = pd.concat(scores, ignore_index=True)
    table.to_csv(out / "hourly_seeds.csv", index=False, float_format="%.9g")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
