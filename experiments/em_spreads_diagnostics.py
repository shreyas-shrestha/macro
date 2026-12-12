"""Data checks for the EM sovereign spread signal (#17).

    uv run --with matplotlib python experiments/em_spreads_diagnostics.py

Downloads every EMBIG series through 2017-12-31 from BCRP and prints, per series, the
date range, gaps on NYSE sessions, values dated on days the NYSE is closed, and runs of
repeated (stale) values. Compares the all-EM series with the discontinued global series
where both exist. Plots levels, changes, dispersion and gaps to
research/em_spreads_diagnostics.png.

Revisions: each run saves a snapshot of the raw downloads under data/cache/em_snapshots/
and compares today's download with the oldest earlier snapshot. Run it again after BCRP
has posted new data (a week or more later) to see whether past values changed.
"""

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from macro.config import DEV_END
from macro.data import cache, series
from macro.data.calendar import nyse_sessions
from macro.features.em_spreads import COUNTRIES, EmSpreads, dispersion

ROOT = Path(__file__).resolve().parents[1]
PLOT = ROOT / "research" / "em_spreads_diagnostics.png"
SNAPSHOTS = cache.CACHE_DIR / "em_snapshots"
NAMES = ["EMBIG_EM", "EMBIG_LATAM", *[f"EMBIG_{c}" for c in COUNTRIES], "EMBIG"]
STALE_RUN = 3


def stale_runs(values: pd.Series) -> pd.Series:
    """Lengths of runs of at least STALE_RUN identical consecutive values, by start date."""
    values = values.dropna()
    new_run = values.ne(values.shift())
    run_id = new_run.cumsum()
    lengths = values.groupby(run_id).size()
    starts = values.groupby(run_id).apply(lambda s: s.index[0])
    return pd.Series(lengths.to_numpy(), index=starts.to_numpy())[lengths.to_numpy() >= STALE_RUN]


def series_report(name: str, values: pd.Series) -> None:
    values = values.dropna()
    if values.empty:
        print(f"{name}: no data through {DEV_END.date()}")
        return
    sessions = nyse_sessions(values.index[0], min(values.index[-1], DEV_END))
    missing = sessions.difference(values.index)
    runs = pd.Series(sessions.isin(missing)).groupby((~sessions.isin(missing)).cumsum()).sum()
    closed = values.index.difference(nyse_sessions(values.index[0], values.index[-1]))
    closed_weekdays = closed[closed.day_of_week < 5]
    stale = stale_runs(values)
    longest = int(stale.max()) if len(stale) else 0
    print(
        f"{name}: {len(values)} obs {values.index[0].date()}..{values.index[-1].date()}; "
        f"{len(missing)} NYSE sessions missing (longest run {runs.max()}); "
        f"{len(closed_weekdays)} values on NYSE-closed weekdays; "
        f"{len(stale)} runs of {STALE_RUN}+ repeated values (longest {longest})"
    )
    if len(missing):
        print(f"  first missing sessions: {[d.date().isoformat() for d in missing[:8]]}")
    if len(stale):
        top = stale.sort_values(ascending=False).head(5)
        print(f"  longest repeats: {[(d.date().isoformat(), int(n)) for d, n in top.items()]}")


def continuity(raw: dict[str, pd.Series]) -> None:
    old, new = raw["EMBIG"].dropna(), raw["EMBIG_EM"].dropna()
    both = pd.concat([old, new], axis=1, join="inner").dropna()
    if both.empty:
        print("EMBIG vs EMBIG_EM: no overlap")
        return
    gap = (both.iloc[:, 1] - both.iloc[:, 0]).abs()
    daily = both.diff().dropna()
    print(
        f"EMBIG (discontinued) vs EMBIG_EM, {both.index[0].date()}..{both.index[-1].date()}: "
        f"level corr {both.corr().iloc[0, 1]:.3f}, "
        f"daily-change corr {daily.corr().iloc[0, 1]:.3f}, "
        f"median |difference| {gap.median():.0f} bps, max {gap.max():.0f} bps"
    )


def revisions(raw: dict[str, pd.Series]) -> None:
    earlier = sorted(
        p for p in SNAPSHOTS.glob("*") if p.is_dir() and p.name != date.today().isoformat()
    )
    if not earlier:
        print("Revisions: no earlier snapshot; rerun after BCRP's next update to compare.")
        return
    snap = earlier[0]
    print(f"Revisions against the snapshot from {snap.name}:")
    for name, now in raw.items():
        path = snap / f"{name}.csv"
        if not path.exists():
            continue
        then = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
        both = pd.concat([then, now], axis=1, join="inner").dropna()
        changed = (both.iloc[:, 0] - both.iloc[:, 1]).abs() > 1e-9
        dropped = then.dropna().index.difference(now.dropna().index)
        print(
            f"  {name}: {changed.sum()} of {len(both)} values changed, {len(dropped)} disappeared"
        )
        if changed.any():
            print(f"    e.g. {[d.date().isoformat() for d in both.index[changed][:8]]}")


def save_snapshot(raw: dict[str, pd.Series]) -> None:
    folder = SNAPSHOTS / date.today().isoformat()
    folder.mkdir(parents=True, exist_ok=True)
    for name, values in raw.items():
        values.rename(name).to_csv(folder / f"{name}.csv")


def plot(raw: dict[str, pd.Series], features: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 1, figsize=(11, 12), sharex=True)
    ax = axes[0]
    for name, style in (("EMBIG_EM", "-"), ("EMBIG_LATAM", "-"), ("EMBIG", "--")):
        values = raw[name].loc["1998":]
        ax.plot(values.index, values, style, lw=0.8, label=name)
    em = raw["EMBIG_EM"].dropna()
    missing = nyse_sessions(em.index[0], DEV_END).difference(em.index)
    ax.plot(missing, [em.min()] * len(missing), "|", color="#c0392b", ms=6, label="EM gap")
    ax.set_ylabel("spread, bps")
    ax.legend(loc="upper right", frameon=False, ncol=4)
    countries = pd.DataFrame({c: raw[f"EMBIG_{c}"] for c in COUNTRIES}).loc["1998":]
    axes[1].plot(countries.index, countries, lw=0.6)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("country spreads, bps (log)")
    axes[1].legend(
        [c.title() for c in COUNTRIES], loc="upper right", frameon=False, ncol=4, fontsize=8
    )
    axes[2].plot(features.index, features["embig_em_change_20"], lw=0.8)
    axes[2].set_ylabel("EM 20-session change, bps")
    axes[3].plot(features.index, features["embig_dispersion"], lw=0.8)
    axes[3].set_ylabel("dispersion of 20-session log changes")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
    fig.suptitle("EMBIG spreads (BCRP), raw by observation date; features as used (2-session lag)")
    fig.tight_layout()
    fig.savefig(PLOT, dpi=120)
    print(f"wrote {PLOT}")


def main() -> None:
    raw = {name: series.raw(name, DEV_END, refresh=True) for name in NAMES}
    for name, values in raw.items():
        series_report(name, values)
    continuity(raw)
    revisions(raw)
    save_snapshot(raw)

    features = EmSpreads().run(DEV_END)
    print(features.describe().T.round(3).to_string())
    print(f"rows with every feature: {features.notna().all(axis=1).sum()} of {len(features)}")
    countries = pd.DataFrame({c: series.load(f"EMBIG_{c}", DEV_END) for c in COUNTRIES})
    counts = countries.notna().sum(axis=1).loc[EmSpreads.start_date :]
    print(f"countries available per session: min {counts.min()}, median {int(np.median(counts))}")
    assert np.allclose(
        dispersion(countries).loc[features.index].dropna(), features["embig_dispersion"].dropna()
    )
    try:
        plot(raw, features)
    except ImportError:
        print(
            "matplotlib missing: run with `uv run --with matplotlib` for the plot", file=sys.stderr
        )


if __name__ == "__main__":
    main()
