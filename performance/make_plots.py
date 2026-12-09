"""Charts for the run time section, from the files run_all.sh wrote.

    .venv/bin/python -m performance.make_plots          # reads performance/results/, writes reports/figures/runtime_*.png

Every bar is the median of the rounds.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tools import plotting as P

RESULTS = "performance/results"
QUERIES = {"weekly": "Units per week", "types": "Units per product type", "month": "One month only"}


def bar_chart(table, colours, ylabel, title, name, fmt="%.0f"):
    """Grouped bars: one group per row of the table, one bar per column."""
    fig, ax = plt.subplots(figsize=P.SIZE)
    x, width = np.arange(len(table)), 0.8 / len(table.columns)
    for i, (col, colour) in enumerate(zip(table.columns, colours)):
        bars = ax.bar(x + (i - (len(table.columns) - 1) / 2) * width, table[col], width * 0.94, color=colour, label=col)
        ax.bar_label(bars, fmt=fmt, padding=4)
    ax.set_xticks(x, table.index)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0, np.nanmax(table.to_numpy()) * 1.25)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncols=len(table.columns))
    P.save(fig, name)
    return fig, ax


SETUPS = {"1x4": "1 worker", "2x4": "2 workers", "4x4": "4 workers"}


def total(timings):
    """Median minutes per setup, split into preprocessing, objectives 1 to 4 and objective 5."""
    t = timings.pivot_table(index="setup", columns="step", values="work", aggfunc="median").loc[list(SETUPS)] / 60
    return pd.DataFrame({
        "Preprocessing": t["preprocess"],
        "Objectives 1 to 4": t[[f"objective{i}" for i in range(1, 5)]].sum(axis=1),
        "Objective 5 (with the forecast model)": t["objective5"],
    })


def pipeline(timings):
    """Where the time goes: every step, on every setup."""
    parts = total(timings)
    # Every step is its own program, so Spark starts 6 times. We draw that, but count it separately.
    steps = ["preprocess"] + [f"objective{i}" for i in range(1, 6)]
    start_up = timings.pivot_table(index="setup", columns="step", values="wait", aggfunc="median").loc[parts.index, steps].sum(axis=1) / 60
    cores = timings.groupby("setup")[["cores", "machines"]].median()
    labels = [f"{SETUPS[s]}\n{cores.cores[s]:.0f} cores, {2 * cores.cores[s]:.0f} GB" for s in parts.index]
    print(parts.assign(total=parts.sum(axis=1), start_up=start_up, machines=cores.machines).round(1).to_string())
    fig, ax = plt.subplots(figsize=P.SIZE)
    y, left = np.arange(len(parts))[::-1], np.zeros(len(parts))
    for (name, minutes), colour in zip(parts.items(), [P.YELLOW, P.BLUE, P.LAVENDER]):
        ax.barh(y, minutes, left=left, height=0.55, color=colour, label=name)
        left += minutes.to_numpy()
    ax.barh(y, start_up, left=left, height=0.55, color="white", hatch="////", label="Starting Spark (counted separately)")
    for yy, minutes, start in zip(y, left, start_up):
        ax.text(minutes + start + 0.2, yy, f"{minutes:.1f} + {start:.1f} min", va="center",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    ax.set_yticks(y, labels)
    ax.set_xlim(0, (left + start_up).max() * 1.24)
    ax.set_xlabel("minutes")
    ax.set_title("From raw CSV to every finding")
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.18), ncols=2, columnspacing=1.6, handlelength=1.8)
    ax.grid(axis="y", visible=False)
    P.save(fig, "runtime_pipeline")
    return fig, ax


def speedup(timings):
    """How many times faster each part gets with 2 and 4 workers, against 1."""
    parts = total(timings)
    s = parts.loc["1x4"] / parts.loc[["2x4", "4x4"]]
    s = s.T.rename(columns={"2x4": "2 workers", "4x4": "4 workers"})
    s.index = ["Preprocessing", "Objectives 1 to 4", "Objective 5\n(with the model)"]
    fig, ax = bar_chart(s, [P.GREY, P.BLUE], "times faster than 1 worker", "What gets faster with more workers", "runtime_speedup", "%.1f×")
    ax.axhline(1, color=P.INK, lw=1.2, ls="--")
    for label in ax.texts:  # keep the dashed line from running through the numbers
        label.set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    P.save(fig, "runtime_speedup")
    return fig, ax


def partitions(timings):
    """Objective 5 with the training table in 64 partitions and in 4.

    The 64-partition times are from a run before the coalesce(4) in the notebook. They are kept
    in timings.csv as their own step, so they can't get mixed up with the current ones.
    """
    t = timings.pivot_table(index="setup", columns="step", values="work", aggfunc="median").loc[list(SETUPS)] / 60
    t = t[["objective5_64_partitions", "objective5"]]
    t.columns, t.index = ["64 partitions", "4 partitions"], SETUPS.values()
    return bar_chart(t, [P.GREY, P.BLUE], "minutes", "Objective 5 with the training table in 64 and in 4 partitions",
                     "runtime_partitions", "%.1f")


def engines(queries):
    q = queries[queries.format == "parquet"].pivot_table(index="query", columns="engine", values="seconds", aggfunc="median")
    q = q.loc[list(QUERIES), ["hive-mr", "hive-tez", "spark"]]
    q.index, q.columns = QUERIES.values(), ["Hive on MapReduce", "Hive on Tez", "Spark"]
    return bar_chart(q, [P.GREY, P.PEACH, P.BLUE], "seconds", "The same three queries on three engines", "runtime_engines", "%.1f")


def formats(queries):
    q = queries[queries.engine == "spark"].pivot_table(index="query", columns="format", values="seconds", aggfunc="median")
    q = q.loc[list(QUERIES), ["csv", "parquet"]]
    q.index, q.columns = QUERIES.values(), ["CSV", "Parquet"]
    return bar_chart(q, [P.GREY, P.GREEN], "seconds", "The same three queries in Spark, on CSV and on Parquet", "runtime_formats", "%.1f")


STEPS = {"baseline": "Boosted trees,\none model at a time", "at_once": "All 4 models at once",
         "coalesce": "4 partitions\ninstead of 64"}


def training(models):
    """What made training faster. Each bar keeps the change of the bar above it."""
    m = models.groupby("step")[["seconds", "error_1_week", "error_4_weeks"]].median().loc[list(STEPS)]
    print(m.round(3).to_string())
    fig, ax = plt.subplots(figsize=P.SIZE)
    y = np.arange(len(m))[::-1]
    ax.barh(y, m.seconds, height=0.55, color=[P.GREY, P.BLUE, P.BLUE])
    for yy, seconds in zip(y, m.seconds):
        ax.text(seconds, yy, f"  {seconds:.0f} s", va="center")
    ax.set_yticks(y, [STEPS[s] for s in m.index])
    ax.set_xlim(0, m.seconds.max() * 1.15)
    ax.set_xlabel("seconds to train the 4 models")
    ax.set_title("What made training faster, one change at a time")
    ax.grid(axis="y", visible=False)
    P.save(fig, "runtime_training")
    return fig, ax


if __name__ == "__main__":
    P.use_style()
    timings = pd.read_csv(f"{RESULTS}/timings.csv", dtype={"setup": str})
    timings = timings[timings.status == "ok"]
    queries = pd.read_csv(f"{RESULTS}/queries.csv")
    pipeline(timings)
    speedup(timings)
    partitions(timings)
    engines(queries)
    formats(queries)
    training(pd.read_csv(f"{RESULTS}/models.csv"))
