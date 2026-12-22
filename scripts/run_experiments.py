"""Reproduce every number and figure of the report.

Run: uv run python scripts/run_experiments.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from pythonproject10.toysign import attack, scheme, theory

SEED = 2026
SERIES_SIZES = (50, 100, 250, 500, 1500, 3000)
ATTACK_KEYS = 200
DEFENCE_SIGNATURES = 5000
FIGURES = Path(__file__).resolve().parent.parent / "figures"

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def unprotected_samples(
    public_key: scheme.PublicKey,
    secret: np.ndarray,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    return attack.aligned_samples(
        [
            scheme.sign_unprotected(public_key, secret, f"message {i}".encode(), rng)
            for i in range(count)
        ]
    )


def protected_samples(
    public_key: scheme.PublicKey,
    secret: np.ndarray,
    count: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    results = [
        scheme.sign_protected(public_key, secret, f"message {i}".encode(), rng)
        for i in range(count)
    ]
    signatures = [signature for signature, _ in results]
    return attack.aligned_samples(signatures), sum(attempts for _, attempts in results)


def measure_recovery(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return the share of right coordinates per series size: mean, midrange."""
    mean_hits = np.zeros(len(SERIES_SIZES))
    midrange_hits = np.zeros(len(SERIES_SIZES))
    for _ in range(ATTACK_KEYS):
        public_key, secret = scheme.keygen(rng)
        samples = unprotected_samples(public_key, secret, max(SERIES_SIZES), rng)
        for index, size in enumerate(SERIES_SIZES):
            prefix = samples[:size]
            mean_hits[index] += np.mean(attack.estimate_by_mean(prefix) == secret)
            midrange_hits[index] += np.mean(
                attack.estimate_by_midrange(prefix) == secret
            )
    return mean_hits / ATTACK_KEYS, midrange_hits / ATTACK_KEYS


def style_axes(ax: plt.Axes) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)


def plot_recovery(mean_share: np.ndarray, midrange_share: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.8))
    curve = np.unique(np.geomspace(40, 3600, 200).astype(int))
    for share, predict, color, name, label_at in (
        (midrange_share, theory.midrange_success_probability, BLUE, "напівсума", 0),
        (mean_share, theory.mean_success_probability, ORANGE, "середнє", 2),
    ):
        ax.plot(curve, [predict(int(k)) for k in curve], color=color, linewidth=2)
        ax.plot(
            SERIES_SIZES,
            share,
            "o",
            color=color,
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=1.5,
            label=f"{name}: експеримент (крива: теорія)",
        )
        ax.annotate(
            name,
            (SERIES_SIZES[label_at], share[label_at]),
            xytext=(10, -14),
            textcoords="offset points",
            color=INK,
        )
    ax.set_xscale("log")
    ax.set_xticks(SERIES_SIZES, [str(size) for size in SERIES_SIZES])
    ax.minorticks_off()
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("K, кількість підписів (логарифмічна шкала)", color=MUTED)
    ax.set_ylabel("правильні координати s", color=MUTED)
    ax.legend(frameon=False, loc="lower right", labelcolor=MUTED)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "recovery-rate.png", dpi=200)
    plt.close(fig)


def plot_histograms(before: np.ndarray, after: np.ndarray, secret_value: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7, 3), sharex=True, sharey=True)
    values = np.arange(-24, 25)
    for ax, samples, color, title in (
        (axes[0], before, ORANGE, "Без відбору"),
        (axes[1], after, BLUE, "З відбором, |z| ≤ 17"),
    ):
        shares = [np.mean(samples == value) for value in values]
        ax.bar(values, shares, width=0.8, color=color)
        center = (int(samples.min()) + int(samples.max())) / 2
        ax.axvline(center, color=INK, linewidth=1, linestyle="--")
        ax.set_title(f"{title}: центр {center:g}", color=INK, fontsize=10, loc="left")
        ax.set_xlabel(f"c·z для координати з s = {secret_value}", color=MUTED)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        style_axes(ax)
    axes[0].set_ylabel("частка підписів", color=MUTED)
    fig.tight_layout()
    fig.savefig(FIGURES / "histograms.png", dpi=200)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    mean_share, midrange_share = measure_recovery(rng)
    print(f"Attack without rejection sampling, {ATTACK_KEYS} keys")
    print("K     mean   theory  midrange theory")
    for size, mean, midrange in zip(SERIES_SIZES, mean_share, midrange_share):
        print(
            f"{size:<5} {mean:.3f}  {theory.mean_success_probability(size):.3f}   "
            f"{midrange:.3f}    {theory.midrange_success_probability(size):.3f}"
        )
    plot_recovery(mean_share, midrange_share)

    public_key, secret = scheme.keygen(rng)
    before = unprotected_samples(public_key, secret, DEFENCE_SIGNATURES, rng)
    after, attempts = protected_samples(public_key, secret, DEFENCE_SIGNATURES, rng)
    print(f"\nOne key, K = {DEFENCE_SIGNATURES}\nsecret            {secret}")
    for name, samples in (("without", before), ("with", after)):
        print(f"{name} rejection: sample mean {np.round(samples.mean(axis=0), 2)}")
        print(f"  mean estimate     {attack.estimate_by_mean(samples)}")
        print(f"  midrange estimate {attack.estimate_by_midrange(samples)}")
    print(
        f"accepted {DEFENCE_SIGNATURES}/{attempts} = {DEFENCE_SIGNATURES / attempts:.4f}, "
        f"theory {theory.acceptance_probability():.4f}"
    )
    coordinate = int(np.argmax(np.abs(secret)))
    plot_histograms(
        before[:, coordinate], after[:, coordinate], int(secret[coordinate])
    )

    mask = scheme.sample_mask(rng)
    first = scheme.sign_with_mask(public_key, secret, b"reuse 0", mask)
    index = 1
    second = scheme.sign_with_mask(public_key, secret, b"reuse 1", mask)
    while second.c == first.c:
        index += 1
        second = scheme.sign_with_mask(
            public_key, secret, f"reuse {index}".encode(), mask
        )
    print(f"\nMask reuse: c1 = {first.c}, c2 = {second.c}")
    print(f"  recovered {attack.recover_from_reused_mask(first, second)}")


if __name__ == "__main__":
    main()
