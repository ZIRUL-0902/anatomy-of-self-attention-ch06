"""Build the six Chapter 06 scientific illustrations from Lab 03's numerical cells."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager, patches, ticker
import nbformat
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/lab03-scaling-and-softmax-saturation.ipynb"
DEFAULT_OUTPUT = ROOT / "assets/figures/ch06"
INK, QUERY, KEY, VALUE = "#0F172A", "#2563EB", "#D97706", "#059669"
ATTENTION, NEUTRAL, GRID = "#7C3AED", "#64748B", "#E2E8F0"


def load_lab_cells(tag):
    """Load only tagged definitions from the trusted, checked-in notebook."""
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    cells = [cell for cell in notebook.cells if cell.cell_type == "code"
             and tag in cell.metadata.get("tags", [])]
    if not cells:
        raise ValueError(f"No notebook cells tagged {tag!r}")
    namespace = {}
    for cell in cells:
        exec(compile(cell.source, f"{NOTEBOOK.name}:{cell.id}", "exec"), namespace)
    return namespace


def figure_data(lab):
    outcomes = np.array([[-1., 1.], [-3., 3.]])
    probabilities = np.full_like(outcomes, .5)
    means = np.sum(outcomes * probabilities, axis=1)
    variances = np.sum(probabilities * (outcomes - means[:, None])**2, axis=1)
    dimensions = np.array(lab["DIMENSIONS"])
    betas = lab["BETAS"]
    scaling_curves = np.array([
        [lab["theoretical_variance"](d_k, beta) for d_k in dimensions] for beta in betas
    ])
    coefficients, base_scores, softmax_weights = lab["controlled_softmax"]()
    attention = lab["canonical_attention"]()
    return dict(
        outcomes=outcomes, probabilities=probabilities, means=means, variances=variances,
        dimensions=dimensions, betas=betas, scaling_curves=scaling_curves,
        scale_labels=lab["SCALE_LABELS"], scale_colors=lab["SCALE_COLORS"],
        coefficients=coefficients, base_scores=base_scores, softmax_weights=softmax_weights,
        weight_maxima=lab["maximum_weight"](softmax_weights),
        tokens=lab["TOKENS"], attention=attention,
        weighted_values=attention["A"][1, :, None] * attention["V"],
    )


def style():
    installed = {font.name for font in font_manager.fontManager.ttflist}
    plt.rcParams.update({
        "font.family": "Inter" if "Inter" in installed else "DejaVu Sans",
        "font.size": 16, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": GRID,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "grid.color": GRID, "savefig.facecolor": "white",
    })


def canvas(title, subtitle):
    fig = plt.figure(figsize=(16, 9), dpi=300, facecolor="white")
    fig.text(.075, .911, title, fontsize=32, weight="bold", va="top")
    fig.text(.076, .839, subtitle, fontsize=17, color=NEUTRAL, va="top")
    return fig


def same_mean(data):
    fig = canvas("Same mean, different variance",
                 "Two discrete distributions with equal probability on each of their two outcomes.")
    axes = (fig.add_axes([.10, .22, .36, .48]), fig.add_axes([.555, .22, .36, .48]))
    for i, ax in enumerate(axes):
        outcomes, probabilities = data["outcomes"][i], data["probabilities"][i]
        color = QUERY if i == 0 else ATTENTION
        ax.set_title(
            f"$R_{i+1}$     |     Mean = {data['means'][i]:g}     |     Variance = {data['variances'][i]:g}",
            fontsize=20, loc="left", pad=17,
        )
        ax.axvline(0, color=NEUTRAL, ls="--", lw=1.5, label="Mean")
        ax.vlines(outcomes, 0, probabilities, color=color, lw=4)
        ax.scatter(outcomes, probabilities, color=color, s=130, zorder=3)
        ax.set(xlim=(-4, 4), ylim=(0, .65), xticks=np.arange(-4, 5),
               yticks=np.arange(0, .7, .1), xlabel="Outcome")
        ax.grid(axis="y")
        for x, probability in zip(outcomes, probabilities):
            ax.text(x, probability + .033, f"{probability:.1f}", color=color,
                    ha="center", weight="bold")
    axes[0].set_ylabel("Probability")
    fig.text(.10, .10, "Both expected values are 0. Moving the outcomes from ±1 to ±3 multiplies variance by 9.",
             fontsize=16, color=NEUTRAL)
    return fig


def variance_scaling(data):
    fig = canvas("Dot product variance scaling",
                 "Theoretical results under independent, zero-mean, unit-variance component assumptions.")
    ax = fig.add_axes([.11, .20, .77, .54])
    dimensions = data["dimensions"]
    formulas = (r"$d_k$", r"$1$", r"$1/d_k$")
    for i, (beta, variances, formula) in enumerate(zip(data["betas"], data["scaling_curves"], formulas)):
        ax.plot(dimensions, variances, lw=2.7, color=data["scale_colors"][beta],
                ls=("-", "--", "-.")[i], label=f"{data['scale_labels'][beta]}  ·  {formula}")
    ax.set(xscale="log", yscale="log", xlabel=r"Query–Key dimension $d_k$",
           ylabel=r"Theoretical variance of $S_\beta$")
    ax.set_xticks(dimensions)
    ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
    ax.set_ylim(.00048, 2100)
    ax.grid(which="major")
    ax.legend(loc="upper left", frameon=False, fontsize=16)
    fig.text(.11, .084, r"General law: $\mathrm{Var}(S / d_k^\beta)=d_k^{\,1-2\beta}$.", color=NEUTRAL)
    return fig


def softmax_saturation(data):
    fig = canvas("Softmax saturation",
                 f"One fixed score vector {data['base_scores'].astype(int).tolist()}. Multiply by c before row-wise Softmax.")
    for i, (c, weights, maximum) in enumerate(zip(
        data["coefficients"], data["softmax_weights"], data["weight_maxima"]
    )):
        ax = fig.add_axes([.095 + i * .172, .222, .142, .464])
        ax.set_title(f"c = {c}\nMax = {maximum:.5f}", fontsize=19, linespacing=1.45, pad=15)
        ax.bar([1, 2, 3], weights, width=.61, color=["#C4B5FD", "#A78BFA", ATTENTION], zorder=3)
        ax.set(ylim=(0, 1), xticks=[1, 2, 3], yticks=np.linspace(0, 1, 5), xlabel="Candidate")
        ax.grid(axis="y", zorder=0)
        if i:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Attention weight")
    fig.text(.095, .095, "The same 0–1 weight scale is used in every panel.",
             color=NEUTRAL)
    return fig


def scores_to_weights(data):
    fig = canvas("Scores to attention weights",
                 "Query position 2 · robot    |    The candidate token order is shared across all panels.")
    attention = data["attention"]
    raw, logits, weights = (attention[name][1] for name in ("S", "L", "A"))
    fig.text(.357, .739, "Divide by √2", ha="center", fontsize=15, weight="bold", color=NEUTRAL)
    fig.text(.659, .739, "Row-wise Softmax", ha="center", fontsize=15, weight="bold", color=NEUTRAL)
    for x in (.357, .659):
        fig.add_artist(patches.FancyArrowPatch(
            (x - .034, .715), (x + .034, .715), transform=fig.transFigure,
            arrowstyle="-|>", mutation_scale=16, color=NEUTRAL, lw=1.5,
        ))
    for i, (title, values, ylim, label) in enumerate((
        ("Raw Scores", raw, .8, "Dot product"),
        ("Scaled Logits", logits, .8, "Scaled score"),
        ("Attention Weights", weights, .8, "Normalized weight"),
    )):
        ax = fig.add_axes([.084 + .303 * i, .225, .242, .395])
        ax.set_title(title, loc="left", fontsize=20, pad=12, weight="bold")
        ax.bar(data["tokens"], values, width=.58, color=ATTENTION, alpha=(.64, .81, 1)[i], zorder=3)
        ax.set(ylim=(0, ylim), ylabel=label, yticks=np.linspace(0, ylim, 5))
        ax.grid(axis="y", zorder=0)
        for position, value in enumerate(values):
            ax.text(position, value + .028, f"{value:.4f}", ha="center", fontsize=15, color=INK)
    fig.text(.084, .094,
             f"$d_k$ = 2    |    Attention weights sum to {weights.sum():.8f}.",
             color=NEUTRAL)
    return fig


def weighted_aggregation(data):
    fig = canvas("Single Query weighted aggregation",
                 "Query position 2 · robot    |    Multiply each source Value by its Attention Weight.")

    def vector_text(vector, digits):
        return "[" + ",  ".join(f"{x:.{digits}f}".replace("-", "−") for x in vector) + "]"

    x = (.092, .253, .404, .640)
    headings = ("Source token", r"Weight $\alpha_{2j}$", r"Value $v_j$", r"Weighted Value $\alpha_{2j}v_j$")
    for left, heading, color in zip(x, headings, (KEY, ATTENTION, VALUE, VALUE)):
        fig.text(left, .702, heading, color=color, fontsize=18, weight="bold")
    attention = data["attention"]
    for i, (token, weight, value, weighted) in enumerate(zip(
        data["tokens"], attention["A"][1], attention["V"], data["weighted_values"]
    )):
        y = .608 - i * .106
        fig.add_artist(patches.Rectangle((.078, y - .037), .868, .076,
                                         transform=fig.transFigure, color="#F8FAFC"))
        for left, text, color in zip(x, (token, f"{weight:.8f}", vector_text(value, 1),
                                         vector_text(weighted, 8)), (INK, ATTENTION, VALUE, VALUE)):
            fig.text(left, y, text, va="center", fontsize=15, color=color)
        fig.text(.365, y, "×", ha="center", va="center", color=NEUTRAL)
        fig.text(.600, y, "=", ha="center", va="center", color=NEUTRAL)
    fig.add_artist(patches.FancyArrowPatch(
        (.781, .352), (.781, .269), transform=fig.transFigure, arrowstyle="-|>",
        mutation_scale=18, lw=1.6, color=VALUE,
    ))
    fig.add_artist(patches.Rectangle((.078, .15), .868, .105, transform=fig.transFigure,
                                     facecolor="#ECFDF5", edgecolor="#A7F3D0"))
    fig.text(.095, .201, r"Final sum  $z_2=\sum_j \alpha_{2j} v_j$", va="center",
             color=VALUE, weight="bold", fontsize=20)
    fig.text(x[-1], .201, vector_text(attention["Z"][1], 8), va="center",
             color=VALUE, weight="bold", fontsize=14)
    return fig


def attention_heatmap(data):
    fig = canvas("Attention weight heatmap",
                 "Synthetic educational data · each Query row distributes weight across three source positions.")
    ax = fig.add_axes([.15, .216, .48, .527])
    weights = data["attention"]["A"]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "attention_violet", ["#F8F5FF", "#DDD0FD", "#9A64F2", "#4C1D95"]
    )
    image = ax.imshow(weights, vmin=0, vmax=1, cmap=cmap)
    ax.set(xticks=range(3), xticklabels=data["tokens"], yticks=range(3),
           yticklabels=data["tokens"], xlabel="Key / Value Source Position", ylabel="Query Position")
    ax.tick_params(length=0, pad=10)
    ax.set_xticks([-.5, .5, 1.5, 2.5], minor=True)
    ax.set_yticks([-.5, .5, 1.5, 2.5], minor=True)
    ax.tick_params(which="minor", length=0)
    ax.grid(which="minor", color="white", linewidth=2)
    for row, col in np.ndindex(weights.shape):
        ax.text(col, row, f"{weights[row, col]:.5f}", ha="center", va="center", fontsize=20)
    ax.add_patch(patches.Rectangle((-.484, .516), 2.968, .968, facecolor="none",
                                   edgecolor=QUERY, linewidth=1.8))
    cax = fig.add_axes([.575, .216, .018, .527])
    fig.colorbar(image, cax=cax, ticks=np.linspace(0, 1, 5), label="Attention weight")
    fig.text(.675, .642, "ROW SUMS", color=NEUTRAL, weight="bold", fontsize=14)
    for i, (token, total) in enumerate(zip(data["tokens"], weights.sum(axis=1))):
        fig.text(.675, .59 - .049 * i, token, color=QUERY if i == 1 else INK)
        fig.text(.831, .59 - .049 * i, f"{total:.5f}", ha="right")
    fig.text(.675, .365, "Blue outline: Query position 2", color=QUERY, fontsize=14)
    fig.text(.675, .320, "Absolute color range: 0–1", color=NEUTRAL, fontsize=14)
    return fig


FIGURES = {
    "ch06-02-same-mean-different-variance.png": same_mean,
    "ch06-03-dot-product-variance-scaling.png": variance_scaling,
    "ch06-04-softmax-saturation.png": softmax_saturation,
    "ch06-05-scores-to-attention-weights.png": scores_to_weights,
    "ch06-06-single-query-weighted-aggregation.png": weighted_aggregation,
    "ch06-07-attention-weight-heatmap.png": attention_heatmap,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    style()
    data = figure_data(load_lab_cells("lab-core"))
    for filename, draw in FIGURES.items():
        fig = draw(data)
        path = args.output_dir / filename
        fig.savefig(path, dpi=300)
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()
