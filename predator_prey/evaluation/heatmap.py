"""Render cross-generational F01 as a standalone PNG heatmap."""

from pathlib import Path

from .cross_generational import CrossGenerationalFitness


def _text_color(rgb: tuple[float, float, float]) -> str:
    # Linearize sRGB before comparing contrast against black and white.
    red, green, blue = (
        channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4
        for channel in rgb
    )
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return "black" if luminance > 0.179 else "white"


def render_heatmap(result: CrossGenerationalFitness, output: Path) -> None:
    """Save an annotated heatmap using a fixed 0–1 scale."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    rows = len(result.predator_generations)
    columns = len(result.prey_generations)
    # Reserve room for each annotation as well as for the axis labels and colorbar.
    cell_inches = 0.32
    figure = Figure(
        figsize=(max(6, columns * cell_inches + 2), max(4, rows * cell_inches + 1)),
        dpi=150,
        layout="constrained",
    )
    canvas = FigureCanvasAgg(figure)
    axes = figure.subplots()
    image = axes.imshow(
        result.predator_fitness,
        cmap="Blues",
        vmin=0,
        vmax=1,
        origin="upper",
        aspect="equal",
        interpolation="nearest",
    )
    axes.set(
        title="Cross-generational predator fitness (F01)",
        xlabel="Prey champion generation",
        ylabel="Predator champion generation",
    )
    axes.set_xticks(
        range(columns),
        result.prey_generations,
        rotation=90 if columns > 10 else 0,
        fontsize=8,
    )
    axes.set_yticks(range(rows), result.predator_generations, fontsize=8)
    figure.colorbar(image, ax=axes, label="F01")

    for row, scores in enumerate(result.predator_fitness):
        for column, score in enumerate(scores):
            red, green, blue, _ = image.cmap(image.norm(score))
            axes.text(
                column,
                row,
                f"{score:.2f}",
                ha="center",
                va="center",
                color=_text_color((red, green, blue)),
                fontsize=8,
            )

    canvas.print_png(output)
