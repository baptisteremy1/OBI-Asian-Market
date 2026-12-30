"""Common chart style (colorblind-validated palette, subtle axes, thin strokes)."""
import matplotlib.pyplot as plt

# Fixed categorical order: the color follows the entity, never its rank.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
# Diverging: orange (negative) <-> neutral gray <-> blue (positive)
DIVERGING = ["#c2471b", "#eb6834", "#f4b393", "#e4e3df", "#86b6ef", "#2a78d6", "#1c5cab"]


def setup():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "figure.dpi": 110, "figure.figsize": (9, 4),
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.prop_cycle": plt.cycler(color=SERIES),
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "lines.linewidth": 2, "legend.frameon": False, "font.size": 10,
    })
