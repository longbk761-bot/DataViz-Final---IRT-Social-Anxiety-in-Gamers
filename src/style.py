"""Shared figure style (validated colour-blind-safe palette, thin marks, recessive grid)."""
import matplotlib as mpl
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # project root (src/..)
DATA_RAW = ROOT / "data" / "raw" / "GamingStudy_data.csv"
DATA_CLEAN = ROOT / "data" / "processed" / "clean.csv"
OUT = ROOT / "outputs"                               # everything the notebooks produce
RES = OUT / "results"                                # numbers (JSON / CSV / NPY)
FIG = OUT / "figures" / "report"                     # figures used in the report
FIG_SLIDES = OUT / "figures" / "slides"              # large-font figures used in the slides
for _d in (RES, FIG, FIG_SLIDES, DATA_CLEAN.parent):
    _d.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GRAY = "#9c9c9c"
INK = "#191919"
INK2 = "#666666"
# diverging blue <-> red with neutral gray midpoint (5 Likert categories)
LIKERT = ["#1b64be", "#84b9f3", "#d9d9d9", "#f4a3a3", "#c8282a"]
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

SPIN_TEXT = {
    1: "Afraid of people in authority",
    2: "Bothered by blushing",
    3: "Parties/social events scare me",
    4: "Avoid talking to strangers",
    5: "Being criticised scares me",
    6: "Fear of embarrassment -> avoid",
    7: "Sweating in front of people",
    8: "Avoid going to parties",
    9: "Avoid being centre of attention",
    10: "Talking to strangers scares me",
    11: "Avoid giving speeches",
    12: "Do anything to avoid criticism",
    13: "Heart palpitations around people",
    14: "Afraid of being watched",
    15: "Embarrassment among worst fears",
    16: "Avoid speaking to authority",
    17: "Trembling/shaking distressing",
}


def setup():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.edgecolor": "#bdbdbd",
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#ececec",
        "grid.linewidth": 0.6,
        "lines.linewidth": 1.6,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "figure.dpi": 120,
    })


def save(fig, name, folder=None):
    """Save as PDF (for LaTeX) and PNG; show the figure when running in Jupyter."""
    folder = FIG if folder is None else folder
    fig.savefig(folder / f"{name}.pdf")
    fig.savefig(folder / f"{name}.png")
    try:
        from IPython import get_ipython
        from IPython.display import display
        if get_ipython() is not None:
            display(fig)
    except ImportError:
        pass
    plt.close(fig)
