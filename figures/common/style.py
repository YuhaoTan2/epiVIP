"""Publication plotting defaults used by the manuscript."""

import matplotlib as mpl

def set_pub_style():
    """
    Unified plotting defaults matching Nature + Cell figure specs:
    - Sans-serif (Helvetica/Arial), text kept editable in vector files
    - Figure text ~6–7 pt (within Nature 5–7 pt and Cell 6–8 pt windows)
    - 300 dpi baseline (raise on save for pure line art if needed)
    - Clear, outward tick marks on all sides; thin but printable lines
    - Colorblind-friendly palette; minimal, unboxed legends
    """
    # sns.set_theme(context="paper", style="white", palette="colorblind")

    mpl.rcParams.update({
        # Resolution (raise to 600–1200 dpi on save for line art if needed)
        "figure.dpi": 300,
        "savefig.dpi": 300,
        # Transparent output is the repository default.  It keeps exported
        # PNG/PDF/SVG panels composable in final multi-panel layouts.
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "savefig.facecolor": "none",
        "savefig.edgecolor": "none",
        "savefig.transparent": True,

        # Typography & editable text in vector outputs
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.default": "regular",
        #"pdf.fonttype": 42,     # embed TrueType; keep text editable
        #"ps.fonttype": 42,
        #"svg.fonttype": "none", # keep text as text in SVG

        # Font sizes (titles ≤7 pt; labels/ticks 6 pt hits both guides)
        "axes.titlesize": 7,
        "axes.labelsize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,

        # Lines & strokes (Nature recommends ~0.25–1 pt at final size)
        "axes.linewidth": 0.5,
        "grid.linewidth": 0.5,
        "lines.linewidth": 0.6,
        "patch.linewidth": 0.5,

        # Ticks: show on all sides, outward, with clear but fine lengths
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.bottom": True,
        "ytick.left": True,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.size": 2,
        "ytick.minor.size": 2,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,

        # Legend & spacing
        "legend.frameon": False,
        "axes.titlepad": 2.0,
        "savefig.pad_inches": 0.01,

        # Dont force constrained_layout (youll control figure size/margins)
        "figure.constrained_layout.use": False,

    })
