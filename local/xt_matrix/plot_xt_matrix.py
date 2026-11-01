"""Static open-play xT matrix from databallpy 0.8.1.

    python local/xt_matrix/plot_xt_matrix.py

The grid is databallpy's packaged ``models/open_play_xT.npy`` (MIT, copied with its
LICENSE), read directly rather than importing databallpy: installing the package would
downgrade pandas/numpy/pyarrow in the shared env.  databallpy indexes it as
``xt[x_idx, y_idx]`` on a 106 x 68 m pitch centred at (0, 0), attacking towards x = +53
(``databallpy.models.utils.get_xt_prediction``).  It was fit on databallpy's private event
data, so it is not the model behind SkillCorner's ``xthreat`` column.

Our frame (``dci.tracking.normalise_direction``) multiplies x AND y by the defending
team's attack sign, so the defending team attacks +x and the team in possession attacks
-x.  The grid is rotated 180 degrees to match (``xt[::-1, ::-1]``); a mirror in x alone
would swap the wings, and the grid is not symmetric in y.

Writes, next to this script:
- xt_attacking_left.npy: the rotated grid, ``xt[x_idx, y_idx]`` on 106 x 68 m centred at
  (0, 0), for lookups at normalized (xn, yn).  Scale by each match's pitch size first.
- xt_matrix.png: the full-resolution surface and the same surface averaged to Karun
  Singh's 16 x 12 zones, with each zone's value printed.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Arc, Circle, Rectangle

HERE = Path(__file__).resolve().parent
GRID = HERE / "databallpy_0.8.1_open_play_xT.npy"
LENGTH, WIDTH = 106.0, 68.0
ZONES = (16, 12)
CMAP = "Blues"
INK, INK_2, SURFACE, LINE = "#0b0b0b", "#52514e", "#fcfcfb", "#3a3a38"


def zone_means(xt: np.ndarray, zones: tuple[int, int]) -> np.ndarray:
    """Average the fine grid into equal pitch zones (x, y)."""
    nx, ny = xt.shape
    xe = np.linspace(0, nx, zones[0] + 1).round().astype(int)
    ye = np.linspace(0, ny, zones[1] + 1).round().astype(int)
    return np.array([[xt[xe[i]:xe[i + 1], ye[j]:ye[j + 1]].mean() for j in range(zones[1])]
                     for i in range(zones[0])])


def draw_pitch(ax) -> None:
    """Pitch markings in centred metres."""
    hl, hw = LENGTH / 2, WIDTH / 2
    kw = {"fill": False, "color": LINE, "linewidth": 1, "zorder": 3}
    ax.add_patch(Rectangle((-hl, -hw), LENGTH, WIDTH, **kw))
    ax.plot([0, 0], [-hw, hw], color=LINE, linewidth=1, zorder=3)
    ax.add_patch(Circle((0, 0), 9.15, **kw))
    for side in (-1, 1):
        x0 = side * hl
        ax.add_patch(Rectangle((x0 - side * 16.5 if side > 0 else x0, -20.16), 16.5, 40.32, **kw))
        ax.add_patch(Rectangle((x0 - side * 5.5 if side > 0 else x0, -9.16), 5.5, 18.32, **kw))
        ax.add_patch(Arc((x0 - side * 11, 0), 18.3, 18.3,
                         theta1=127 if side > 0 else -53, theta2=233 if side > 0 else 53, **kw))
    ax.set_xlim(-hl - 2, hl + 2)
    ax.set_ylim(-hw - 2, hw + 2)
    ax.set_aspect("equal")
    ax.axis("off")


def main() -> None:
    xt = np.load(GRID)
    assert xt.shape == (264, 196), xt.shape
    xt = xt[::-1, ::-1].copy()  # 180-degree rotation: attack towards -x, as in our frame
    np.save(HERE / "xt_attacking_left.npy", xt)
    zones = zone_means(xt, ZONES)
    # xT is heavily right-skewed (most of the pitch is < 0.02), so colour on a log scale.
    norm = LogNorm(vmin=1e-3, vmax=xt.max(), clip=True)
    extent = (-LENGTH / 2, LENGTH / 2, -WIDTH / 2, WIDTH / 2)

    fig, axes = plt.subplots(2, 1, figsize=(10, 12.6), facecolor=SURFACE)
    panels = [
        (axes[0], xt, f"Open-play xT, full resolution ({xt.shape[0]} x {xt.shape[1]} cells)"),
        (axes[1], zones, f"Open-play xT averaged to {ZONES[0]} x {ZONES[1]} zones"),
    ]
    for ax, grid, title in panels:
        ax.set_facecolor(SURFACE)
        # imshow wants rows = y, columns = x; origin lower keeps +y at the top.
        im = ax.imshow(grid.T, origin="lower", extent=extent, cmap=CMAP,
                       norm=norm, interpolation="nearest", zorder=1)
        draw_pitch(ax)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK)
        ax.annotate("←  attacking direction (team in possession)", xy=(0, -WIDTH / 2 - 1.2), ha="center", va="top",
                    fontsize=9, color=INK_2, annotation_clip=False)
    zx, zy = LENGTH / ZONES[0], WIDTH / ZONES[1]
    for i in range(ZONES[0]):
        for j in range(ZONES[1]):
            v = zones[i, j]
            axes[1].text(-LENGTH / 2 + (i + 0.5) * zx, -WIDTH / 2 + (j + 0.5) * zy,
                         f"{v:.3f}", ha="center", va="center", fontsize=6.3, zorder=4,
                         color=SURFACE if norm(v) > 0.6 else INK)
    cbar = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.03, pad=0.03, aspect=50)
    cbar.set_label("xT (log colour scale): probability of scoring within the next few actions from this location",
                   color=INK_2)
    cbar.set_ticks([0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.7], labels=["0.001", "0.003", "0.01", "0.03", "0.1", "0.3", "0.7"])
    cbar.outline.set_visible(False)
    fig.text(0.02, 0.012, "Source: databallpy 0.8.1 models/open_play_xT.npy (MIT); rotated 180° to our "
             "normalized frame; fit on databallpy's private event data, not SkillCorner's xthreat model.",
             fontsize=8, color=INK_2)
    out = HERE / "xt_matrix.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {out}  |  max xT {xt.max():.3f} at cell {np.unravel_index(xt.argmax(), xt.shape)}")


if __name__ == "__main__":
    main()
