"""Plot normalized tracking frames and detected defensive lines for visual audits."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PITCH_L, PITCH_W = 105.0, 68.0


def draw_pitch(ax, length=PITCH_L, width=PITCH_W):
    """Draw a metric football pitch on a Matplotlib axis."""
    h, w = length / 2, width / 2
    ax.add_patch(plt.Rectangle((-h, -w), length, width, fc="#F4F6F3", ec="#B9C2BA", lw=1.2, zorder=0))
    ax.plot([0, 0], [-w, w], color="#B9C2BA", lw=1.2, zorder=1)
    ax.add_patch(plt.Circle((0, 0), 9.15, fc="none", ec="#B9C2BA", lw=1.2, zorder=1))
    for s in (-1, 1):
        ax.add_patch(plt.Rectangle((s * h - s * 16.5, -20.15), s * 16.5, 40.3,
                                   fc="none", ec="#B9C2BA", lw=1.2, zorder=1))
        ax.add_patch(plt.Rectangle((s * h - s * 5.5, -9.16), s * 5.5, 18.32,
                                   fc="none", ec="#B9C2BA", lw=1.2, zorder=1))
    ax.set_xlim(-h - 4, h + 4); ax.set_ylim(-w - 4, w + 4)
    ax.set_aspect("equal"); ax.axis("off")


def plot_frame(ax, frame_id, trn, line, ball=None, positions=None, title=None):
    """Plot tracked players, ball, and detected line for one frame."""
    draw_pitch(ax)
    f = trn[trn.frame_id == frame_id]
    lf = line[line.frame_id == frame_id].sort_values("slot")
    if len(lf) == 0:
        ax.set_title("no line detected", fontsize=9); return
    dteam = lf.def_team.iloc[0]

    att = f[f.team_id != dteam]
    ax.scatter(att.xn, att.yn, s=52, c="#C9CFCA", ec="#9AA49C", lw=.7, zorder=3, label="attacking")
    dfd = f[f.team_id == dteam]
    ax.scatter(dfd.xn, dfd.yn, s=52, c="#8FB8AA", ec="#3F6F60", lw=.7, zorder=3, label="defending")

    ax.plot(lf.xn, lf.yn, "-", color="#A2661A", lw=2.2, zorder=4, solid_capstyle="round")
    ax.scatter(lf.xn, lf.yn, s=150, c="#1C5145", ec="#0C2B24", lw=1.2, zorder=5, label="detected line")
    for _, r in lf.iterrows():
        lbl = str(int(r.slot))
        if positions is not None:
            p = positions.get(r.player_id)
            if p: lbl += f" {p}"
        ax.annotate(lbl, (r.xn, r.yn + 3.4), color="#1C5145", fontsize=7.5, ha="center",
                    va="bottom", zorder=6, fontweight="bold")
    if ball is not None:
        b = ball[ball.frame_id == frame_id]
        if len(b):
            sign = f.attack_sign.iloc[0]
            ax.scatter(b.ball_x * sign, b.ball_y * sign, s=70, c="#93362B",
                       marker="o", ec="white", lw=1.2, zorder=7, label="ball")
    if title:
        ax.set_title(title, fontsize=9.5, loc="left", color="#15191A")


def plot_grid(frame_ids, trn, line, ball=None, positions=None, titles=None,
              ncols=2, path=None):
    """Plot several frames from one match in a grid."""
    n = len(frame_ids)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.2 * ncols, 4.9 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for i, fid in enumerate(frame_ids):
        plot_frame(axes[i], fid, trn, line, ball, positions,
                   titles[i] if titles else f"frame {fid}")
    for j in range(n, len(axes)):
        axes[j].axis("off")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1))
    if path:
        fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    return fig


def plot_audit_grid(picks, packs, ncols=3, path=None, figsize=(6.4, 4.4)):
    """Plot sampled audit frames from multiple matches and optionally save them."""
    n = len(picks)
    if n == 0:
        raise ValueError("no frames to plot")
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(figsize[0] * ncols, figsize[1] * nrows))
    axes = np.atleast_1d(axes).ravel()
    for i, r in enumerate(picks.itertuples()):
        pk = packs[r.match_id]
        plot_frame(axes[i], r.frame_id, pk["trn"], pk["line"], pk["ball"], pk["pos"],
                   f"{r.reason}\n{r.title}")
    for j in range(n, len(axes)):
        axes[j].axis("off")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, .03, 1, 1))
    if path:
        fig.savefig(path, dpi=120, bbox_inches="tight", facecolor="white")
    return fig
