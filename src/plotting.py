"""Live training-loss plot (updates in place inside Jupyter) and figure helpers."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def in_notebook():
    try:
        from IPython import get_ipython
        ip = get_ipython()
        return ip is not None and ip.__class__.__name__ == "ZMQInteractiveShell"
    except Exception:
        return False


def show_fig(fig, path=None):
    """Save to `path` and, inside a notebook, render it."""
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    if in_notebook():
        from IPython.display import display
        display(fig)
    plt.close(fig)


def _ema(values, alpha):
    out, m = [], None
    for v in values:
        m = v if m is None else alpha * m + (1 - alpha) * v
        out.append(m)
    return out


class LossTracker:
    """Collects loss per step and validation metrics; redraws one figure live.

    In a notebook the figure is updated in place every `plot_every` steps.
    At the end the figure is saved as PNG and the raw values as CSV.
    """

    def __init__(self, title, out_dir, name, plot_every=20, ema=0.95):
        self.title = title
        self.out_dir = Path(out_dir)
        self.name = name
        self.plot_every = max(1, plot_every)
        self.ema = ema
        self.steps, self.losses = [], []
        self.parts = {}  # component name -> [values] (e.g. ranking / category loss)
        self.evals = {}  # metric -> ([steps], [values])
        self.live = in_notebook()
        self.handle = None

    def log(self, step, loss, parts=None):
        self.steps.append(step)
        self.losses.append(float(loss))
        for k, v in (parts or {}).items():
            self.parts.setdefault(k, []).append(float(v))
        if self.live and step % self.plot_every == 0:
            self._draw()

    def log_eval(self, step, metric, value):
        s, v = self.evals.setdefault(metric, ([], []))
        s.append(step)
        v.append(float(value))
        print(f"  step {step}: {metric} = {value:.4f}")
        if self.live:
            self._draw()

    def _figure(self):
        n = 2 if self.evals else 1
        fig, axes = plt.subplots(1, n, figsize=(6.5 * n, 4))
        axes = np.atleast_1d(axes)
        ax = axes[0]
        if self.steps:
            ax.plot(self.steps, self.losses, color="#90caf9", lw=0.8, label="loss (raw)")
            ax.plot(self.steps, _ema(self.losses, self.ema), color="#1565c0", lw=2, label="total loss (EMA)")
            for (k, v), c in zip(self.parts.items(), ("#ef6c00", "#2e7d32", "#6a1b9a")):
                n = min(len(v), len(self.steps))
                ax.plot(self.steps[-n:], _ema(v[-n:], self.ema), color=c, lw=1.4, ls="--", label=f"{k} (EMA)")
            ax.set_title(f"train loss — step {self.steps[-1]}, last {self.losses[-1]:.4f}")
        ax.set_xlabel("step")
        ax.set_ylabel("loss")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right")
        if self.evals:
            ax2 = axes[1]
            for metric, (s, v) in self.evals.items():
                ax2.plot(s, v, marker="o", label=metric)
                ax2.annotate(f"{v[-1]:.3f}", (s[-1], v[-1]), textcoords="offset points", xytext=(4, 4), fontsize=8)
            ax2.set_xlabel("step")
            ax2.set_ylabel("validation")
            ax2.set_title("validation metrics")
            ax2.grid(alpha=0.3)
            ax2.legend(loc="lower right")
        fig.suptitle(self.title)
        fig.tight_layout()
        return fig

    def _draw(self):
        from IPython.display import display
        fig = self._figure()
        if self.handle is None:
            self.handle = display(fig, display_id=True)
        else:
            self.handle.update(fig)
        plt.close(fig)

    def close(self):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with open(self.out_dir / f"{self.name}_loss.csv", "w", newline="") as f:
            w = csv.writer(f)
            keys = list(self.parts)
            w.writerow(["step", "loss"] + keys)
            for i, (s, l) in enumerate(zip(self.steps, self.losses)):
                w.writerow([s, l] + [self.parts[k][i] if i < len(self.parts[k]) else "" for k in keys])
        fig = self._figure()
        png = self.out_dir / f"{self.name}_loss.png"
        fig.savefig(png, dpi=150, bbox_inches="tight")
        if self.live:
            if self.handle is None:
                from IPython.display import display
                display(fig)
            else:
                self.handle.update(fig)
        plt.close(fig)
        print(f"Saved loss curve -> {png}")
