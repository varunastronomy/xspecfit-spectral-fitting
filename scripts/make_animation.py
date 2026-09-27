"""Create the synthetic XSpecFit documentation animation."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter


def main():
    rng = np.random.default_rng(8)
    energy = np.geomspace(0.4, 10, 70)
    model = 35 * energy**-1.25 * np.exp(-energy / 7) + 8 * np.exp(-((energy - 1.2) / 0.42) ** 2)
    data = np.maximum(model + rng.normal(0, np.sqrt(model), energy.size), 0.08)
    error = np.sqrt(data)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 5), gridspec_kw={"height_ratios": [3, 1]}, facecolor="#061225")
    for ax in (top, bottom):
        ax.set_facecolor("#091a31"); ax.tick_params(colors="white")
    top.errorbar(energy, data, error, fmt=".", color="#d9f3ff", alpha=.75)
    fit, = top.plot([], [], color="#4fddff", lw=2)
    residual, = bottom.plot([], [], ".", color="#c084fc")
    top.set(xscale="log", yscale="log", xlim=(energy.min(), energy.max()), ylim=(.05, data.max()*2), ylabel="Synthetic counts")
    bottom.axhline(0, color="white", lw=.7); bottom.set(xscale="log", xlim=(energy.min(), energy.max()), ylim=(-4, 4), xlabel="Energy (keV)", ylabel="Residual")
    fig.suptitle("Synthetic fitting workflow — not observational data", color="white"); fig.tight_layout()
    def update(frame):
        stop = max(2, frame + 2)
        fit.set_data(energy[:stop], model[:stop])
        residual.set_data(energy[:stop], (data[:stop] - model[:stop]) / error[:stop])
        return fit, residual
    anim = FuncAnimation(fig, update, frames=energy.size - 1, interval=70)
    anim.save(Path(__file__).resolve().parents[1] / "assets/xspecfit-workflow.gif", writer=PillowWriter(fps=14), dpi=80)
    plt.close(fig)


if __name__ == "__main__": main()
