"""Generate the 1200x630 Kaggle cover image assets/cover.png."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qrng_utils import lcg_bits, quantum_bits_qiskit, shannon_entropy_per_bit


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "cover.png"

    lcg_arr = lcg_bits(n_bits=4096, seed=42, a=21, c=7, m=64)
    q_bits, _, backend_name = quantum_bits_qiskit(n_qubits=8, shots=512)
    q_arr = q_bits[:4096]

    lcg_grid = lcg_arr.reshape(64, 64)
    q_grid = q_arr.reshape(64, 64)

    lcg_ent = shannon_entropy_per_bit(lcg_arr)
    q_ent = shannon_entropy_per_bit(q_arr)

    fig = plt.figure(figsize=(12, 6.3), dpi=100, facecolor="#0b1020")
    gs = fig.add_gridspec(1, 2, left=0.06, right=0.94, top=0.69, bottom=0.14, wspace=0.18)

    fig.text(
        0.5,
        0.915,
        "Quantum Random Number Generation",
        ha="center",
        va="center",
        fontsize=28,
        fontweight="bold",
        color="#f8fafc",
    )
    fig.text(
        0.5,
        0.835,
        "Seeded Classical PRNG (Predictable Cycles)  vs.  Hadamard + Measurement (Born-Rule Randomness)",
        ha="center",
        va="center",
        fontsize=12.5,
        color="#94a3b8",
    )

    ax_left = fig.add_subplot(gs[0, 0])
    ax_left.imshow(lcg_grid, cmap="magma", interpolation="nearest", vmin=0, vmax=1)
    ax_left.set_title(
        "Pseudo-random\nSeeded LCG (m = 64) • Visible Periodic Pattern",
        color="#fda4af",
        fontsize=13,
        fontweight="bold",
        pad=10,
    )
    ax_left.set_xlabel("Bit Column (0–63)", color="#cbd5e1", fontsize=10)
    ax_left.set_ylabel("Bit Row (0–63)", color="#cbd5e1", fontsize=10)
    ax_left.tick_params(colors="#94a3b8", labelsize=9)
    for spine in ax_left.spines.values():
        spine.set_edgecolor("#fb7185")
        spine.set_linewidth(1.5)

    ax_right = fig.add_subplot(gs[0, 1])
    ax_right.imshow(q_grid, cmap="viridis", interpolation="nearest", vmin=0, vmax=1)
    ax_right.set_title(
        f"Quantum random\nH Gate + Measurement • Uniform Noise (H = {q_ent:.4f})",
        color="#6ee7b7",
        fontsize=13,
        fontweight="bold",
        pad=10,
    )
    ax_right.set_xlabel("Bit Column (0–63)", color="#cbd5e1", fontsize=10)
    ax_right.set_ylabel("Bit Row (0–63)", color="#cbd5e1", fontsize=10)
    ax_right.tick_params(colors="#94a3b8", labelsize=9)
    for spine in ax_right.spines.values():
        spine.set_edgecolor("#34d399")
        spine.set_linewidth(1.5)

    fig.text(
        0.5,
        0.04,
        f"Team Extended ER Diagram • VIT Chennai • Track 6 (QRNG) • Backend: {backend_name}",
        ha="center",
        va="center",
        fontsize=10.5,
        color="#cbd5e1",
    )

    fig.savefig(out_path, dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved cover image to {out_path} (1200x630)")


if __name__ == "__main__":
    main()
