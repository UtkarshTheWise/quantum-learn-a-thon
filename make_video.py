"""Generate the 1280x720, 30 fps explainer video assets/qrng_explainer.mp4 (~85 s) with music."""

from __future__ import annotations

import subprocess
import tempfile
import wave
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.patches import Circle
import numpy as np
from scipy.signal import butter, sosfilt

from qrng_utils import lcg_bits, lcg_sequence, quantum_bits_qiskit

FPS = 30
SCENE_DURATIONS = [7, 18, 18, 18, 17, 7]  # 85 s total (snappier pacing, well under 180 s)
SCENE_FRAMES = [d * FPS for d in SCENE_DURATIONS]
SCENE_STARTS = np.cumsum([0] + SCENE_FRAMES[:-1]).tolist()
TOTAL_FRAMES = sum(SCENE_FRAMES)

BG = "#0b1020"
CARD = "#131b33"
FG = "#f8fafc"
MUTED = "#94a3b8"
ACCENT_BLUE = "#38bdf8"
ACCENT_GREEN = "#34d399"
ACCENT_RED = "#fb7185"
ACCENT_GOLD = "#fbbf24"


def synthesize_ambient_music(duration_sec: float, wav_path: Path, sr: int = 44100) -> None:
    """Synthesize a warm, gentle ambient electronic soundtrack as a stereo WAV."""
    n_samples = int(duration_sec * sr)
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False)

    # Uplifting progression: Cmaj9 -> Am9 -> Fmaj7 -> G6 (4s per chord)
    chords = [
        [130.81, 196.00, 246.94, 293.66, 329.63],  # C3, G3, B3, D4, E4
        [110.00, 164.81, 220.00, 246.94, 261.63],  # A2, E3, A3, B3, C4
        [87.31, 174.61, 220.00, 261.63, 329.63],   # F2, F3, A3, C4, E4
        [98.00, 196.00, 246.94, 293.66, 329.63],   # G2, G3, B3, D4, E4
    ]
    arp_notes = [
        [261.63, 329.63, 392.00, 493.88, 587.33, 493.88, 392.00, 329.63],
        [220.00, 261.63, 329.63, 392.00, 493.88, 392.00, 329.63, 261.63],
        [174.61, 220.00, 261.63, 329.63, 392.00, 329.63, 261.63, 220.00],
        [196.00, 246.94, 293.66, 392.00, 440.00, 392.00, 293.66, 246.94],
    ]

    chord_len = 4.0
    pad_l = np.zeros(n_samples, dtype=np.float64)
    pad_r = np.zeros(n_samples, dtype=np.float64)

    # Smooth warm pad with slight stereo detune
    n_chords = int(np.ceil(duration_sec / chord_len))
    for c_idx in range(n_chords):
        start_s = int(c_idx * chord_len * sr)
        end_s = min(n_samples, int((c_idx + 1) * chord_len * sr))
        if start_s >= end_s:
            break
        seg_t = t[start_s:end_s] - c_idx * chord_len
        seg_len = end_s - start_s
        fade_in = min(int(0.6 * sr), seg_len // 3)
        fade_out = min(int(0.6 * sr), seg_len // 3)
        env = np.ones(seg_len, dtype=np.float64)
        if fade_in > 0:
            env[:fade_in] = np.linspace(0.0, 1.0, fade_in)
        if fade_out > 0:
            env[-fade_out:] = np.linspace(1.0, 0.0, fade_out)

        notes = chords[c_idx % len(chords)]
        sig_l = np.zeros(seg_len, dtype=np.float64)
        sig_r = np.zeros(seg_len, dtype=np.float64)
        for j, freq in enumerate(notes):
            detune = 1.0 + (j - 2) * 0.0018
            sig_l += np.sin(2.0 * np.pi * freq * seg_t) * (0.24 if j > 0 else 0.34)
            sig_r += np.sin(2.0 * np.pi * (freq * detune) * seg_t + 0.35 * j) * (0.24 if j > 0 else 0.34)
        pad_l[start_s:end_s] += sig_l * env
        pad_r[start_s:end_s] += sig_r * env

    # Gentle plucked arpeggio (0.5 s step)
    step_dur = 0.5
    arp_l = np.zeros(n_samples, dtype=np.float64)
    arp_r = np.zeros(n_samples, dtype=np.float64)
    n_steps = int(np.ceil(duration_sec / step_dur))
    for s_idx in range(n_steps):
        start_s = int(s_idx * step_dur * sr)
        note_samples = min(int(0.85 * sr), n_samples - start_s)
        if note_samples <= 0:
            break
        c_idx = int((s_idx * step_dur) // chord_len) % len(chords)
        freq = arp_notes[c_idx][s_idx % 8]
        nt = np.arange(note_samples, dtype=np.float64) / sr
        attack = np.minimum(1.0, nt / 0.015)
        decay = np.exp(-nt * 4.5)
        tone = attack * decay * (
            0.75 * np.sin(2.0 * np.pi * freq * nt)
            + 0.25 * np.sin(2.0 * np.pi * (2.0 * freq) * nt) * np.exp(-nt * 8.0)
        )
        pan = 0.35 if (s_idx % 2 == 0) else 0.65
        arp_l[start_s : start_s + note_samples] += tone * (1.0 - pan) * 0.45
        arp_r[start_s : start_s + note_samples] += tone * pan * 0.45

    # Soft stereo echo on arpeggio
    delay_l = int(0.375 * sr)
    delay_r = int(0.500 * sr)
    echo_l = np.zeros_like(arp_l)
    echo_r = np.zeros_like(arp_r)
    if delay_l < n_samples:
        echo_l[delay_l:] = arp_r[:-delay_l] * 0.32
    if delay_r < n_samples:
        echo_r[delay_r:] = arp_l[:-delay_r] * 0.28

    mix_l = pad_l * 0.45 + arp_l + echo_l
    mix_r = pad_r * 0.45 + arp_r + echo_r

    # Low-pass filter at 2400 Hz for warm, non-fatiguing background tone
    sos = butter(4, 2400.0, btype="low", fs=sr, output="sos")
    mix_l = sosfilt(sos, mix_l)
    mix_r = sosfilt(sos, mix_r)

    # Global fade-in (2.0s) and fade-out (3.0s)
    g_in = min(int(2.0 * sr), n_samples // 4)
    g_out = min(int(3.0 * sr), n_samples // 4)
    global_env = np.ones(n_samples, dtype=np.float64)
    global_env[:g_in] = np.linspace(0.0, 1.0, g_in)
    global_env[-g_out:] = np.linspace(1.0, 0.0, g_out)
    mix_l *= global_env
    mix_r *= global_env

    # Normalize gently to ~ -10 dBFS peak so it stays pleasant under captions
    peak = max(float(np.max(np.abs(mix_l))), float(np.max(np.abs(mix_r))), 1e-9)
    scale = 0.32 / peak
    stereo = np.stack([mix_l * scale, mix_r * scale], axis=1)
    pcm = np.clip(stereo * 32767.0, -32767, 32767).astype(np.int16)

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _scene_for_frame(frame: int) -> tuple[int, int, float]:
    for idx in range(len(SCENE_FRAMES)):
        start = SCENE_STARTS[idx]
        end = start + SCENE_FRAMES[idx]
        if frame < end:
            local = frame - start
            progress = local / max(1, SCENE_FRAMES[idx] - 1)
            return idx, local, progress
    return len(SCENE_FRAMES) - 1, SCENE_FRAMES[-1] - 1, 1.0


def _format_bit_grid(bits: np.ndarray, target_char: str, n_show: int, cols: int = 20, rows: int = 10) -> str:
    """Format revealed bits as two aligned monospace grids for fast rendering."""
    lines = []
    for r in range(rows):
        row_chars = []
        for c in range(cols):
            idx = r * cols + c
            if idx < n_show:
                ch = str(int(bits[idx]))
                row_chars.append(ch if ch == target_char else " ")
            else:
                row_chars.append(" ")
        lines.append("  ".join(row_chars))
    return "\n".join(lines)


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "qrng_explainer.mp4"

    lcg_seq = lcg_sequence(seed=7, n_values=48, a=9, c=5, m=32)
    q_bits_stream, _, backend_name = quantum_bits_qiskit(n_qubits=8, shots=640)
    q_meas_bits = q_bits_stream[:200]
    lcg_map = lcg_bits(n_bits=4096, seed=42, a=21, c=7, m=64).reshape(64, 64)
    q_map = q_bits_stream[:4096].reshape(64, 64)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)
    state: dict = {"scene": -1, "artists": {}, "last_n_bits": -1}

    def add_caption(text: str, step_label: str) -> None:
        fig.text(
            0.05, 0.93, step_label,
            fontsize=12, fontweight="bold", color=ACCENT_BLUE, ha="left", va="center",
        )
        fig.text(
            0.95, 0.93, "Team Extended ER Diagram • VIT Chennai",
            fontsize=11, color=MUTED, ha="right", va="center",
        )
        fig.text(
            0.5, 0.075, text,
            fontsize=21, fontweight="bold", color=FG, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.45", facecolor=CARD, edgecolor=ACCENT_BLUE, lw=1.5),
        )

    def setup_scene(scene_idx: int) -> None:
        fig.clear()
        fig.set_facecolor(BG)
        artists: dict = {}

        if scene_idx == 0:
            ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
            ax.axis("off")
            t1 = ax.text(
                0.5, 0.64, "Quantum Random Number Generation",
                fontsize=34, fontweight="bold", color=FG, ha="center", va="center", alpha=0.0,
            )
            t2 = ax.text(
                0.5, 0.51, "True Randomness vs. Seeded Pseudo-Randomness",
                fontsize=20, color=ACCENT_BLUE, ha="center", va="center", alpha=0.0,
            )
            t3 = ax.text(
                0.5, 0.35, "Team: Extended ER Diagram\nUtkarsh Mishra • Adwit Tiwari • Suhani Jain • Samarth Premchandani\nVIT Chennai • Track 6 (QRNG)",
                fontsize=14.5, color=MUTED, ha="center", va="center", linespacing=1.6, alpha=0.0,
            )
            artists = {"texts": [t1, t2, t3]}

        elif scene_idx == 1:
            add_caption("Same seed → same numbers. Predictable.", "1 / 4  Classical PRNG (LCG, m = 32)")
            ax = fig.add_axes([0.08, 0.20, 0.86, 0.65], facecolor=CARD)
            ax.set_xlim(-1, 48)
            ax.set_ylim(-2, 34)
            ax.set_xlabel("Step Index", color=FG, fontsize=13)
            ax.set_ylabel("Generated Value (0–31)", color=FG, fontsize=13)
            ax.set_title("xₙ₊₁ = (9·xₙ + 5) mod 32  |  Seed = 7  |  Period = 32", color=FG, fontsize=15, pad=10)
            ax.tick_params(colors=MUTED, labelsize=11)
            ax.grid(True, alpha=0.2, color=MUTED)
            for s in ax.spines.values():
                s.set_color("#334155")

            cycle_span = ax.axvspan(32, 47.5, color=ACCENT_RED, alpha=0.0)
            line_base, = ax.plot([], [], "-o", color=ACCENT_BLUE, lw=2.2, ms=6, label="First cycle (steps 0–31)")
            line_rep, = ax.plot([], [], "-o", color=ACCENT_RED, lw=2.5, ms=7, label="Exact repeat (steps 32–47)")
            repeat_note = ax.text(
                39.5, 29.5, "CYCLE REPEATS!\nExact same numbers",
                color=ACCENT_RED, fontsize=13, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.35", facecolor=BG, edgecolor=ACCENT_RED, lw=1.4),
                alpha=0.0,
            )
            ax.legend(loc="upper left", facecolor=BG, edgecolor="#334155", labelcolor=FG, fontsize=11)
            artists = {
                "line_base": line_base,
                "line_rep": line_rep,
                "cycle_span": cycle_span,
                "repeat_note": repeat_note,
            }

        elif scene_idx == 2:
            add_caption("Hadamard puts the qubit in equal superposition.", "2 / 4  Quantum Superposition (H Gate)")
            ax_circ = fig.add_axes([0.07, 0.19, 0.45, 0.66], facecolor=BG)
            ax_circ.set_xlim(-1.45, 1.45)
            ax_circ.set_ylim(-1.35, 1.50)
            ax_circ.set_aspect("equal")
            ax_circ.axis("off")
            ax_circ.add_patch(Circle((0, 0), 1.0, fill=False, edgecolor=ACCENT_BLUE, lw=2.5))
            ax_circ.plot([-1.05, 1.05], [0, 0], "--", color="#475569", lw=1.2)
            ax_circ.plot([0, 0], [-1.05, 1.05], "--", color="#475569", lw=1.2)
            ax_circ.text(0, 1.15, "|0⟩", color=FG, fontsize=18, fontweight="bold", ha="center", va="center")
            ax_circ.text(0, -1.16, "|1⟩", color=FG, fontsize=18, fontweight="bold", ha="center", va="center")
            ax_circ.text(1.24, 0, "|+⟩", color=ACCENT_GREEN, fontsize=18, fontweight="bold", ha="center", va="center")
            ax_circ.text(-1.24, 0, "|-⟩", color=MUTED, fontsize=16, ha="center", va="center")
            arrow, = ax_circ.plot([0, 0], [0, 1], color=ACCENT_GOLD, lw=4.5, solid_capstyle="round")
            tip, = ax_circ.plot([0], [1], "o", color=ACCENT_GOLD, ms=12)
            gate_badge = ax_circ.text(
                0.0, 1.40, "Initial state: |0⟩", color=FG, fontsize=13, fontweight="bold",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.35", facecolor=CARD, edgecolor=ACCENT_GOLD, lw=1.5),
            )

            ax_prob = fig.add_axes([0.58, 0.24, 0.34, 0.56], facecolor=CARD)
            ax_prob.set_ylim(0, 1.15)
            ax_prob.set_ylabel("Measurement Probability", color=FG, fontsize=13)
            ax_prob.set_title("Born-Rule Probabilities", color=FG, fontsize=15, pad=10)
            ax_prob.tick_params(colors=FG, labelsize=12)
            for s in ax_prob.spines.values():
                s.set_color("#334155")
            bars = ax_prob.bar(["P(|0⟩)", "P(|1⟩)"], [1.0, 0.0], color=[ACCENT_BLUE, ACCENT_GREEN], width=0.5)
            p0_txt = ax_prob.text(0, 1.04, "100%", color=FG, fontsize=13, fontweight="bold", ha="center")
            p1_txt = ax_prob.text(1, 0.04, "0%", color=FG, fontsize=13, fontweight="bold", ha="center")
            artists = {
                "arrow": arrow,
                "tip": tip,
                "gate_badge": gate_badge,
                "bars": bars,
                "p0_txt": p0_txt,
                "p1_txt": p1_txt,
            }

        elif scene_idx == 3:
            add_caption("Measurement collapses it: 0 or 1 at random.", "3 / 4  Quantum Measurement")
            ax_bits = fig.add_axes([0.07, 0.22, 0.45, 0.62], facecolor=CARD)
            ax_bits.set_xlim(0, 1)
            ax_bits.set_ylim(0, 1)
            ax_bits.axis("off")
            ax_bits.set_title("Measured Qubit Outcomes (200 shots)", color=FG, fontsize=14, pad=10)
            txt_zeros = ax_bits.text(
                0.5, 0.5, "", family="monospace", color=ACCENT_BLUE,
                fontsize=12.5, fontweight="bold", ha="center", va="center", linespacing=2.05,
            )
            txt_ones = ax_bits.text(
                0.5, 0.5, "", family="monospace", color=ACCENT_GREEN,
                fontsize=12.5, fontweight="bold", ha="center", va="center", linespacing=2.05,
            )

            ax_bar = fig.add_axes([0.58, 0.24, 0.35, 0.58], facecolor=CARD)
            ax_bar.set_ylim(0, 100)
            ax_bar.axhline(50, color=ACCENT_GOLD, ls="--", lw=1.6, label="Ideal 50% Split")
            ax_bar.set_ylabel("Share of Outcomes (%)", color=FG, fontsize=13)
            ax_bar.set_title("Live 0 vs. 1 Distribution", color=FG, fontsize=14, pad=10)
            ax_bar.tick_params(colors=FG, labelsize=12)
            for s in ax_bar.spines.values():
                s.set_color("#334155")
            bars = ax_bar.bar(["0", "1"], [0.0, 0.0], color=[ACCENT_BLUE, ACCENT_GREEN], width=0.5)
            ax_bar.legend(loc="upper right", facecolor=BG, edgecolor="#334155", labelcolor=FG, fontsize=11)
            lbl0 = ax_bar.text(0, 3, "0 (0%)", color=FG, fontsize=12, fontweight="bold", ha="center")
            lbl1 = ax_bar.text(1, 3, "0 (0%)", color=FG, fontsize=12, fontweight="bold", ha="center")
            state["last_n_bits"] = -1
            artists = {"txt_zeros": txt_zeros, "txt_ones": txt_ones, "bars": bars, "lbl0": lbl0, "lbl1": lbl1}

        elif scene_idx == 4:
            add_caption("PRNG shows repeating stripes; QRNG looks like uniform noise.", "4 / 4  64×64 Bit-Distribution Heatmaps (4,096 bits)")
            ax_l = fig.add_axes([0.08, 0.21, 0.38, 0.63], facecolor=CARD)
            im_l = ax_l.imshow(np.full((64, 64), 0.5), cmap="magma", vmin=0, vmax=1, interpolation="nearest")
            ax_l.set_title("Classical Seeded LCG (m = 64)", color=ACCENT_RED, fontsize=14, fontweight="bold", pad=8)
            ax_l.set_xlabel("Bit Column", color=MUTED, fontsize=11)
            ax_l.set_ylabel("Bit Row", color=MUTED, fontsize=11)
            ax_l.tick_params(colors=MUTED, labelsize=10)

            ax_r = fig.add_axes([0.54, 0.21, 0.38, 0.63], facecolor=CARD)
            im_r = ax_r.imshow(np.full((64, 64), 0.5), cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
            ax_r.set_title(f"Quantum Hadamard ({backend_name})", color=ACCENT_GREEN, fontsize=14, fontweight="bold", pad=8)
            ax_r.set_xlabel("Bit Column", color=MUTED, fontsize=11)
            ax_r.set_ylabel("Bit Row", color=MUTED, fontsize=11)
            ax_r.tick_params(colors=MUTED, labelsize=10)
            artists = {"im_l": im_l, "im_r": im_r}

        elif scene_idx == 5:
            ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
            ax.axis("off")
            ax.text(0.5, 0.80, "Why Quantum Randomness Matters", fontsize=30, fontweight="bold", color=FG, ha="center")
            bullets = (
                "•  Cryptography: unpredictable keys that cannot be guessed from a seed\n"
                "•  Simulations: unbiased Monte Carlo sampling across science & finance\n"
                "•  Fairness: verifiable randomness for lotteries, gaming, and audits\n"
                "•  Real Hardware: simulators use classical RNGs — real QRNGs use QPUs or optics"
            )
            ax.text(
                0.5, 0.50, bullets, fontsize=17, color="#e2e8f0", ha="center", va="center", linespacing=1.8,
                bbox=dict(boxstyle="round,pad=0.8", facecolor=CARD, edgecolor=ACCENT_GREEN, lw=1.6),
            )
            ax.text(
                0.5, 0.19, "Notebook link on Kaggle  •  Team Extended ER Diagram (VIT Chennai)",
                fontsize=16, fontweight="bold", color=ACCENT_GOLD, ha="center",
            )
            artists = {}

        state["scene"] = scene_idx
        state["artists"] = artists

    def update(frame: int) -> list:
        scene_idx, _, progress = _scene_for_frame(frame)
        if state["scene"] != scene_idx:
            setup_scene(scene_idx)

        art = state["artists"]
        if scene_idx == 0:
            alpha = min(1.0, progress / 0.25)
            for txt in art["texts"]:
                txt.set_alpha(alpha)

        elif scene_idx == 1:
            n_show = min(48, max(1, int(progress * 62)))
            x_base = list(range(min(n_show, 32)))
            y_base = lcg_seq[: len(x_base)]
            art["line_base"].set_data(x_base, y_base)
            if n_show > 32:
                x_rep = list(range(32, n_show))
                y_rep = lcg_seq[32:n_show]
                art["line_rep"].set_data(x_rep, y_rep)
                art["cycle_span"].set_alpha(0.18)
                art["repeat_note"].set_alpha(1.0)

        elif scene_idx == 2:
            t = np.clip((progress - 0.12) / 0.58, 0.0, 1.0)
            theta = (np.pi / 2.0) * (1.0 - t)
            x, y = float(np.cos(theta)), float(np.sin(theta))
            art["arrow"].set_data([0, x], [0, y])
            art["tip"].set_data([x], [y])
            p0 = float(np.cos((np.pi / 4.0) * t) ** 2)
            p1 = 1.0 - p0
            art["bars"][0].set_height(p0)
            art["bars"][1].set_height(p1)
            art["p0_txt"].set_position((0, p0 + 0.04))
            art["p0_txt"].set_text(f"{p0 * 100:.0f}%")
            art["p1_txt"].set_position((1, p1 + 0.04))
            art["p1_txt"].set_text(f"{p1 * 100:.0f}%")
            if t == 0.0:
                art["gate_badge"].set_text("Initial state: |0⟩")
            elif t < 1.0:
                art["gate_badge"].set_text("Applying H gate...")
            else:
                art["gate_badge"].set_text("Superposition: (|0⟩ + |1⟩) / √2")

        elif scene_idx == 3:
            n_show = min(200, max(1, int(progress * 235)))
            if n_show != state["last_n_bits"]:
                state["last_n_bits"] = n_show
                art["txt_zeros"].set_text(_format_bit_grid(q_meas_bits, "0", n_show))
                art["txt_ones"].set_text(_format_bit_grid(q_meas_bits, "1", n_show))
                sample = q_meas_bits[:n_show]
                c1 = int(np.sum(sample))
                c0 = n_show - c1
                p0 = 100.0 * c0 / n_show
                p1 = 100.0 * c1 / n_show
                art["bars"][0].set_height(p0)
                art["bars"][1].set_height(p1)
                art["lbl0"].set_position((0, p0 + 3.0))
                art["lbl0"].set_text(f"{c0} ({p0:.1f}%)")
                art["lbl1"].set_position((1, p1 + 3.0))
                art["lbl1"].set_text(f"{c1} ({p1:.1f}%)")

        elif scene_idx == 4:
            rows = min(64, max(1, int(progress * 82)))
            buf_l = np.full((64, 64), 0.5)
            buf_r = np.full((64, 64), 0.5)
            buf_l[:rows, :] = lcg_map[:rows, :]
            buf_r[:rows, :] = q_map[:rows, :]
            art["im_l"].set_data(buf_l)
            art["im_r"].set_data(buf_r)

        return []

    duration_sec = TOTAL_FRAMES / FPS
    print(f"Rendering {TOTAL_FRAMES} frames ({duration_sec:.0f}s) + ambient music...")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_video = Path(tmpdir) / "silent.mp4"
        tmp_audio = Path(tmpdir) / "music.wav"

        synthesize_ambient_music(duration_sec=duration_sec, wav_path=tmp_audio)
        anim = FuncAnimation(fig, update, frames=TOTAL_FRAMES, interval=1000 / FPS, blit=False)
        writer = FFMpegWriter(fps=FPS, bitrate=2400, extra_args=["-pix_fmt", "yuv420p"])
        anim.save(str(tmp_video), writer=writer, dpi=100)
        plt.close(fig)

        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(tmp_video),
                "-i", str(tmp_audio),
                "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k",
                "-shortest",
                str(out_path),
            ],
            check=True,
        )

    print(f"Saved explainer video with music to {out_path}")


if __name__ == "__main__":
    main()
