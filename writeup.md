# QRNG Visualised: Why Quantum Randomness Can't Be Predicted
### Subtitle: An interactive Qiskit notebook contrasting seeded PRNGs with Hadamard-gate measurement

**Team Name:** Extended ER Diagram
**Team Members:** Utkarsh Mishra, Adwit Tiwari, Suhani Jain, Samarth Premchandani
**Institution:** VIT Chennai
**Track:** Track 6 – Quantum Random Number Generation (QRNG)

## Problem
Classical software random generators are pseudo-random (PRNGs): deterministic formulas initialized by a seed. Anyone who learns the seed or observes enough outputs can reproduce the entire future stream, creating vulnerabilities in cryptography, simulations, and fair sampling. Beginners often struggle to visualize why seeded generators fail and how quantum mechanics fundamentally differs.

## Our Solution
We built an interactive, self-contained Qiskit + `ipywidgets` visual tutorial comparing a small-modulus Linear Congruential Generator (LCG) against a quantum circuit built from Hadamard gates and measurement. Rather than relying on dense math alone, the notebook renders side-by-side bit heatmaps, cycle-period plots, Bloch sphere states, and live controls so learners can test randomness interactively.

## How It Works
1. **Classical PRNG:** A deterministic LCG (`x = (a*x + c) % 64`) demonstrates identical output from repeated seeds and plots its repeating period.
2. **Hadamard Superposition:** Starting from $|0\rangle$, applying $H$ places a qubit into $(|0\rangle + |1\rangle)/\sqrt{2}$, visualized via the circuit diagram and Bloch sphere.
3. **Measurement:** Measuring 8 qubits across 1,024 shots collapses each qubit via the Born rule ($P(0)=P(1)=0.5$), producing 8,192 random bits and 0–255 integers.
4. **Randomness Tests:** Side-by-side 0/1 histograms, 64×64 bit-distribution heatmaps, 0–255 distributions, and Shannon entropy per bit expose visible stripes in the LCG versus uniform noise in the quantum stream.

## Interactivity
An `ipywidgets` control panel lets users vary the qubit count (1–10), shot count (100–5,000), and generator mode (Classical LCG vs. Quantum Hadamard) to regenerate plots and entropy metrics on demand. A NumPy Born-rule statevector fallback ensures the notebook runs even without Qiskit installed.

## Accuracy Note
Running Qiskit's `AerSimulator` on classical hardware still relies on a classical underlying RNG to sample Born-rule probabilities. True, non-deterministic physical randomness requires actual quantum processors or optical hardware such as photonic beam-splitter QRNGs.

## Links
- **Notebook:** <FILL_KAGGLE_NOTEBOOK_URL>
- **Video:** <FILL_YOUTUBE_VIDEO_URL>
- **GitHub:** <FILL_GITHUB_REPO_URL>
