# QRNG Visualised: Why Quantum Randomness Can't Be Predicted

An interactive Qiskit + `ipywidgets` tutorial comparing deterministic classical Pseudo-Random Number Generators (seeded LCGs) against Quantum Random Number Generation using Hadamard superposition and Born-rule measurement.

![Quantum Random Number Generation Cover](assets/cover.png)

## Team — Extended ER Diagram (VIT Chennai)
- Utkarsh Mishra
- Adwit Tiwari
- Suhani Jain
- Samarth Premchandani

**Track:** Track 6 – Quantum Random Number Generation (QRNG)

## Links
- **Run on Kaggle:** [Kaggle Link](https://www.kaggle.com/code/utaxthe/qrng-visualised-team-extended-er-diagram)
- **Explainer Video (YouTube):** [Youtube_Link](https://youtu.be/NU1M46nnALs)

## Repository Contents
- `qrng_notebook.ipynb` — Self-contained interactive tutorial notebook (with pre-executed outputs)
- `make_cover.py` — Generates `assets/cover.png` (1200×630)
- `make_video.py` — Generates `assets/qrng_explainer.mp4` (1280×720, 30 fps)
- `qrng_utils.py` — Shared generator helpers used by the cover and video scripts
- `writeup.md` — Competition writeup (≤ 500 words)
- `requirements.txt` — Python dependencies

## Local Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook qrng_notebook.ipynb
```

To regenerate the media assets (requires `ffmpeg` on `PATH`):

```bash
python make_cover.py
python make_video.py
```

> **Note:** On Kaggle, open `qrng_notebook.ipynb` with **Internet ON** so the first code cell can install `qiskit`, `qiskit-aer`, `ipywidgets`, and `pylatexenc`. If Qiskit is unavailable, the notebook automatically falls back to a NumPy Born-rule statevector simulation.
