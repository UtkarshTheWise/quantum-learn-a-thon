"""Shared PRNG and QRNG generation utilities for cover, video, and verification.

Note: qrng_notebook.ipynb contains self-contained copies of these functions
so it runs standalone on Kaggle without local imports.
"""

from __future__ import annotations

import math
import numpy as np

try:
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator

    HAS_QISKIT = True
except ImportError:
    HAS_QISKIT = False


def lcg_sequence(
    seed: int = 42,
    n_values: int = 140,
    a: int = 21,
    c: int = 7,
    m: int = 64,
) -> list[int]:
    """Generate a deterministic sequence using a Linear Congruential Generator."""
    x = seed % m
    seq: list[int] = []
    for _ in range(n_values):
        x = (a * x + c) % m
        seq.append(x)
    return seq


def lcg_bits(
    n_bits: int = 4096,
    seed: int = 42,
    a: int = 21,
    c: int = 7,
    m: int = 64,
) -> np.ndarray:
    """Generate a binary array of length n_bits from a small-modulus LCG."""
    bits_per_val = max(1, int(math.ceil(math.log2(m))))
    n_vals = math.ceil(n_bits / bits_per_val)
    seq = lcg_sequence(seed=seed, n_values=n_vals, a=a, c=c, m=m)
    bit_list: list[int] = []
    for val in seq:
        for shift in range(bits_per_val - 1, -1, -1):
            bit_list.append((val >> shift) & 1)
    return np.array(bit_list[:n_bits], dtype=np.uint8)


def quantum_bits_qiskit(n_qubits: int = 8, shots: int = 1024) -> tuple[np.ndarray, list[int], str]:
    """Generate quantum random bits and integers using Hadamard + measurement."""
    if HAS_QISKIT:
        qc = QuantumCircuit(n_qubits)
        for q in range(n_qubits):
            qc.h(q)
        qc.measure_all()
        sim = AerSimulator()
        job = sim.run(qc, shots=shots, memory=True)
        memory = job.result().get_memory()
        bits = np.array([int(ch) for sample in memory for ch in sample], dtype=np.uint8)
        integers = [int(sample, 2) for sample in memory]
        return bits, integers, "Qiskit AerSimulator"

    # Born-rule NumPy statevector fallback (unseeded)
    h_gate = (1.0 / np.sqrt(2.0)) * np.array([[1.0, 1.0], [1.0, -1.0]])
    ket0 = np.array([1.0, 0.0])
    state = h_gate @ ket0
    probs = np.abs(state) ** 2
    rng = np.random.default_rng()
    bits = rng.choice([0, 1], size=n_qubits * shots, p=probs).astype(np.uint8)
    bit_matrix = bits.reshape(shots, n_qubits)
    weights = (1 << np.arange(n_qubits - 1, -1, -1))
    integers = (bit_matrix @ weights).tolist()
    return bits, integers, "NumPy Statevector Fallback (Born-rule)"


def shannon_entropy_per_bit(bits: np.ndarray) -> float:
    """Compute Shannon entropy (in bits, max 1.0) of a 0/1 sequence."""
    if len(bits) == 0:
        return 0.0
    p1 = float(np.mean(bits))
    p0 = 1.0 - p1
    entropy = 0.0
    for p in (p0, p1):
        if p > 0.0:
            entropy -= p * math.log2(p)
    return entropy
