"""Architecture constants of the Brain-to-Text '25 T15 baseline decoder (Card et al., NEJM 2024; the PyTorch baseline
of the Brain-to-Text '25 competition), from the paper, the published hyperparameters and the checkpoint shapes.

Signal path, per trial:
  512 neural features per 20 ms bin (threshold crossings and spike-band power of 256 electrodes)
  -> Gaussian smoothing along time (std 2 bins, taps where the kernel > 0.01, 'valid')
  -> day-specific input layer: x @ W_day + b_day (512 x 512), softsign
  -> patches of 14 bins with stride 4, flattened bin-major (one GRU step every 4 bins = 80 ms)
  -> 5-layer unidirectional GRU, 768 units, learned initial state h0 shared by all layers
  -> linear head to 41 classes: CTC blank, 39 ARPAbet phonemes, word boundary.
"""

from __future__ import annotations

NEURAL_DIM = 512
UNITS = 768
LAYERS = 5
CLASSES = 41
PATCH = 14
STRIDE = 4
GATES = 3  # r, z, n (PyTorch GRU row order of weight_ih / weight_hh)
INPUT0 = NEURAL_DIM * PATCH  # 7168, the first GRU layer's input width
BIN_MS = 20
STEP_MS = BIN_MS * STRIDE  # 80 ms of signal per GRU step

SMOOTH_STD = 2.0
SMOOTH_SIZE = 100
SMOOTH_MIN = 0.01

# The 45 recording sessions, in checkpoint order: day layer i belongs to SESSIONS[i].
SESSIONS = (
    "t15.2023.08.11", "t15.2023.08.13", "t15.2023.08.18", "t15.2023.08.20", "t15.2023.08.25", "t15.2023.08.27",
    "t15.2023.09.01", "t15.2023.09.03", "t15.2023.09.24", "t15.2023.09.29", "t15.2023.10.01", "t15.2023.10.06",
    "t15.2023.10.08", "t15.2023.10.13", "t15.2023.10.15", "t15.2023.10.20", "t15.2023.10.22", "t15.2023.11.03",
    "t15.2023.11.04", "t15.2023.11.17", "t15.2023.11.19", "t15.2023.11.26", "t15.2023.12.03", "t15.2023.12.08",
    "t15.2023.12.10", "t15.2023.12.17", "t15.2023.12.29", "t15.2024.02.25", "t15.2024.03.03", "t15.2024.03.08",
    "t15.2024.03.15", "t15.2024.03.17", "t15.2024.04.25", "t15.2024.04.28", "t15.2024.05.10", "t15.2024.06.14",
    "t15.2024.07.19", "t15.2024.07.21", "t15.2024.07.28", "t15.2025.01.10", "t15.2025.01.12", "t15.2025.03.14",
    "t15.2025.03.16", "t15.2025.03.30", "t15.2025.04.13",
)
N_DAYS = len(SESSIONS)

# Class index -> symbol. 0 is the CTC blank, 40 the word boundary.
PHONEMES = (
    "BLANK",
    "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER", "EY", "F", "G", "HH", "IH", "IY", "JH",
    "K", "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH", "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH",
    "|",
)
BLANK = 0


def n_steps(n_bins: int, smooth_taps: int) -> int:
    """GRU steps of a trial of `n_bins` bins: 'valid' smoothing drops taps - 1 bins, then patches of PATCH, stride
    STRIDE. 0 when the trial is shorter than one patch."""
    t = n_bins - (smooth_taps - 1)
    return 0 if t < PATCH else (t - PATCH) // STRIDE + 1
