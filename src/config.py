"""Paths, labels, and the one architecture used for every modality."""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(
    os.environ.get(
        "EEG_ECG_DATA",
        REPO.parent / "IEE_IEG_AI_CLASSIFICATION SYSTEM" / "dataset_Filtered",
    )
)

SEED = 42
EPOCHS = 30
BATCH = 64
PATIENCE = 8

# event_id coding used by the training tables
LABELS = {
    0: "coordination",
    1: "concentration",
    2: "reaction",
    3: "memory",
    4: "synchronization",
    5: "rest",
}
N_CLASSES = 6

# Canonical column order after the stream-order correction.
# Eye tracking 0:26, EEG 26:45, ECG 45:46.
ET = slice(0, 26)
EEG = slice(26, 45)
ECG = slice(45, 46)

MODALITIES = {
    "ET": [ET],
    "EEG": [EEG],
    "ECG": [ECG],
    "ET+EEG": [ET, EEG],
    "ET+ECG": [ET, ECG],
    "EEG+ECG": [EEG, ECG],
    "fused": [ET, EEG, ECG],
}

# Phys modalities are present for every six-class recording.
# ET modalities are fit only where the eye stream covers all six tasks.
PHYS_MODALITIES = ["EEG", "ECG", "EEG+ECG"]
ET_MODALITIES = ["ET", "ET+EEG", "ET+ECG", "fused"]
MODALITY_ORDER = PHYS_MODALITIES + ET_MODALITIES

EYE_NAMES = [
    "validL", "validR",
    "gazeoriginLX", "gazeoriginLY", "gazeoriginLZ",
    "gazeoriginRX", "gazeoriginRY", "gazeoriginRZ",
    "gazeLX", "gazeLY", "gazeLZ",
    "gazeRX", "gazeRY", "gazeRZ",
    "pupilL", "pupilR",
    "eye_opennessL", "eye_opennessR",
    "pupilLSensorPosX", "pupilLSensorPosY", "pupilLSensorPosZ",
    "pupilRSensorPosX", "pupilRSensorPosY", "pupilRSensorPosZ",
    "convergence_distance_mm", "convergence_distance_validity",
]
EEG_NAMES = [
    "FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "FZ", "CZ", "PZ",
]
ECG_NAMES = ["ECG"]
CANONICAL_NAMES = EYE_NAMES + EEG_NAMES + ECG_NAMES
