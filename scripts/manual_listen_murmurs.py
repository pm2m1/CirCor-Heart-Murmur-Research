# Run by hand by Parth on 2026-12-26.
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

from ec418.data.circor import load_patients, recording_table

patients = load_patients("data/raw/circor_training_data")
records = recording_table(patients)

records = records[
    (records["murmur"] == "Present") &
    records["murmur_at_location"] &
    records["tsv"].notna()
]

colors = {
    1: ("S1", "royalblue"),
    2: ("Systole", "orange"),
    3: ("S2", "green"),
    4: ("Diastole", "purple")
}

seen = set()

for row in records.itertuples():

    if row.subject_id in seen:
        continue

    if not Path(row.tsv).is_file():
        continue

    phases = np.loadtxt(row.tsv, ndmin=2)

    if not np.any(phases[:, 2] > 0):
        continue

    fs, signal = wavfile.read(row.wav)
    time = np.arange(len(signal)) / fs

    print(f"\nRecording {len(seen) + 1}: {row.rec_id}")
    print(f"Subject: {row.subject_id}")
    print(f"Location: {row.location}")
    print(f"Duration: {len(signal) / fs:.2f} seconds")

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(time, signal, color="black", linewidth=0.5)

    used = set()

    for start, end, phase in phases:
        if phase in colors:
            name, color = colors[int(phase)]

            ax.axvspan(
                start, end,
                color=color,
                alpha=0.25,
                label=name if name not in used else None
            )
            used.add(name)

    ax.set_title(row.rec_id)
    ax.set_xlabel("Time (seconds)")
    ax.legend()
    fig.tight_layout()

    plt.show(block=False)
    plt.pause(0.5)

    player = subprocess.Popen(["afplay", row.wav])
    plt.show(block=True)

    if player.poll() is None:
        player.terminate()

    seen.add(row.subject_id)

    if len(seen) == 3:
        break

print(f"\nCompleted playback of {len(seen)} recordings.")
