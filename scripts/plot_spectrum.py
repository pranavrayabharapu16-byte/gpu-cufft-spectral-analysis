#!/usr/bin/env python3
"""Plot the magnitude spectrum of signal 0.

Reads the GPU spectrum written by spectral_analysis
(results/spectrum_signal0.csv) and the per-signal results
(results/spectral_results.csv), and saves a plot to
results/spectrum_plot.png.
"""

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

freqs = []
mags = []
with open("results/spectrum_signal0.csv", newline="") as f:
    for row in csv.DictReader(f):
        freqs.append(float(row["freq_hz"]))
        mags.append(float(row["magnitude"]))

true_freq = None
with open("results/spectral_results.csv", newline="") as f:
    for row in csv.DictReader(f):
        if int(row["signal"]) == 0:
            true_freq = float(row["true_freq_hz"])
            break

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(freqs, mags, color="#4da3ff", lw=1)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Magnitude")
ax.set_title("Signal 0 magnitude spectrum (GPU cuFFT)")
ax.set_xlim(0, 4000)
ax.grid(True, alpha=0.3)
if true_freq is not None:
    ax.axvline(true_freq, color="#ffb020", lw=2,
               label="strongest true tone: %.1f Hz" % true_freq)
    ax.legend()
fig.tight_layout()
fig.savefig("results/spectrum_plot.png", dpi=150)
print("saved results/spectrum_plot.png")
