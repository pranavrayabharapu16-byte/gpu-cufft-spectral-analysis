# Batched cuFFT Spectral Analysis

**Author:** Pranav Rayabharapu
**Course:** GPU Programming Specialization — Course 3, CUDA at Scale for the Enterprise (Johns Hopkins University, via Coursera)
**Assignment:** CUDA at Scale Independent Project

## What this project does

This project performs spectral analysis on a large signal dataset: 200 synthetic multi-tone signals, each 8,192 samples long (1,638,400 samples in total). A batched 1-D FFT of all 200 signals is computed on the GPU with **cuFFT**, and a small CUDA kernel finds the dominant (peak) frequency of every signal. A serial CPU FFT of the same signals is run for correctness checking and for the speedup comparison.

Spectral analysis like this is used in audio processing, vibration monitoring, radio communications and radar — anywhere a signal's dominant frequencies have to be found quickly across many channels.

## Method

1. Each signal is a sum of three sinusoids (amplitudes 1.0, 0.5, 0.25) at random frequencies between 100 Hz and 3,500 Hz, plus Gaussian noise, sampled at 8,000 Hz. A Hann window is applied to keep spectral leakage low.
2. The true frequency of the loudest tone of every signal is recorded when the signal is generated, so peak detection can be checked exactly.
3. On the GPU, one batched **cuFFT** plan (`CUFFT_R2C`, batch = number of signals) transforms all signals in a single call.
4. A CUDA kernel (one block per signal) reduces the magnitude spectrum to find the peak-frequency bin of each signal.
5. A serial CPU radix-2 FFT of the same signals provides the correctness reference and the speedup comparison.

Libraries used: CUDA runtime, **cuFFT**. The program also works in a CPU-only mode (`--cpu`) so the mathematics can be verified on machines without a GPU.

## Repository layout

```
.
├── README.md             — this file
├── Makefile              — builds the GPU binary (nvcc) and the CPU-only binary (g++)
├── src/
│   └── spectral_analysis.cu — signal generation, cuFFT batch FFT, peak kernel, CPU FFT
├── scripts/
│   └── plot_spectrum.py  — plots the magnitude spectrum of signal 0
├── results/
│   ├── spectral_results.csv — per-signal true vs detected peak frequencies
│   ├── spectrum_signal0.csv — magnitude spectrum of signal 0
│   ├── spectrum_plot.png  — plot of signal 0's spectrum
│   └── run_log.txt       — console output of the verified GPU run
└── .github/workflows/ci.yml — GitHub Actions: builds with nvcc and runs --verify
```

## Requirements

- NVIDIA GPU with compute capability 7.5 or newer
- CUDA Toolkit 12.x or 13.x (`nvcc`) and a C++17 compiler
- For the CPU-only build: just `g++`
- For the plot: Python 3 with matplotlib

## Build and run

```bash
# GPU build (needs the CUDA Toolkit)
make

# Run the default 200 signals on the GPU (seed 42)
./spectral_analysis

# Run with 500 signals and a different seed
./spectral_analysis 500 123

# Self-check: compares GPU and CPU peaks against the known tones, prints PASS / FAIL
./spectral_analysis 200 42 --verify

# CPU-only run (no GPU needed)
./spectral_analysis --cpu

# CPU-only build with g++ (no CUDA Toolkit needed)
make cpu
./spectral_analysis_cpu 200 42 --verify

# Plot signal 0's spectrum (needs the run output in results/)
python3 scripts/plot_spectrum.py
```

Results are printed to the console and written to `results/spectral_results.csv` and `results/spectrum_signal0.csv`.

## Verified results

Verified on an NVIDIA Tesla T4 GPU (Google Colab, CUDA 13.0) with 200 signals of 8,192 samples (seed 42):

- GPU: cuFFT 0.08 ms + peak kernel 0.05 ms = 0.12 ms
- CPU (serial radix-2 FFT): 53.61 ms
- Speedup: 429.0x
- Peak detection accuracy: 200/200 within one bin (0.98 Hz) of the known loudest tone
- GPU vs CPU peak agreement: 200/200 within one bin
- Signal 0 peak magnitude: GPU 1790.69 vs CPU 1790.66 (relative difference 1.74e-05)
- VERIFICATION: PASS

The full console output is in `results/run_log.txt`, the per-signal results in `results/spectral_results.csv`, the signal-0 spectrum in `results/spectrum_signal0.csv`, and the spectrum plot in `results/spectrum_plot.png`.

## License

MIT — see `LICENSE`.
