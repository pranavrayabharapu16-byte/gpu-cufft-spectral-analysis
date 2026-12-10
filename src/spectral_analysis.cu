// Batched cuFFT spectral analysis of synthetic multi-tone signals.
//
// Generates NSIGNALS synthetic signals (each a sum of three sinusoids plus
// noise), computes a batched 1-D FFT of all of them on the GPU with cuFFT,
// and finds the dominant (peak) frequency of every signal with a small CUDA
// kernel. A serial CPU radix-2 FFT of the same signals is run for
// correctness checking and for the speedup comparison.
//
// Author: Pranav Rayabharapu
// Course: GPU Programming Specialization - Course 3, CUDA at Scale for the
//         Enterprise (Johns Hopkins University, via Coursera)
// Assignment: CUDA at Scale Independent Project
//
// Build (GPU):  make          (needs the CUDA Toolkit)
// Build (CPU):  make cpu      (plain g++, no CUDA needed)
// Run:          ./spectral_analysis [num_signals] [seed] [--verify] [--cpu]

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <complex>
#include <vector>
#include <random>
#include <chrono>
#include <filesystem>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cufft.h>
#endif

namespace fs = std::filesystem;

static const int N = 8192;              // samples per signal (power of two)
static const float FS = 8000.0f;        // sample rate (Hz)
static const int NBINS = N / 2 + 1;     // real FFT output bins
static const int MAX_TONES = 3;         // sinusoids per signal
static const float NOISE_SIGMA = 0.1f;  // Gaussian noise level
static const float TWO_PI = 6.283185307179586f;

// ---------------------------------------------------------------------------
// Signal generation
// ---------------------------------------------------------------------------
struct SignalSet {
    std::vector<float> x;               // nsignals * N samples
    std::vector<float> strongest_freq;  // nsignals, loudest tone frequency
    int nsignals = 0;
};

static SignalSet generate_signals(int nsignals, unsigned long long seed) {
    SignalSet s;
    s.nsignals = nsignals;
    s.x.assign((size_t)nsignals * N, 0.0f);
    s.strongest_freq.assign(nsignals, 0.0f);

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> freq_dist(100.0f, 3500.0f);
    std::uniform_real_distribution<float> phase_dist(0.0f, TWO_PI);
    std::normal_distribution<float> noise_dist(0.0f, NOISE_SIGMA);
    const float amps[MAX_TONES] = {1.0f, 0.5f, 0.25f};

    // Hann window, applied to every signal to keep spectral leakage low.
    std::vector<float> window(N);
    for (int n = 0; n < N; ++n)
        window[n] = 0.5f * (1.0f - std::cos(TWO_PI * n / (N - 1)));

    for (int sig = 0; sig < nsignals; ++sig) {
        // Three tones, at least 100 Hz apart so their peaks never overlap.
        float f[MAX_TONES];
        for (int k = 0; k < MAX_TONES; ++k) {
            bool ok = false;
            while (!ok) {
                f[k] = freq_dist(rng);
                ok = true;
                for (int j = 0; j < k; ++j)
                    if (std::fabs(f[k] - f[j]) < 100.0f) ok = false;
            }
        }
        float ph[MAX_TONES];
        for (int k = 0; k < MAX_TONES; ++k) ph[k] = phase_dist(rng);
        s.strongest_freq[sig] = f[0];  // tone 0 has the largest amplitude
        for (int n = 0; n < N; ++n) {
            float v = 0.0f;
            for (int k = 0; k < MAX_TONES; ++k)
                v += amps[k] * std::sin(TWO_PI * f[k] * n / FS + ph[k]);
            v += noise_dist(rng);
            s.x[(size_t)sig * N + n] = v * window[n];
        }
    }
    return s;
}

// ---------------------------------------------------------------------------
// CPU reference: iterative radix-2 FFT (float) and peak detection
// ---------------------------------------------------------------------------
static void cpu_fft(std::vector<std::complex<float> > &a) {
    int n = (int)a.size();
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        float ang = -TWO_PI / len;
        std::complex<float> wlen(std::cos(ang), std::sin(ang));
        for (int i = 0; i < n; i += len) {
            std::complex<float> w(1.0f, 0.0f);
            for (int k = 0; k < len / 2; ++k) {
                std::complex<float> u = a[i + k];
                std::complex<float> v = a[i + k + len / 2] * w;
                a[i + k] = u + v;
                a[i + k + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
}

struct CpuResult {
    std::vector<int> peak_bin;
    std::vector<float> peak_mag;
    double ms = 0.0;
};

static CpuResult cpu_analyze(const SignalSet &s) {
    CpuResult r;
    r.peak_bin.assign(s.nsignals, 0);
    r.peak_mag.assign(s.nsignals, 0.0f);
    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<std::complex<float> > buf(N);
    for (int sig = 0; sig < s.nsignals; ++sig) {
        for (int n = 0; n < N; ++n) buf[n] = {s.x[(size_t)sig * N + n], 0.0f};
        cpu_fft(buf);
        int best = 1;
        float best_mag = std::abs(buf[1]);
        for (int b = 2; b < NBINS; ++b) {
            float m = std::abs(buf[b]);
            if (m > best_mag) { best_mag = m; best = b; }
        }
        r.peak_bin[sig] = best;
        r.peak_mag[sig] = best_mag;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    r.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return r;
}

// ---------------------------------------------------------------------------
// GPU: batched cuFFT + peak-frequency kernel
// ---------------------------------------------------------------------------
// GpuResult holds only plain host data, so it is defined for both builds.
// main() declares a GpuResult variable in the CPU-only build too, where it
// stays empty because the GPU code never runs.
struct GpuResult {
    std::vector<int> peak_bin;
    std::vector<float> peak_mag;
    std::vector<std::complex<float> > spec0;  // signal 0 spectrum (host copy)
    double fft_ms = 0.0;
    double kernel_ms = 0.0;
};

#ifdef __CUDACC__

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
    return false; } } while (0)
#define CUFFT_CHECK(x) do { cufftResult e = (x); if (e != CUFFT_SUCCESS) { \
    std::fprintf(stderr, "cuFFT error %d at %s:%d\n", (int)e, __FILE__, __LINE__); \
    return false; } } while (0)

// One block per signal. Each thread scans a strided subset of the bins
// (bin 0, the DC term, is skipped), then a shared-memory reduction picks
// the largest magnitude bin.
__global__ void peak_kernel(const cufftComplex *spec, int *peak_bin,
                            float *peak_mag, int nsignals) {
    int sig = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_mag[256];
    __shared__ int s_bin[256];
    float best_mag = -1.0f;
    int best_bin = 1;
    for (int b = 1 + tid; b < NBINS; b += blockDim.x) {
        cufftComplex c = spec[(size_t)sig * NBINS + b];
        float m = sqrtf(c.x * c.x + c.y * c.y);
        if (m > best_mag) { best_mag = m; best_bin = b; }
    }
    s_mag[tid] = best_mag;
    s_bin[tid] = best_bin;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_mag[tid + stride] > s_mag[tid]) {
                s_mag[tid] = s_mag[tid + stride];
                s_bin[tid] = s_bin[tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        peak_bin[sig] = s_bin[0];
        peak_mag[sig] = s_mag[0];
    }
}

static bool gpu_analyze(const SignalSet &s, GpuResult &r) {
    float *d_in = nullptr;
    cufftComplex *d_out = nullptr;
    int *d_bin = nullptr;
    float *d_mag = nullptr;
    cufftHandle plan = 0;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr;

    CUDA_CHECK(cudaMalloc(&d_in, sizeof(float) * (size_t)s.nsignals * N));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(cufftComplex) * (size_t)s.nsignals * NBINS));
    CUDA_CHECK(cudaMalloc(&d_bin, sizeof(int) * s.nsignals));
    CUDA_CHECK(cudaMalloc(&d_mag, sizeof(float) * s.nsignals));
    CUDA_CHECK(cudaMemcpy(d_in, s.x.data(), sizeof(float) * (size_t)s.nsignals * N,
                          cudaMemcpyHostToDevice));
    CUFFT_CHECK(cufftPlan1d(&plan, N, CUFFT_R2C, s.nsignals));
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventCreate(&ev2));

    // Warmup: one untimed FFT + kernel so one-time setup is not timed.
    CUFFT_CHECK(cufftExecR2C(plan, d_in, d_out));
    peak_kernel<<<s.nsignals, 256>>>(d_out, d_bin, d_mag, s.nsignals);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEventRecord(ev0);
    CUFFT_CHECK(cufftExecR2C(plan, d_in, d_out));
    cudaEventRecord(ev1);
    peak_kernel<<<s.nsignals, 256>>>(d_out, d_bin, d_mag, s.nsignals);
    CUDA_CHECK(cudaGetLastError());
    cudaEventRecord(ev2);
    CUDA_CHECK(cudaEventSynchronize(ev2));
    float fft_ms = 0.0f, kernel_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&fft_ms, ev0, ev1));
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, ev1, ev2));
    r.fft_ms = fft_ms;
    r.kernel_ms = kernel_ms;

    r.peak_bin.assign(s.nsignals, 0);
    r.peak_mag.assign(s.nsignals, 0.0f);
    r.spec0.assign(NBINS, {0.0f, 0.0f});
    CUDA_CHECK(cudaMemcpy(r.peak_bin.data(), d_bin, sizeof(int) * s.nsignals,
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r.peak_mag.data(), d_mag, sizeof(float) * s.nsignals,
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r.spec0.data(), d_out, sizeof(cufftComplex) * NBINS,
                          cudaMemcpyDeviceToHost));

    cufftDestroy(plan);
    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_bin);
    cudaFree(d_mag);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaEventDestroy(ev2);
    return true;
}

#endif  // __CUDACC__

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main(int argc, char **argv) {
    int nsignals = 200;
    unsigned long long seed = 42;
    bool verify = false, cpu_only = false;
    bool ns_set = false, seed_set = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--verify") == 0) verify = true;
        else if (std::strcmp(argv[i], "--cpu") == 0) cpu_only = true;
        else if (!ns_set) { nsignals = std::atoi(argv[i]); ns_set = true; }
        else if (!seed_set) { seed = std::strtoull(argv[i], nullptr, 10); seed_set = true; }
        else { std::fprintf(stderr, "Unknown argument: %s\n", argv[i]); return 1; }
    }
    if (nsignals <= 0) {
        std::fprintf(stderr, "num_signals must be positive\n");
        return 1;
    }

    std::printf("Batched cuFFT spectral analysis\n");
    std::printf("  Signals: %d x %d samples (%lld samples total), seed %llu\n",
                nsignals, N, (long long)nsignals * N, seed);
    std::printf("  Sample rate: %.0f Hz, bin width: %.4f Hz\n", FS, FS / N);

    SignalSet s = generate_signals(nsignals, seed);

    bool have_gpu = false;
    GpuResult gpu;
#ifdef __CUDACC__
    if (!cpu_only) {
        int dev = 0;
        cudaDeviceProp prop;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
            std::printf("CUDA device: %s\n", prop.name);
        if (!gpu_analyze(s, gpu)) {
            std::fprintf(stderr, "GPU analysis failed\n");
            return 1;
        }
        have_gpu = true;
    }
#else
    (void)cpu_only;
    std::printf("CPU-only build (no CUDA)\n");
#endif

    CpuResult cpu = cpu_analyze(s);

    double gpu_total = 0.0;
    if (have_gpu) {
#ifdef __CUDACC__
        gpu_total = gpu.fft_ms + gpu.kernel_ms;
        std::printf("[GPU] FFT %.2f ms + peak kernel %.2f ms = %.2f ms\n",
                    gpu.fft_ms, gpu.kernel_ms, gpu_total);
#endif
    }
    std::printf("[CPU] FFT + peak %.2f ms\n", cpu.ms);
    if (have_gpu && gpu_total > 0.0)
        std::printf("Speedup (CPU time / GPU time): %.1fx\n", cpu.ms / gpu_total);

    // First few signals, for a quick eyeball check.
    int shown = nsignals < 5 ? nsignals : 5;
    std::printf("First %d signals (true freq -> GPU peak / CPU peak):\n", shown);
    for (int i = 0; i < shown; ++i) {
        float f_gpu = have_gpu ? gpu.peak_bin[i] * FS / N : -1.0f;
        float f_cpu = cpu.peak_bin[i] * FS / N;
        if (have_gpu)
            std::printf("  signal %d: %.2f Hz -> %.2f Hz / %.2f Hz\n",
                        i, s.strongest_freq[i], f_gpu, f_cpu);
        else
            std::printf("  signal %d: %.2f Hz -> %.2f Hz (CPU only)\n",
                        i, s.strongest_freq[i], f_cpu);
    }

    // Verification: every detected peak must be within one bin of the
    // known loudest tone, and GPU and CPU peaks must agree within one bin.
    int peak_ok = 0, agree_ok = 0;
    for (int i = 0; i < nsignals; ++i) {
        float f_primary = have_gpu ? gpu.peak_bin[i] * FS / N
                                   : cpu.peak_bin[i] * FS / N;
        if (std::fabs(f_primary - s.strongest_freq[i]) <= FS / N) ++peak_ok;
        if (have_gpu && std::abs(gpu.peak_bin[i] - cpu.peak_bin[i]) <= 1) ++agree_ok;
    }
    std::printf("Peak detection accuracy: %d/%d within one bin of the true tone\n",
                peak_ok, nsignals);
    if (have_gpu)
        std::printf("GPU vs CPU peak agreement: %d/%d within one bin\n", agree_ok, nsignals);
    if (have_gpu) {
        float rel = std::fabs(gpu.peak_mag[0] - cpu.peak_mag[0]) / cpu.peak_mag[0];
        std::printf("Signal 0 peak magnitude: GPU %.2f vs CPU %.2f (rel. diff %.2e)\n",
                    gpu.peak_mag[0], cpu.peak_mag[0], rel);
    }

    // Write results files.
    fs::create_directories("results");
    FILE *csv = std::fopen("results/spectral_results.csv", "w");
    if (!csv) { std::fprintf(stderr, "Cannot write results/spectral_results.csv\n"); return 1; }
    std::fprintf(csv, "signal,true_freq_hz,peak_freq_gpu_hz,peak_freq_cpu_hz,peak_mag_gpu,error_hz\n");
    for (int i = 0; i < nsignals; ++i) {
        float f_gpu = have_gpu ? gpu.peak_bin[i] * FS / N : -1.0f;
        float f_cpu = cpu.peak_bin[i] * FS / N;
        float f_primary = have_gpu ? f_gpu : f_cpu;
        float err = std::fabs(f_primary - s.strongest_freq[i]);
        std::fprintf(csv, "%d,%.2f,%.2f,%.2f,%.2f,%.4f\n", i, s.strongest_freq[i],
                    f_gpu, f_cpu, have_gpu ? gpu.peak_mag[i] : 0.0f, err);
    }
    std::fclose(csv);

    FILE *sp = std::fopen("results/spectrum_signal0.csv", "w");
    if (!sp) { std::fprintf(stderr, "Cannot write results/spectrum_signal0.csv\n"); return 1; }
    std::fprintf(sp, "bin,freq_hz,magnitude\n");
    if (have_gpu) {
        for (int b = 0; b < NBINS; ++b)
            std::fprintf(sp, "%d,%.4f,%.4f\n", b, b * FS / N, std::abs(gpu.spec0[b]));
    } else {
        std::vector<std::complex<float> > buf(N);
        for (int n = 0; n < N; ++n) buf[n] = {s.x[n], 0.0f};
        cpu_fft(buf);
        for (int b = 0; b < NBINS; ++b)
            std::fprintf(sp, "%d,%.4f,%.4f\n", b, b * FS / N, std::abs(buf[b]));
    }
    std::fclose(sp);
    std::printf("Results written to results/spectral_results.csv and results/spectrum_signal0.csv\n");

    bool pass = (peak_ok == nsignals) && (!have_gpu || agree_ok == nsignals);
    if (verify) {
        std::printf("VERIFICATION: %s\n", pass ? "PASS" : "FAIL");
        return pass ? 0 : 1;
    }
    return 0;
}
