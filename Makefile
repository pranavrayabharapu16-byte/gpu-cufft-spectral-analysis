# Build the batched cuFFT spectral analysis program.
#
# GPU build (needs the CUDA Toolkit):  make
# CPU-only build (plain g++):          make cpu

.RECIPEPREFIX = >

NVCC ?= nvcc
CXX ?= g++

# CUDA 13 dropped support for Volta (sm_70); build for sm_75 and newer only.
NVCCFLAGS = -O3 -std=c++17 \
    -gencode arch=compute_75,code=sm_75 \
    -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 \
    -gencode arch=compute_89,code=sm_89
CXXFLAGS = -O3 -std=c++17
LIBS = -lcufft -lm

TARGET = spectral_analysis
CPU_TARGET = spectral_analysis_cpu

all: $(TARGET)

$(TARGET): src/spectral_analysis.cu
> $(NVCC) $(NVCCFLAGS) src/spectral_analysis.cu -o $(TARGET) $(LIBS)

cpu: $(CPU_TARGET)

$(CPU_TARGET): src/spectral_analysis.cu
> $(CXX) -x c++ $(CXXFLAGS) src/spectral_analysis.cu -o $(CPU_TARGET) -lm

run: $(TARGET)
> ./$(TARGET) 200 42 --verify

verify: run

clean:
> rm -f $(TARGET) $(CPU_TARGET)

.PHONY: all cpu run verify clean
