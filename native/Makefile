# Binaries go to $(OUT) (default: here). Cluster jobs build into a directory of their own, so that two jobs on one
# worktree never overwrite each other's binaries (n4ne is built with -march=native for the node it runs on):
#   make -C native OUT=$N4NE_BIN_DIR cpu gpu        (and export N4NE_BIN_DIR, read by src/n4ne/native.py)
CXX ?= g++
CXXFLAGS ?= -O3 -march=native -std=c++17 -fopenmp -Wall -Wno-sign-compare
OUT ?= .

# CUDA 12.4, A100 (sm_80) and H100/H200 (sm_90)
NVCC ?= nvcc
NVFLAGS ?= -O3 -std=c++17 -ccbin g++ -Xcompiler -fopenmp,-O3 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_90,code=sm_90 -lineinfo

.PHONY: cpu gpu clean
cpu: $(OUT)/n4ne $(OUT)/llmat $(OUT)/libn4ne.so
gpu: $(OUT)/n4ne_gpu

$(OUT)/n4ne: n4ne.cpp bcfw.hpp bcfw_body.hpp ff.hpp lhs4.hpp grouped.hpp
	mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS) -o $@ n4ne.cpp

$(OUT)/llmat: llmat.cpp
	mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS) -o $@ llmat.cpp

$(OUT)/libn4ne.so: lib.cpp grad.cpp oneloop.hpp oneloop_body.hpp bcfw.hpp bcfw_body.hpp ff.hpp llmat.cpp
	mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS) -DLLMAT_LIB -Wno-unused-function -shared -fPIC -o $@ lib.cpp llmat.cpp grad.cpp

$(OUT)/n4ne_gpu: n4ne_gpu.cu grouped.hpp lhs4.hpp
	mkdir -p $(OUT)
	$(NVCC) $(NVFLAGS) -o $@ n4ne_gpu.cu -lgomp

clean:
	rm -f $(OUT)/n4ne $(OUT)/n4ne_gpu $(OUT)/llmat $(OUT)/libn4ne.so
