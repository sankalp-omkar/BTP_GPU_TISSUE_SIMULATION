#pragma once

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpu_mesh_snapshot
{
// Diagnostic transport only: both arrays originate in device memory. Never
// substitute the host topology. Blocking copies establish a completed snapshot.
template<class Coord>
void write(const void* positions, size_t nv, const int* connectivity, size_t nt,
           long frame, const char* stage)
{
    const char* prefix = std::getenv("SOFA_GPU_MESH_SNAPSHOT");
    if (!prefix || !*prefix) return;
    static_assert(sizeof(int) == 4, "Snapshot indices require 32-bit ints");
    if (!positions || !connectivity || !nv || !nt ||
        nv > std::numeric_limits<unsigned int>::max() || nv > SIZE_MAX / sizeof(Coord) ||
        nt > SIZE_MAX / (3 * sizeof(int)))
        throw std::runtime_error("GPU snapshot: invalid mesh dimensions or pointers");
    std::vector<Coord> p(nv);
    std::vector<int> t(nt * 3);
    auto check = [](cudaError_t e) {
        if (e != cudaSuccess) throw std::runtime_error(std::string("GPU snapshot: ") + cudaGetErrorString(e));
    };
    check(cudaMemcpy(p.data(), positions, nv * sizeof(Coord), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(t.data(), connectivity, t.size() * sizeof(int), cudaMemcpyDeviceToHost));
    for (const auto& v : p)
        for (int k = 0; k < 3; ++k)
            if (!std::isfinite(static_cast<double>(v[k]))) throw std::runtime_error("GPU snapshot: nonfinite position");
    for (int i : t)
        if (i < 0 || static_cast<size_t>(i) >= nv) throw std::runtime_error("GPU snapshot: index outside vertex buffer");
    const std::string path = std::string(prefix) + "-" + stage + "-" + std::to_string(frame) + ".json";
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("GPU snapshot: cannot open " + path);
    std::fprintf(f, "{\"schema\":1,\"source\":\"cuda-device-readback\",\"stage\":\"%s\",\"frame\":%ld,\"positions\":[", stage, frame);
    for (size_t i = 0; i < nv; ++i)
        std::fprintf(f, "%s%.17g,%.17g,%.17g", i ? "," : "", double(p[i][0]), double(p[i][1]), double(p[i][2]));
    std::fprintf(f, "],\"indices\":[");
    for (size_t i = 0; i < t.size(); ++i) std::fprintf(f, "%s%d", i ? "," : "", t[i]);
    std::fprintf(f, "]}\n");
    const bool failed = std::ferror(f) != 0;
    const int closed = std::fclose(f);
    if (failed || closed) throw std::runtime_error("GPU snapshot: write failed " + path);
}
}
