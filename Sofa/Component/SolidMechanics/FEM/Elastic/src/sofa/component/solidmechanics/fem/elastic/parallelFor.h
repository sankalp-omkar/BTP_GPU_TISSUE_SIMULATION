/******************************************************************************
*                 SOFA, Simulation Open-Framework Architecture                *
*                   [SofaCUDA patch] parallel-for helper                      *
*******************************************************************************
* Minimal data-parallel for-loop over the index range [from, to), used by the
* FEM reinit/reinitFrom per-triangle loops on the GPU tearing engine's commit
* path (the split/incremental reinit of the per-triangle tables).
*
* CONTRACT (why the result is bit-identical to the serial loop): body(i) must
* write ONLY iteration-local state - per-index entries of containers that are
* pre-sized BEFORE the parallel region and never resized inside it - and read
* only shared immutable data. Each entry is then computed by the identical
* expression sequence as in the serial loop (independent indices, no
* accumulation), so the parallel schedule cannot change a single bit.
*
* The range is split into contiguous chunks: chunk 0 runs on the calling
* thread, the rest on std::threads. Falls back to the serial loop when
* SOFA_CUDA_FEM_PARALLEL=0 (kill-switch), hardware_concurrency < 2, or the
* range is below the grain (threading overhead dominates there).
******************************************************************************/
#pragma once
#include <algorithm>
#include <cstdlib>
#include <functional>
#include <thread>
#include <vector>

namespace sofa::component::solidmechanics::fem::elastic
{

inline void parallelForRange(std::size_t from, std::size_t to,
                             const std::function<void(std::size_t, std::size_t)>& body,
                             std::size_t grain = 8192)
{
    static const bool s_disabled =
        []()
        {
            const char* e = std::getenv("SOFA_CUDA_FEM_PARALLEL");
            return e && e[0] == '0';
        }();
    const std::size_t n = (to > from) ? (to - from) : 0;
    const unsigned int hw = s_disabled ? 1u : std::thread::hardware_concurrency();
    if (hw < 2u || n < grain)
    {
        if (n > 0)
            body(from, to);
        return;
    }
    const unsigned int nThreads = std::min<unsigned int>(hw, 8u);
    const std::size_t chunk = (n + nThreads - 1) / nThreads;
    std::vector<std::thread> threads;
    threads.reserve(nThreads);
    for (unsigned int t = 1; t < nThreads; ++t)
    {
        const std::size_t b = from + t * chunk;
        if (b >= to)
            break;
        const std::size_t e = std::min(to, b + chunk);
        threads.emplace_back([&body, b, e]() { body(b, e); });
    }
    body(from, std::min(to, from + chunk));
    for (auto& th : threads)
        th.join();
}

} // namespace sofa::component::solidmechanics::fem::elastic
