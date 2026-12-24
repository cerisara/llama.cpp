// cppladder_ladder.h -- native C++ test-time ladder for the patched llama.cpp.
//
// The python LadderHandler round-trips every token through shared memory +
// 2 semaphores + a Python thread: ~280 ms/token (2 blocking handoffs per token
// plus interpreter overhead). This header reimplements the EXACT same forward
// (the dense training-time function: gate = raw cosine, no relu/threshold) in
// C++, inside the ggml eval callback: no shared memory, no semaphores, no
// python. Per token it is 2 host<->device row copies + ~25 M MACs (~1-3 ms).
//
// Weights come from cppladder_export.py (raw little-endian f32):
//   int32 magic 'LADR', dhid, din, hdim, has_bias
//   float keys[dhid*din]   (row-normalized key directions)
//   float vals[hdim*dhid]  (value matrix)
//   float vals_bias[hdim]  (only when has_bias)
// Hot-reload: the weights file is re-.stat()'ed at every apply(); when mtime
// changed it is reloaded (used by GRPO: the policy updates between rollouts).
//
// Usage (see cppladder_README.md): the server installs this when the env var
// LADDER_CPP points at the exported .bin; layers2save still names the two
// nodes (first = l_out-19, second = result_norm); only the LAST-token row of
// each is touched, exactly like the python handler.

#ifndef CPPLADDER_LADDER_H
#define CPPLADDER_LADDER_H

// TEMPORARY diagnostics (per-apply + per-callback timing logs); comment out to silence
#define CPPLADDER_TIMING 1

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <ctime>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <chrono>

#ifdef _OPENMP
#include <omp.h>
#endif

#define CPPLADDER_MAGIC 0x4C414452  // 'LADR' little-endian

struct LadderCpp {
    int dhid = 0, din = 0, hdim = 0, has_bias = 0;
    std::vector<float> keys;    // (dhid, din) row-normalized directions
    std::vector<float> vals;    // (hdim, dhid)
    std::vector<float> vals_b;  // (hdim) or empty
    std::vector<float> prev;    // last-token row of the first node
    std::vector<float> xn, simv, biasv;
    std::string path;
    time_t mtime = 0;
    long n = 0;
    bool warned = false;

    bool load(const char * p) {
        FILE * f = fopen(p, "rb");
        if (!f) { fprintf(stderr, "cppladder: cannot open %s\n", p); return false; }
        int magic, d1, d2, d3, hb;
        if (fread(&magic, 4, 1, f) != 1 || magic != CPPLADDER_MAGIC) {
            fclose(f); fprintf(stderr, "cppladder: bad magic in %s\n", p); return false;
        }
        if (fread(&d1, 4, 1, f) != 1 || fread(&d2, 4, 1, f) != 1 ||
            fread(&d3, 4, 1, f) != 1 || fread(&hb, 4, 1, f) != 1) {
            fclose(f); fprintf(stderr, "cppladder: truncated header in %s\n", p); return false;
        }
        dhid = d1; din = d2; hdim = d3; has_bias = hb;
        keys.resize((size_t)dhid * din);
        vals.resize((size_t)hdim * dhid);
        vals_b.resize(hb ? (size_t)hdim : 0);
        bool ok = fread(keys.data(), 4, keys.size(), f) == keys.size()
               && fread(vals.data(), 4, vals.size(), f) == vals.size()
               && (vals_b.empty() || fread(vals_b.data(), 4, vals_b.size(), f) == vals_b.size());
        fclose(f);
        if (!ok) { fprintf(stderr, "cppladder: truncated weights in %s\n", p); return false; }
        path = p;
        struct stat st;
        mtime = (stat(p, &st) == 0) ? st.st_mtime : 0;
        xn.resize(din); simv.resize(dhid); biasv.resize(hdim);
        if ((int)prev.size() != hdim) prev.clear();
        fprintf(stderr, "cppladder: loaded %s (dhid=%d din=%d hdim=%d bias=%d)\n",
                p, dhid, din, hdim, has_bias);
        return true;
    }

    void maybe_reload() {
        if (path.empty()) return;
        struct stat st;
        if (stat(path.c_str(), &st) != 0) return;
        if (st.st_mtime != mtime) {
            fprintf(stderr, "cppladder: hot-reloading %s\n", path.c_str());
            load(path.c_str());
        }
    }

    // called at the first node (l_out-19): stash the last-token row
    void store_prev(const float * row, int nrow) {
        prev.assign(row, row + nrow);
    }

    // called at the second node (result_norm): last += vals(keys . xn(prev,last))
    // exactly the dense training-time MLP forward of train.py / train_math.py
    void apply(float * last, int nrow) {
        maybe_reload();
#ifdef CPPLADDER_TIMING
        auto tc0 = std::chrono::steady_clock::now();
#endif
        if (din != 2 * nrow || hdim != nrow) {
            if (!warned) {
                fprintf(stderr, "cppladder: shape mismatch (din=%d hdim=%d ne0=%d) - ladder disabled\n",
                        din, hdim, nrow);
                warned = true;
            }
            return;
        }
        if ((int)prev.size() != nrow) return;  // no first-node row captured yet
        // xn = concat(prev, last) / ||concat||
        float norm2 = 0.f;
        for (int i = 0; i < nrow; i++) norm2 += prev[i] * prev[i];
        for (int i = 0; i < nrow; i++) norm2 += last[i] * last[i];
        float inv = 1.f / sqrtf(norm2);
        for (int i = 0; i < nrow; i++) xn[i] = prev[i] * inv;
        for (int i = 0; i < nrow; i++) xn[nrow + i] = last[i] * inv;
#ifdef CPPLADDER_TIMING
        auto tc1 = std::chrono::steady_clock::now();
#endif
        // sim = keys @ xn   (gate = raw cosine: NO relu, NO threshold)
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int k = 0; k < dhid; k++) {
            const float * kw = &keys[(size_t)k * din];
            float s = 0.f;
            for (int i = 0; i < din; i++) s += kw[i] * xn[i];
            simv[k] = s;
        }
#ifdef CPPLADDER_TIMING
        auto tc2 = std::chrono::steady_clock::now();
#endif
        // bias = vals @ sim (+ vals_b)
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int r = 0; r < hdim; r++) {
            const float * vw = &vals[(size_t)r * dhid];
            float b = 0.f;
            for (int k = 0; k < dhid; k++) b += vw[k] * simv[k];
            biasv[r] = b;
        }
        float bn = 0.f, on = 0.f;
        for (int i = 0; i < hdim; i++) {
            float b = biasv[i] + (has_bias ? vals_b[i] : 0.f);
            last[i] += b;
            bn += b * b;
        }
        for (int i = 0; i < nrow; i++) on += last[i] * last[i];
        n++;
        if (n == 1 || n % 200 == 0) {
#ifdef CPPLADDER_TIMING
            auto tc3 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double,std::milli>(tc3-tc0).count();
            double ms_sim = std::chrono::duration<double,std::milli>(tc2-tc1).count();
            double ms_bias = std::chrono::duration<double,std::milli>(tc3-tc2).count();
            fprintf(stderr, "cppladder: applied n=%ld bias_norm=%.4f orig_norm=%.4f "
                    "total=%.2fms sim=%.2fms bias=%.2fms omp=%d threads=%d\n",
                    n, sqrtf(bn), sqrtf(on), ms, ms_sim, ms_bias,
#ifdef _OPENMP
                    1, omp_get_max_threads()
#else
                    0, 0
#endif
            );
#else
            fprintf(stderr, "cppladder: applied n=%ld bias_norm=%.4f orig_norm=%.4f\n",
                    n, sqrtf(bn), sqrtf(on));
#endif
        }
    }
};

#endif // CPPLADDER_LADDER_H
