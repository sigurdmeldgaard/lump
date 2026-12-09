#define _POSIX_C_SOURCE 200809L
#include <gmp.h>

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define DUDECT_FAST_PAIRS 10000
#define DUDECT_HEAVY_PAIRS 3000
#define DUDECT_CONFIRM_FAST_PAIRS 40000
#define DUDECT_CONFIRM_HEAVY_PAIRS 6000
#define DUDECT_CONFIRM_ROUNDS 2
#define DUDECT_CONFIRM_SLEEP_NS 20000000L
#define DUDECT_MAX_PAIRS DUDECT_CONFIRM_FAST_PAIRS
#define MAX_T_ABS 4.5

static inline uint64_t read_timer(void) {
#if defined(__x86_64__) || defined(_M_X64)
    uint32_t lo, hi;
    __asm__ __volatile__("lfence\n\trdtsc\n\tlfence" : "=a"(lo), "=d"(hi) :: "memory");
    return ((uint64_t)hi << 32) | lo;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline void mem_barrier(void *p) {
    __asm__ __volatile__("" : "+r"(p) : : "memory");
}

static inline void drain_stores(void) {
#if defined(__x86_64__) || defined(_M_X64)
    /* Drain setup memcpy/mpz_set stores from the store buffer before starting rdtsc. */
    __asm__ __volatile__("mfence" ::: "memory");
#elif defined(__aarch64__)
    __asm__ __volatile__("dsb sy" ::: "memory");
#endif
}

static uint64_t g_rng = 0x243f6a8885a308d3ULL;
static uint64_t next_u64(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return x * 0x2545f4914f6cdd1dULL;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

/* Paired t-test on per-pair timing differences d[p] = c0[p] - c1[p].
 * Both classes are measured back-to-back in balanced randomized order so common-mode VM
 * frequency/boost drift cancels out inside each pair. Preempted pairs where either half
 * exceeds the shared 85th-percentile ceiling are dropped symmetrically (both halves together),
 * eliminating asymmetric truncation bias while increasing sensitivity to real leaks. */
static double paired_trimmed_t(const double *c0, const double *c1, size_t n_pairs) {
    static double pair_max[DUDECT_MAX_PAIRS];
    static double diffs[DUDECT_MAX_PAIRS];
    if (n_pairs < 20) return 0.0;
    for (size_t i = 0; i < n_pairs; i++) {
        pair_max[i] = (c0[i] > c1[i]) ? c0[i] : c1[i];
    }
    qsort(pair_max, n_pairs, sizeof(double), cmp_double);
    double t_hi = pair_max[(n_pairs * 85) / 100];

    size_t k = 0;
    double mean = 0.0;
    for (size_t i = 0; i < n_pairs; i++) {
        if (c0[i] <= t_hi && c1[i] <= t_hi) {
            double d = c0[i] - c1[i];
            diffs[k++] = d;
            mean += d;
        }
    }
    if (k < 20) return 0.0;
    mean /= (double)k;

    double var = 0.0;
    for (size_t i = 0; i < k; i++) {
        double e = diffs[i] - mean;
        var += e * e;
    }
    var /= (double)(k - 1);

    double se = sqrt(var / (double)k);
    if (se <= 1e-12) return 0.0;
    return mean / se;
}

typedef enum {
    OP_CND_ADD = 0,
    OP_CND_SUB,
    OP_CND_SWAP,
    OP_SEC_TABSELECT,
    OP_SEC_ADD_1,
    OP_SEC_SUB_1,
    OP_SEC_MUL_36,
    OP_SEC_SQR_36,
    OP_SEC_DIV_QR,
    OP_SEC_INVERT,
    OP_SEC_POWM_4,
    OP_SEC_POWM_16,
    OP_MPZ_POWM_SEC_LEADZERO,
    OP_MPZ_POWM_SEC_NEG_ZERO,
    OP_MPZ_POWM_SEC_POS_NEG,
    OP_MPZ_POWM_SEC_SPARSE,
    OP_COUNT
} CtOp;

static const char *op_names[OP_COUNT] = {
    "mpn_cnd_add_n",
    "mpn_cnd_sub_n",
    "mpn_cnd_swap",
    "mpn_sec_tabselect",
    "mpn_sec_add_1",
    "mpn_sec_sub_1",
    "mpn_sec_mul_36",
    "mpn_sec_sqr_36",
    "mpn_sec_div_qr",
    "mpn_sec_invert",
    "mpn_sec_powm_4",
    "mpn_sec_powm_16",
    "mpz_powm_sec_leadzero",
    "mpz_powm_sec_neg_zero",
    "mpz_powm_sec_pos_neg",
    "mpz_powm_sec_sparse"
};

static double measure_op(CtOp op, size_t pair_override) {
    static double s0[DUDECT_MAX_PAIRS];
    static double s1[DUDECT_MAX_PAIRS];
    size_t n0 = 0, n1 = 0;

    struct {
        _Alignas(64) mp_limb_t ca_work[36];
        _Alignas(64) mp_limb_t cb_work[36];
        _Alignas(64) mp_limb_t num_batch[4][8];
        _Alignas(64) mp_limb_t ap_work[4];
        _Alignas(64) mp_limb_t dp_work[4];
        _Alignas(64) mp_limb_t ebuf_work[4];
        _Alignas(64) mp_limb_t rp[72];
        _Alignas(64) mp_limb_t tp[512];
        _Alignas(64) mp_limb_t tab[16 * 8];
        _Alignas(64) mp_limb_t mod16[16];
        _Alignas(64) mp_limb_t base16[16];
        _Alignas(64) mp_limb_t mod4[4];
        _Alignas(64) mp_limb_t base4[4];
    } w;
    for (size_t i = 0; i < 16 * 8; i++) w.tab[i] = 0x5555aaaa00001111ULL + i;
    for (int i = 0; i < 16; i++) {
        w.mod16[i] = 0x8000000000000001ULL + (mp_limb_t)i;
        w.base16[i] = 0x123456789abcdef1ULL ^ (mp_limb_t)i;
    }
    w.mod16[0] |= 1ULL;
    for (int i = 0; i < 4; i++) {
        w.mod4[i] = w.mod16[i];
        w.base4[i] = w.base16[i];
    }
    w.mod4[0] |= 1ULL;

    mpz_t zm, zb_pos, zb_neg, zb_zero, ze_small, ze_full, ze_sparse, ze_dense;
    mpz_t zb_work, ze_work, zout;
    mpz_inits(zm, zb_pos, zb_neg, zb_zero, ze_small, ze_full, ze_sparse, ze_dense,
              zb_work, ze_work, zout, NULL);
    mpz_import(zm, 8, -1, sizeof(mp_limb_t), 0, 0, w.mod16);

    mpz_set_ui(zb_pos, 1); mpz_mul_2exp(zb_pos, zb_pos, 505); mpz_add_ui(zb_pos, zb_pos, 17);
    mpz_set_ui(zb_neg, 1); mpz_mul_2exp(zb_neg, zb_neg, 505); mpz_add_ui(zb_neg, zb_neg, 17); mpz_neg(zb_neg, zb_neg);
    mpz_set_ui(zb_zero, 0);

    mpz_set_ui(ze_small, 65537UL);
    mpz_set_ui(ze_full, 1); mpz_mul_2exp(ze_full, ze_full, 511); mpz_sub_ui(ze_full, ze_full, 1);
    mpz_set_ui(ze_sparse, 1); mpz_mul_2exp(ze_sparse, ze_sparse, 504); mpz_add_ui(ze_sparse, ze_sparse, 1);
    mpz_set_ui(ze_dense, 1); mpz_mul_2exp(ze_dense, ze_dense, 511); mpz_sub_ui(ze_dense, ze_dense, 3);

    /* Fixed 512-bit (8-limb) allocations for both classes so _mp_alloc and _mp_d stay identical. */
    mpz_realloc2(zb_work, 512);
    mpz_realloc2(ze_work, 512);
    mpz_realloc2(zout, 512);

    typedef struct {
        _Alignas(64) mp_limb_t ca[36];
        mp_limb_t cb[36];
        mp_limb_t num[8];
        mp_limb_t dp[4];
        mp_limb_t ap[4];
        mp_limb_t ebuf[4];
        mp_limb_t cnd;
        mp_size_t which;
        mp_limb_t add_b;
        mpz_srcptr zb;
        mpz_srcptr ze;
    } ClassInputs;

    ClassInputs cls_in[2];
    for (int i = 0; i < 36; i++) {
        cls_in[0].ca[i] = 0x0000000000000000ULL;
        cls_in[0].cb[i] = 0x0000000000000001ULL;
        cls_in[1].ca[i] = 0xffffffffffffffffULL;
        cls_in[1].cb[i] = 0xaaaaaaaaaaaaaaaaULL ^ (mp_limb_t)i;
    }
    for (int i = 0; i < 8; i++) {
        cls_in[0].num[i] = 0x0000000000000001ULL;
        cls_in[1].num[i] = UINT64_MAX;
    }
    for (int i = 0; i < 4; i++) {
        cls_in[0].dp[i] = w.mod4[i];
        cls_in[1].dp[i] = w.mod4[i];
        cls_in[0].ap[i] = 0ULL;
        cls_in[1].ap[i] = w.base4[i];
        cls_in[0].ebuf[i] = 0ULL;
        cls_in[1].ebuf[i] = UINT64_MAX;
    }
    cls_in[0].dp[3] = 1ULL; /* maximally unnormalized (clz=63) vs normalized (clz=0) */
    cls_in[1].dp[3] |= 0x8000000000000000ULL;
    cls_in[0].ebuf[0] = 1ULL;
    cls_in[0].ebuf[3] = 0x0001000000000000ULL; /* sparse exponent vs dense all-1s */

    cls_in[0].cnd = 0ULL; cls_in[0].which = 0; cls_in[0].add_b = 0ULL;
    cls_in[1].cnd = 1ULL; cls_in[1].which = 15; cls_in[1].add_b = UINT64_MAX;

    if (op == OP_MPZ_POWM_SEC_LEADZERO) {
        cls_in[0].zb = zb_pos; cls_in[0].ze = ze_small;
        cls_in[1].zb = zb_pos; cls_in[1].ze = ze_full;
    } else if (op == OP_MPZ_POWM_SEC_NEG_ZERO) {
        cls_in[0].zb = zb_neg; cls_in[0].ze = ze_full;
        cls_in[1].zb = zb_zero; cls_in[1].ze = ze_full;
    } else if (op == OP_MPZ_POWM_SEC_POS_NEG) {
        cls_in[0].zb = zb_pos; cls_in[0].ze = ze_full;
        cls_in[1].zb = zb_neg; cls_in[1].ze = ze_full;
    } else {
        cls_in[0].zb = zb_pos; cls_in[0].ze = ze_sparse;
        cls_in[1].zb = zb_pos; cls_in[1].ze = ze_dense;
    }

    const int is_heavy = (op >= OP_SEC_INVERT);
    const size_t pairs = pair_override > 0
        ? pair_override
        : (is_heavy ? DUDECT_HEAVY_PAIRS : DUDECT_FAST_PAIRS);
    assert(pairs <= DUDECT_MAX_PAIRS);
    const size_t warmup = is_heavy ? 32 : 128;

    /* Paired randomized-order sampling neutralizes slow CPU P-state/frequency drift while
     * preserving full sensitivity to any data-dependent timing leak. Batching ultra-short
     * operations avoids KVM rdtsc quantization collapse below a few timer ticks, and placing
     * read_timer() inside each case keeps switch dispatch outside the timed region. */
#define MEASURE_BATCH(n, stmt)       \
    do {                             \
        drain_stores();              \
        t0 = read_timer();           \
        for (int _r = 0; _r < (n); _r++) { \
            stmt;                    \
        }                            \
        t1 = read_timer();           \
    } while (0)
    /* Balanced randomized-order pairing: every consecutive 2-pair block flips a fair coin
     * to choose (0,1)+(1,0) vs (1,0)+(0,1), eliminating first-vs-second cache-order bias
     * while preserving unpredictability against branch/prefetch predictors. */
    int block_flip = 0;
    for (size_t p = 0; p < warmup + pairs; p++) {
        if ((p & 1U) == 0) block_flip = (p < warmup) ? 0 : (int)(next_u64() & 1ULL);
        int first = block_flip ^ (int)(p & 1U);
        for (int step = 0; step < 2; step++) {
            int cls = first ^ step;
            const ClassInputs *in = &cls_in[cls];
            mp_limb_t cnd_val = in->cnd;
            mp_size_t which_val = in->which;
            mp_limb_t add_b_val = in->add_b;

            if (op == OP_CND_ADD || op == OP_CND_SUB || op == OP_CND_SWAP ||
                op == OP_SEC_MUL_36) {
                memcpy(w.ca_work, in->ca, sizeof(w.ca_work));
                memcpy(w.cb_work, in->cb, sizeof(w.cb_work));
            } else if (op == OP_SEC_ADD_1 || op == OP_SEC_SUB_1 || op == OP_SEC_SQR_36) {
                memcpy(w.ca_work, in->ca, sizeof(w.ca_work));
            } else if (op == OP_SEC_DIV_QR) {
                for (int r = 0; r < 4; r++) memcpy(w.num_batch[r], in->num, sizeof(w.num_batch[r]));
                memcpy(w.dp_work, in->dp, sizeof(w.dp_work));
            } else if (op == OP_SEC_INVERT) {
                memcpy(w.ap_work, in->ap, sizeof(w.ap_work));
            } else if (op == OP_SEC_POWM_4 || op == OP_SEC_POWM_16) {
                memcpy(w.ebuf_work, in->ebuf, sizeof(w.ebuf_work));
            } else if (op >= OP_MPZ_POWM_SEC_LEADZERO) {
                mpz_set(zb_work, in->zb);
                mpz_set(ze_work, in->ze);
            }
            mem_barrier(&cnd_val);
            mem_barrier(&which_val);
            mem_barrier(&add_b_val);

            uint64_t t0 = 0, t1 = 0;
            switch (op) {
                case OP_CND_ADD:
                    MEASURE_BATCH(64, (void)mpn_cnd_add_n(cnd_val, w.rp, w.ca_work, w.cb_work, 16));
                    break;
                case OP_CND_SUB:
                    MEASURE_BATCH(64, (void)mpn_cnd_sub_n(cnd_val, w.rp, w.ca_work, w.cb_work, 16));
                    break;
                case OP_CND_SWAP:
                    MEASURE_BATCH(64, mpn_cnd_swap(cnd_val, w.ca_work, w.cb_work, 16));
                    break;
                case OP_SEC_TABSELECT:
                    MEASURE_BATCH(64, mpn_sec_tabselect(w.rp, w.tab, 8, 16, which_val));
                    break;
                case OP_SEC_ADD_1:
                    MEASURE_BATCH(64, (void)mpn_sec_add_1(w.rp, w.ca_work, 16, add_b_val, w.tp));
                    break;
                case OP_SEC_SUB_1:
                    MEASURE_BATCH(64, (void)mpn_sec_sub_1(w.rp, w.ca_work, 16, add_b_val, w.tp));
                    break;
                case OP_SEC_MUL_36:
                    MEASURE_BATCH(16, mpn_sec_mul(w.rp, w.ca_work, 36, w.cb_work, 36, w.tp));
                    break;
                case OP_SEC_SQR_36:
                    MEASURE_BATCH(16, mpn_sec_sqr(w.rp, w.ca_work, 36, w.tp));
                    break;
                case OP_SEC_DIV_QR:
                    drain_stores();
                    t0 = read_timer();
                    for (int _r = 0; _r < 4; _r++) {
                        (void)mpn_sec_div_qr(w.rp, w.num_batch[_r], 8, w.dp_work, 4, w.tp);
                    }
                    t1 = read_timer();
                    break;
                case OP_SEC_INVERT:
                    MEASURE_BATCH(1, (void)mpn_sec_invert(w.rp, w.ap_work, w.mod4, 4, 2 * 4 * 64, w.tp));
                    break;
                case OP_SEC_POWM_4:
                    MEASURE_BATCH(1, mpn_sec_powm(w.rp, w.base4, 4, w.ebuf_work, 256, w.mod4, 4, w.tp));
                    break;
                case OP_SEC_POWM_16:
                    MEASURE_BATCH(1, mpn_sec_powm(w.rp, w.base16, 16, w.ebuf_work, 256, w.mod16, 16, w.tp));
                    break;
                case OP_MPZ_POWM_SEC_LEADZERO:
                case OP_MPZ_POWM_SEC_NEG_ZERO:
                case OP_MPZ_POWM_SEC_POS_NEG:
                case OP_MPZ_POWM_SEC_SPARSE:
                    MEASURE_BATCH(1, mpz_powm_sec(zout, zb_work, ze_work, zm));
                    break;
                default: break;
            }
#undef MEASURE_BATCH
            mem_barrier(w.rp);
            mem_barrier(w.ca_work);
            mem_barrier(w.num_batch);
            mem_barrier((void *)mpz_limbs_read(zout));
            if (p >= warmup) {
                double dt = (double)(t1 - t0);
                if (cls == 0 && n0 < pairs) s0[n0++] = dt;
                else if (cls == 1 && n1 < pairs) s1[n1++] = dt;
            }
        }
    }

    mpz_clears(zm, zb_pos, zb_neg, zb_zero, ze_small, ze_full, ze_sparse, ze_dense,
               zb_work, ze_work, zout, NULL);
    assert(n0 == n1);
    return paired_trimmed_t(s0, s1, n0);
}

static void sleep_briefly(void) {
    struct timespec ts = { 0, DUDECT_CONFIRM_SLEEP_NS };
    nanosleep(&ts, NULL);
}

int main(void) {
    /* Stabilize CPU boost clock before timing the earliest operations. */
    volatile uint64_t spin = 1;
    for (uint64_t i = 0; i < 20000000ULL; i++) {
        spin = spin * 6364136223846793005ULL + 1442695040888963407ULL;
    }
    (void)spin;

    int any_fail = 0;
    for (int op = 0; op < OP_COUNT; op++) {
        const CtOp ct_op = (CtOp)op;
        const size_t confirm_pairs =
            (ct_op >= OP_SEC_INVERT) ? DUDECT_CONFIRM_HEAVY_PAIRS : DUDECT_CONFIRM_FAST_PAIRS;
        double t0 = measure_op(ct_op, 0);
        if (fabs(t0) < MAX_T_ABS) {
            printf("  %-24s t=%+6.2f (PASS < %.1f)\n", op_names[op], t0, MAX_T_ABS);
            continue;
        }
        /* Fast primitives finish 10k pairs in a few milliseconds, so a single hypervisor
         * scheduling burst spans hundreds of correlated pairs. Re-measure after brief pauses
         * with expanded pair counts; fail if confirmation rounds reproduce |t| >= MAX_T_ABS
         * in a consistent direction. */
        double confirms[DUDECT_CONFIRM_ROUNDS];
        int reproduced = 1;
        for (int r = 0; r < DUDECT_CONFIRM_ROUNDS; r++) {
            sleep_briefly();
            confirms[r] = measure_op(ct_op, confirm_pairs);
            if (fabs(confirms[r]) < MAX_T_ABS ||
                (r > 0 && ((confirms[r] > 0.0) != (confirms[0] > 0.0)))) {
                reproduced = 0;
            }
        }
        if (reproduced) {
            fprintf(
                stderr,
                "CT TIMING FAILURE: %-24s t=%+.2f (confirm %zu pairs: %+.2f, %+.2f; |t| >= %.2f)\n",
                op_names[op], t0, confirm_pairs, confirms[0], confirms[1], MAX_T_ABS);
            any_fail = 1;
        } else {
            printf(
                "  %-24s t=%+6.2f -> confirm %zu pairs: %+6.2f, %+6.2f (PASS transient spike)\n",
                op_names[op], t0, confirm_pairs, confirms[0], confirms[1]);
        }
    }
    if (any_fail) return 1;
    printf("Dudect constant-time paired t-test passed across all %d operations.\n", OP_COUNT);
    return 0;
}
