/*
 * ICMBrahzzer preflop engine.
 *
 *  - 7-card hand evaluator
 *  - 169x169 all-in equity table generator (Monte Carlo, run once offline)
 *  - exact and Monte Carlo ICM helpers
 *  - vectorised Discounted CFR over the 169 starting-hand classes for any
 *    preflop betting tree (2-9 players), with exact card removal against the
 *    hero's hand, exact heads-up showdowns, Monte Carlo multiway showdowns,
 *    an equity-realisation postflop model and node locking.
 *
 * Plain C99 that builds with gcc, clang and MSVC; loaded from Python with
 * ctypes.  Card = rank * 4 + suit, rank 0 = deuce ... 12 = ace.
 * Hand class id = row * 13 + col on the usual 13x13 grid (row/col 0 = ace):
 * row == col pair, row < col suited, row > col offsuit.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_MSC_VER) && !defined(__cplusplus)
#define inline __inline
#pragma warning(disable : 4090 4244 4267 4305)
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define EXPORT __declspec(dllexport)
#else
#include <pthread.h>
#define EXPORT __attribute__((visibility("default")))
#endif

#define NCLS 169
#define NCOMBO 1326
#define MAXP 9
#define MAXA 12
#define MAXDEPTH 64
#define MAXTHREADS 64
#define MAXK 7

/* ------------------------------------------------------------------ RNG */
typedef struct { uint64_t s; } rng_t;
static inline uint64_t rng_next(rng_t *r) {
    uint64_t z = (r->s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline uint32_t rng_below(rng_t *r, uint32_t n) { return (uint32_t)((rng_next(r) >> 32) * (uint64_t)n >> 32); }
static inline double rng_unit(rng_t *r) { return (rng_next(r) >> 11) * (1.0 / 9007199254740992.0); }

/* ------------------------------------------------------------ evaluator */
static uint8_t popc13[8192];
static uint8_t straight_top[8192]; /* top rank + 1 of best straight, 0 if none */
static int eval_ready = 0;

static void eval_init(void) {
    if (eval_ready) return;
    for (int m = 0; m < 8192; m++) {
        int c = 0;
        for (int b = 0; b < 13; b++) c += (m >> b) & 1;
        popc13[m] = (uint8_t)c;
        int st = 0;
        for (int top = 12; top >= 4; top--) {
            if (((m >> (top - 4)) & 0x1F) == 0x1F) { st = top + 1; break; }
        }
        if (!st && (m & 0x100F) == 0x100F) st = 4; /* wheel: five high */
        straight_top[m] = (uint8_t)st;
    }
    eval_ready = 1;
}

static inline uint32_t topn(uint32_t mask, int n) {
    uint32_t v = 0;
    for (int r = 12; r >= 0 && n > 0; r--)
        if (mask & (1u << r)) { v = (v << 4) | (uint32_t)r; n--; }
    while (n-- > 0) v <<= 4;
    return v;
}

/* Higher value = better hand. */
static uint32_t eval_n(const int *c, int n) {
    uint32_t sm[4] = {0, 0, 0, 0};
    int cnt[13];
    memset(cnt, 0, sizeof cnt);
    for (int i = 0; i < n; i++) {
        int r = c[i] >> 2, s = c[i] & 3;
        sm[s] |= 1u << r;
        cnt[r]++;
    }
    for (int s = 0; s < 4; s++) {
        if (popc13[sm[s]] >= 5) {
            int st = straight_top[sm[s]];
            if (st) return (8u << 20) | (uint32_t)st;
            return (5u << 20) | topn(sm[s], 5);
        }
    }
    uint32_t ranks = sm[0] | sm[1] | sm[2] | sm[3];
    int quad = -1, trips[3], nt = 0, pairs[4], np = 0;
    for (int r = 12; r >= 0; r--) {
        if (cnt[r] == 4) quad = r;
        else if (cnt[r] == 3) trips[nt++] = r;
        else if (cnt[r] == 2) pairs[np++] = r;
    }
    if (quad >= 0) {
        uint32_t k = topn(ranks & ~(1u << quad), 1);
        return (7u << 20) | ((uint32_t)quad << 4) | k;
    }
    if (nt >= 1 && (nt >= 2 || np >= 1)) {
        int p = -1;
        if (nt >= 2) p = trips[1];
        if (np >= 1 && pairs[0] > p) p = pairs[0];
        return (6u << 20) | ((uint32_t)trips[0] << 4) | (uint32_t)p;
    }
    int st = straight_top[ranks];
    if (st) return (4u << 20) | (uint32_t)st;
    if (nt) {
        uint32_t k = topn(ranks & ~(1u << trips[0]), 2);
        return (3u << 20) | ((uint32_t)trips[0] << 8) | k;
    }
    if (np >= 2) {
        uint32_t k = topn(ranks & ~(1u << pairs[0]) & ~(1u << pairs[1]), 1);
        return (2u << 20) | ((uint32_t)pairs[0] << 8) | ((uint32_t)pairs[1] << 4) | k;
    }
    if (np == 1) {
        uint32_t k = topn(ranks & ~(1u << pairs[0]), 3);
        return (1u << 20) | ((uint32_t)pairs[0] << 12) | k;
    }
    return topn(ranks, 5);
}

EXPORT uint32_t eng_eval(const int *cards, int n) {
    eval_init();
    return eval_n(cards, n);
}

/* --------------------------------------------------------- hand classes */
static int combo_c1[NCOMBO], combo_c2[NCOMBO], combo_cls[NCOMBO];
static uint64_t combo_mask[NCOMBO];
static int cls_ncombo[NCLS], cls_first[NCLS]; /* combos of a class are contiguous after sorting */
static int cls_combos[NCOMBO];
static int cls_r1[NCLS], cls_r2[NCLS], cls_kind[NCLS]; /* kind 0 pair 1 suited 2 offsuit */
static int classes_ready = 0;

static int class_of(int a, int b) {
    int ra = a >> 2, rb = b >> 2, sa = a & 3, sb = b & 3;
    int hi = ra > rb ? ra : rb, lo = ra > rb ? rb : ra;
    int row_hi = 12 - hi, row_lo = 12 - lo;
    if (ra == rb) return row_hi * 13 + row_hi;
    if (sa == sb) return row_hi * 13 + row_lo; /* suited: row < col */
    return row_lo * 13 + row_hi;               /* offsuit: row > col */
}

static void classes_init(void) {
    if (classes_ready) return;
    eval_init();
    for (int h = 0; h < NCLS; h++) {
        int row = h / 13, col = h % 13;
        if (row == col) { cls_kind[h] = 0; cls_r1[h] = cls_r2[h] = 12 - row; cls_ncombo[h] = 6; }
        else if (row < col) { cls_kind[h] = 1; cls_r1[h] = 12 - row; cls_r2[h] = 12 - col; cls_ncombo[h] = 4; }
        else { cls_kind[h] = 2; cls_r1[h] = 12 - col; cls_r2[h] = 12 - row; cls_ncombo[h] = 12; }
    }
    int k = 0;
    for (int a = 0; a < 52; a++)
        for (int b = a + 1; b < 52; b++) {
            combo_c1[k] = a; combo_c2[k] = b; combo_cls[k] = class_of(a, b);
            combo_mask[k] = (1ULL << a) | (1ULL << b);
            k++;
        }
    int pos = 0;
    for (int h = 0; h < NCLS; h++) {
        cls_first[h] = pos;
        for (int c = 0; c < NCOMBO; c++)
            if (combo_cls[c] == h) cls_combos[pos++] = c;
    }
    classes_ready = 1;
}

EXPORT void eng_class_info(int *ncombo, int *r1, int *r2, int *kind) {
    classes_init();
    for (int h = 0; h < NCLS; h++) { ncombo[h] = cls_ncombo[h]; r1[h] = cls_r1[h]; r2[h] = cls_r2[h]; kind[h] = cls_kind[h]; }
}

/* --------------------------------------------- equity table (offline gen) */
/* For hero classes h in [h_start, h_end) against every class v: probability
 * that hero wins / ties, averaged over every card-compatible combo pair and
 * `samples` random boards per class pair (spread evenly over the pairs). */
EXPORT void eng_equity_table(int samples, uint64_t seed, int h_start, int h_end, float *win, float *tie) {
    classes_init();
    rng_t r; r.s = seed;
    int cards[7];
    for (int h = h_start; h < h_end; h++) {
        for (int v = 0; v < NCLS; v++) {
            int pairs = 0;
            for (int i = 0; i < cls_ncombo[h]; i++)
                for (int j = 0; j < cls_ncombo[v]; j++)
                    if (!(combo_mask[cls_combos[cls_first[h] + i]] & combo_mask[cls_combos[cls_first[v] + j]])) pairs++;
            if (!pairs) { win[h * NCLS + v] = 0; tie[h * NCLS + v] = 0; continue; }
            int per = (samples + pairs - 1) / pairs;
            double w = 0, t = 0, tot = 0;
            for (int i = 0; i < cls_ncombo[h]; i++) {
                int ch = cls_combos[cls_first[h] + i];
                for (int j = 0; j < cls_ncombo[v]; j++) {
                    int cv = cls_combos[cls_first[v] + j];
                    if (combo_mask[ch] & combo_mask[cv]) continue;
                    uint64_t dead = combo_mask[ch] | combo_mask[cv];
                    for (int s = 0; s < per; s++) {
                        uint64_t used = dead;
                        for (int b = 0; b < 5; b++) {
                            int c;
                            do { c = (int)rng_below(&r, 52); } while (used & (1ULL << c));
                            used |= 1ULL << c;
                            cards[2 + b] = c;
                        }
                        cards[0] = combo_c1[ch]; cards[1] = combo_c2[ch];
                        uint32_t eh = eval_n(cards, 7);
                        cards[0] = combo_c1[cv]; cards[1] = combo_c2[cv];
                        uint32_t ev = eval_n(cards, 7);
                        if (eh > ev) w += 1; else if (eh == ev) t += 1;
                        tot += 1;
                    }
                }
            }
            win[h * NCLS + v] = (float)(w / tot);
            tie[h * NCLS + v] = (float)(t / tot);
        }
    }
}

/* Exact all-in equity of two specific hands: every one of the C(48,5) boards. */
EXPORT void eng_exact_pair(int a1, int a2, int b1, int b2, double *win, double *tie, double *boards) {
    eval_init();
    uint64_t dead = (1ULL << a1) | (1ULL << a2) | (1ULL << b1) | (1ULL << b2);
    int deck[48], nd = 0;
    for (int c = 0; c < 52; c++) if (!(dead & (1ULL << c))) deck[nd++] = c;
    double w = 0, t = 0, n = 0;
    int ca[7], cb[7];
    ca[0] = a1; ca[1] = a2; cb[0] = b1; cb[1] = b2;
    for (int i = 0; i < nd; i++)
        for (int j = i + 1; j < nd; j++)
            for (int k = j + 1; k < nd; k++)
                for (int l = k + 1; l < nd; l++)
                    for (int m = l + 1; m < nd; m++) {
                        ca[2] = cb[2] = deck[i]; ca[3] = cb[3] = deck[j]; ca[4] = cb[4] = deck[k];
                        ca[5] = cb[5] = deck[l]; ca[6] = cb[6] = deck[m];
                        uint32_t x = eval_n(ca, 7), y = eval_n(cb, 7);
                        if (x > y) w += 1; else if (x == y) t += 1;
                        n += 1;
                    }
    *win = w / n; *tie = t / n; *boards = n;
}

/* ------------------------------------------------------------ ICM helpers */
/* Exact Malmuth-Harville ICM for n players (all with chips), n <= 20. */
EXPORT int icm_exact_c(int n, const double *s, int npay, const double *pay, double *out) {
    if (n <= 0 || n > 20) return -1;
    int places = npay < n ? npay : n;
    while (places > 0 && pay[places - 1] == 0) places--;
    for (int i = 0; i < n; i++) out[i] = 0;
    if (!places) return 0;
    uint32_t full = 1u << n;
    double *prob = (double *)calloc(full, sizeof(double));
    double *chips = (double *)malloc(full * sizeof(double));
    if (!prob || !chips) { free(prob); free(chips); return -2; }
    double total = 0;
    for (int i = 0; i < n; i++) total += s[i];
    chips[0] = 0;
    for (uint32_t m = 1; m < full; m++) {
        int low = 0;
        while (!((m >> low) & 1)) low++;
        chips[m] = chips[m & (m - 1)] + s[low];
    }
    prob[0] = 1.0;
    for (uint32_t m = 0; m < full; m++) {
        double pm = prob[m];
        if (pm == 0) continue;
        int placed = 0;
        for (uint32_t x = m; x; x &= x - 1) placed++;
        if (placed >= places) continue;
        double rem = total - chips[m];
        if (rem <= 0) continue;
        double payp = pay[placed];
        for (int j = 0; j < n; j++) {
            if (m & (1u << j)) continue;
            double pj = pm * s[j] / rem;
            out[j] += pj * payp;
            prob[m | (1u << j)] += pj;
        }
    }
    free(prob); free(chips);
    return 0;
}

/* Monte Carlo ICM for the players at one table when the rest of a big field
 * is held fixed ("common random numbers").  E: trials x k exponential draws
 * for the table players; off: trials x P smallest finishing times of the
 * off-table players, sorted ascending (P = min(off-table players, paid)).
 * Only table players with chips are passed. */
EXPORT void icm_table_mc(int trials, int k, const double *stacks, const double *E, int P,
                         const double *off, int npay, const double *pay, double *out) {
    double T[32];
    for (int i = 0; i < k; i++) out[i] = 0;
    for (int t = 0; t < trials; t++) {
        const double *e = E + (size_t)t * k;
        const double *o = off + (size_t)t * P;
        for (int i = 0; i < k; i++) T[i] = e[i] / stacks[i];
        for (int i = 0; i < k; i++) {
            int lo = 0, hi = P;
            while (lo < hi) { int mid = (lo + hi) >> 1; if (o[mid] < T[i]) lo = mid + 1; else hi = mid; }
            int place = lo;
            for (int j = 0; j < k; j++) if (T[j] < T[i]) place++;
            if (place < npay) out[i] += pay[place];
        }
    }
    for (int i = 0; i < k; i++) out[i] /= trials;
}

/* ------------------------------------------------------------- tables */
static float W[NCLS][NCLS], TIE[NCLS][NCLS];
static float CNT[NCLS][NCLS];     /* compatible villain combos per hero combo */
static float CW[NCLS][NCLS], CT[NCLS][NCLS];
static float CS[2][NCLS][NCLS];   /* CNT * ER share, [0] hero IP, [1] hero OOP */
static float ER[2][NCLS];
static int NB = 0;
static uint64_t *board_mask = NULL;
static uint32_t *board_rank = NULL; /* NB x NCOMBO, 0 when the combo hits the board */
static uint16_t *board_lvl = NULL; /* NB x NCOMBO: rank level of each combo on the board, 0xFFFF if it hits the board */
static int *board_nlvl = NULL;      /* number of distinct rank levels on each board */
static int tables_ready = 0;

static int cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return x < y ? -1 : (x > y);
}

/* ---- exact multiway showdowns: ordered "chains" of opponents ----------------
 * For a hero with m = k-1 opponents (local ids 0..m-1) every ordered sequence of
 * distinct opponents gets an id.  below: (s1 < s2 < ... < sl < hero), built from
 * the sequence without its last element; above: (hero < t1 < ... < tl), built
 * from the sequence without its first element. */
#define EXK 5          /* exact method for pots of up to 5 players */
#define MAXSEQ 64      /* ordered sequences of up to 4 opponents */
#define MAXOUT 120     /* 5! finishing orders */
typedef struct {
    int nseq;
    int len[MAXSEQ], el[MAXSEQ][4], par_below[MAXSEQ], par_above[MAXSEQ];
} seqtab_t;
static seqtab_t SEQ[EXK];                 /* by number of opponents (1..4) */
typedef struct { int n; int lehmer[MAXOUT], below[MAXOUT], above[MAXOUT]; } outtab_t;
static outtab_t OUTS[EXK + 1][EXK];       /* [k][hero position] */
static int seq_ready = 0;

static int seq_find(const seqtab_t *T, const int *e, int l) {
    if (l == 0) return -1;
    for (int i = 0; i < T->nseq; i++) {
        if (T->len[i] != l) continue;
        int ok = 1;
        for (int j = 0; j < l; j++) if (T->el[i][j] != e[j]) { ok = 0; break; }
        if (ok) return i;
    }
    return -2;
}

static int lehmer(const int *perm, int k);

static void seq_init(void) {
    if (seq_ready) return;
    for (int m = 1; m < EXK; m++) {
        seqtab_t *T = &SEQ[m];
        T->nseq = 0;
        /* breadth first: length 1, 2, ... so parents come first */
        for (int l = 1; l <= m; l++) {
            int idx[4] = {0, 0, 0, 0};
            int total = 1;
            for (int j = 0; j < l; j++) total *= m;
            for (int code = 0; code < total; code++) {
                int c = code, dup = 0;
                for (int j = 0; j < l; j++) { idx[j] = c % m; c /= m; }
                for (int a = 0; a < l; a++) for (int b = a + 1; b < l; b++) if (idx[a] == idx[b]) dup = 1;
                if (dup) continue;
                int id = T->nseq++;
                T->len[id] = l;
                for (int j = 0; j < l; j++) T->el[id][j] = idx[j];
                T->par_below[id] = seq_find(T, idx, l - 1);       /* drop the last */
                T->par_above[id] = seq_find(T, idx + 1, l - 1);   /* drop the first */
            }
        }
    }
    for (int k = 3; k <= EXK; k++) {
        const seqtab_t *T = &SEQ[k - 1];
        for (int hero = 0; hero < k; hero++) {
            outtab_t *O = &OUTS[k][hero];
            O->n = 0;
            int perm[EXK];
            for (int i = 0; i < k; i++) perm[i] = i;
            /* all permutations (Heap's algorithm would do; k <= 5 so a simple odometer is fine) */
            int total = 1;
            for (int i = 2; i <= k; i++) total *= i;
            for (int code = 0; code < total; code++) {
                /* decode code as a Lehmer index into a permutation */
                int avail[EXK], na = k, c = code, f = total;
                for (int i = 0; i < k; i++) avail[i] = i;
                for (int i = 0; i < k; i++) {
                    f /= (k - i);
                    int q = c / f;
                    c %= f;
                    perm[i] = avail[q];
                    for (int j = q; j < na - 1; j++) avail[j] = avail[j + 1];
                    na--;
                }
                int p = 0;
                while (perm[p] != hero) p++;
                int below[4], nb = 0, above[4], nab = 0;
                for (int i = k - 1; i > p; i--) { int x = perm[i]; below[nb++] = x < hero ? x : x - 1; }
                for (int i = p - 1; i >= 0; i--) { int x = perm[i]; above[nab++] = x < hero ? x : x - 1; }
                O->lehmer[O->n] = lehmer(perm, k);
                O->below[O->n] = seq_find(T, below, nb);
                O->above[O->n] = seq_find(T, above, nab);
                O->n++;
            }
        }
    }
    seq_ready = 1;
}

static void build_share(void) {
    for (int h = 0; h < NCLS; h++)
        for (int v = 0; v < NCLS; v++) {
            double eq = W[h][v] + 0.5 * TIE[h][v];
            for (int side = 0; side < 2; side++) {
                double eh = ER[side][h], evv = ER[1 - side][v];
                double a = eq * eh, b = (1 - eq) * evv;
                double sh = (a + b) > 0 ? a / (a + b) : 0.5;
                CS[side][h][v] = (float)(CNT[h][v] * sh);
            }
        }
}

EXPORT int eng_init(const float *win, const float *tie, int nboards, uint64_t seed) {
    classes_init();
    for (int h = 0; h < NCLS; h++)
        for (int v = 0; v < NCLS; v++) {
            W[h][v] = win[h * NCLS + v];
            TIE[h][v] = tie[h * NCLS + v];
            int n = 0;
            for (int i = 0; i < cls_ncombo[h]; i++)
                for (int j = 0; j < cls_ncombo[v]; j++)
                    if (!(combo_mask[cls_combos[cls_first[h] + i]] & combo_mask[cls_combos[cls_first[v] + j]])) n++;
            CNT[h][v] = (float)n / cls_ncombo[h];
            CW[h][v] = CNT[h][v] * W[h][v];
            CT[h][v] = CNT[h][v] * TIE[h][v];
        }
    for (int h = 0; h < NCLS; h++) { ER[0][h] = 1.0f; ER[1][h] = 1.0f; }
    build_share();
    free(board_mask); free(board_rank); free(board_lvl); free(board_nlvl);
    seq_init();
    NB = nboards;
    board_mask = (uint64_t *)malloc(sizeof(uint64_t) * NB);
    board_rank = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)NB * NCOMBO);
    board_lvl = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)NB * NCOMBO);
    board_nlvl = (int *)malloc(sizeof(int) * (size_t)NB);
    if (!board_mask || !board_rank || !board_lvl || !board_nlvl) return -1;
    rng_t r; r.s = seed;
    int cards[7];
    for (int b = 0; b < NB; b++) {
        uint64_t used = 0;
        for (int i = 0; i < 5; i++) {
            int c;
            do { c = (int)rng_below(&r, 52); } while (used & (1ULL << c));
            used |= 1ULL << c;
            cards[2 + i] = c;
        }
        board_mask[b] = used;
        for (int k = 0; k < NCOMBO; k++) {
            if (combo_mask[k] & used) { board_rank[(size_t)b * NCOMBO + k] = 0; continue; }
            cards[0] = combo_c1[k]; cards[1] = combo_c2[k];
            board_rank[(size_t)b * NCOMBO + k] = eval_n(cards, 7) + 1;
        }
        uint32_t tmp[NCOMBO];
        int m = 0;
        const uint32_t *br = board_rank + (size_t)b * NCOMBO;
        for (int k = 0; k < NCOMBO; k++) if (br[k]) tmp[m++] = br[k];
        qsort(tmp, (size_t)m, sizeof(uint32_t), cmp_u32);
        int L = 0;
        for (int i = 0; i < m; i++) if (i == 0 || tmp[i] != tmp[i - 1]) tmp[L++] = tmp[i];
        board_nlvl[b] = L;
        for (int k = 0; k < NCOMBO; k++) {
            uint16_t lv = 0xFFFF;
            if (br[k]) {
                int lo = 0, hi = L - 1;
                while (lo < hi) { int mid = (lo + hi) >> 1; if (tmp[mid] < br[k]) lo = mid + 1; else hi = mid; }
                lv = (uint16_t)lo;
            }
            board_lvl[(size_t)b * NCOMBO + k] = lv;
        }
    }
    tables_ready = 1;
    return 0;
}

EXPORT void eng_set_er(const float *er_ip, const float *er_oop) {
    for (int h = 0; h < NCLS; h++) { ER[0][h] = er_ip[h]; ER[1][h] = er_oop[h]; }
    build_share();
}

EXPORT void eng_get_cnt(float *out) {
    for (int h = 0; h < NCLS; h++)
        for (int v = 0; v < NCLS; v++) out[h * NCLS + v] = CNT[h][v];
}

/* ------------------------------------------------------------ the solver */
enum { T_FOLD = 0, T_SHOWDOWN = 1, T_ER = 2 };

/* per-thread scratch */
typedef struct {
    rng_t rng;
    float *reach_buf;   /* MAXDEPTH * MAXP * NCLS */
    double *val_buf;    /* MAXDEPTH * MAXA * MAXP * NCLS */
    float *sig_buf;     /* MAXDEPTH * MAXA * NCLS */
    double *mass;       /* MAXP * NCLS */
    double *prod_buf;   /* MAXP * NCLS */
    double *mw_vals;    /* MAXP * NCLS */
    double *mw_acc;     /* MAXK * NCLS * (2 * MAXK + 2) */
    double *ex;         /* exact multiway scratch, EX_DOUBLES */
} ctx_t;
#define EX_DOUBLES ((size_t)(3 * EXK + 2 * MAXSEQ + 2) * NCOMBO + (size_t)2 * EXK * NCLS + MAXOUT + 16)

typedef struct {
    int node;
    int need[MAXP];
    float *reach;       /* MAXP * NCLS */
    double *out;        /* MAXP * NCLS */
} task_t;

typedef struct {
    int n, n_nodes, n_slots, n_terms, samples;
    int *type, *player, *nact, *child0, *children, *term, *slot;
    int *t_kind, *t_k, *t_act, *t_ip, *t_off;
    double *outv;
    float *regret, *ssum, *lock_strat;
    unsigned char *lock_mask;
    int iter;
    double dcfr_alpha, dcfr_beta, dcfr_gamma;
    int regret_norm;    /* 1: regret updates divided by the opponents' reach of the node */
    float *warm;        /* warm-start regrets, added to the real ones and fading out (NULL = none) */
    float warm_decay;
    int exact_mw;       /* 1: exact-over-ranges multiway showdowns (samples = boards); 0: Monte Carlo deals */
    int blk_on;         /* add the cached card-removal correction to exact multiway values */
    int blk_refresh;    /* set during an iteration/evaluation when corrections are recomputed */
    int blk_deals;      /* deals per correction refresh */
    int *blk_off;       /* per terminal: offset into blk (or -1) */
    float *blk;         /* corrections: per multiway terminal k*169 + n values */
    int *blk_n;         /* refreshes so far per terminal */
    int blk_every;      /* after the first 16 iterations: refresh corrections every Nth iteration */
    /* multiway reuse: a 3-5 way pot's per-hand values given the others' ranges change slowly once
     * ranges settle, so CFR passes may reuse them for a few iterations (reach weights stay fresh) */
    int mw_every;       /* recompute every Nth iteration after the first 32 (1 = always) */
    int mw_reuse;       /* set during CFR passes only */
    float *mw_cache;    /* per multiway terminal: n*169 values + n fold values */
    int *mw_iter;       /* per terminal and player: iteration the cached values are from (0 = none) */
    size_t *mw_off;     /* per terminal: offset into mw_cache (multiway terminals only) */
    uint64_t seed;
    /* threads */
    int nthreads, nctx;
    ctx_t *ctx[MAXTHREADS];
    int *subtree;
    unsigned char *frontier;
    task_t *tasks;
    int ntasks, cap_tasks, task_pos;
    int *task_order;
    volatile long next_task;
    /* evaluation outputs (NULL during solving) */
    float *ev_out, *reach_out;
} solver_t;

static int fact[MAXK + 1] = {1, 1, 2, 6, 24, 120, 720, 5040};

static void *xcalloc(size_t n, size_t s) { return calloc(n ? n : 1, s); }

static ctx_t *ctx_new(uint64_t seed) {
    ctx_t *X = (ctx_t *)calloc(1, sizeof(ctx_t));
    if (!X) return NULL;
    X->rng.s = seed;
    X->reach_buf = (float *)xcalloc((size_t)MAXDEPTH * MAXP * NCLS, sizeof(float));
    X->val_buf = (double *)xcalloc((size_t)MAXDEPTH * MAXA * MAXP * NCLS, sizeof(double));
    X->sig_buf = (float *)xcalloc((size_t)MAXDEPTH * MAXA * NCLS, sizeof(float));
    X->mass = (double *)xcalloc((size_t)MAXP * NCLS, sizeof(double));
    X->prod_buf = (double *)xcalloc((size_t)MAXP * NCLS, sizeof(double));
    X->mw_vals = (double *)xcalloc((size_t)MAXP * NCLS, sizeof(double));
    X->mw_acc = (double *)xcalloc((size_t)MAXK * NCLS * (2 * MAXK + 2), sizeof(double));
    X->ex = (double *)xcalloc(EX_DOUBLES, sizeof(double));
    if (!X->ex) return NULL;
    if (!X->reach_buf || !X->val_buf || !X->sig_buf || !X->mw_acc) return NULL;
    return X;
}

static void ctx_free(ctx_t *X) {
    if (!X) return;
    free(X->reach_buf); free(X->val_buf); free(X->sig_buf); free(X->mass);
    free(X->prod_buf); free(X->mw_vals); free(X->mw_acc); free(X->ex); free(X);
}

EXPORT void *sv_create(int n, int n_nodes, const int *type, const int *player, const int *nact,
                       const int *child0, int n_children, const int *children, const int *term,
                       int n_terms, const int *t_kind, const int *t_k, const int *t_act, const int *t_ip,
                       const int *t_off, int n_outv, const double *outv, int samples, uint64_t seed) {
    if (!tables_ready || n < 2 || n > MAXP) return NULL;
    solver_t *S = (solver_t *)calloc(1, sizeof(solver_t));
    S->n = n; S->n_nodes = n_nodes; S->n_terms = n_terms; S->samples = samples;
#define DUPI(dst, src, cnt) do { dst = (int *)xcalloc((cnt), sizeof(int)); memcpy(dst, src, sizeof(int) * (size_t)(cnt)); } while (0)
    DUPI(S->type, type, n_nodes); DUPI(S->player, player, n_nodes); DUPI(S->nact, nact, n_nodes);
    DUPI(S->child0, child0, n_nodes); DUPI(S->children, children, n_children); DUPI(S->term, term, n_nodes);
    DUPI(S->t_kind, t_kind, n_terms); DUPI(S->t_k, t_k, n_terms); DUPI(S->t_act, t_act, n_terms * MAXP);
    DUPI(S->t_ip, t_ip, n_terms * MAXP); DUPI(S->t_off, t_off, n_terms);
    S->outv = (double *)xcalloc(n_outv, sizeof(double));
    memcpy(S->outv, outv, sizeof(double) * (size_t)n_outv);
    S->blk_off = (int *)xcalloc(n_terms, sizeof(int));
    S->blk_n = (int *)xcalloc(n_terms, sizeof(int));
    {
        size_t tot = 0;
        for (int t = 0; t < n_terms; t++) {
            if (t_k[t] >= 3 && t_k[t] <= EXK && t_kind[t] != T_FOLD) {
                S->blk_off[t] = (int)tot;
                tot += (size_t)t_k[t] * NCLS + (size_t)n;
            } else S->blk_off[t] = -1;
        }
        S->blk = (float *)xcalloc(tot, sizeof(float));
        size_t mw = 0;
        S->mw_off = (size_t *)xcalloc(n_terms, sizeof(size_t));
        for (int t = 0; t < n_terms; t++) if (S->blk_off[t] >= 0) { S->mw_off[t] = mw; mw += (size_t)n * NCLS + (size_t)n; }
        S->mw_cache = (float *)xcalloc(mw > 0 ? mw : 1, sizeof(float));
        S->mw_iter = (int *)xcalloc((size_t)n_terms * MAXP, sizeof(int));
    }
    S->blk_on = 1;
    S->blk_deals = 32;
    S->blk_every = 4;
    S->mw_every = 1;
    S->slot = (int *)xcalloc(n_nodes, sizeof(int));
    int slots = 0;
    for (int i = 0; i < n_nodes; i++) {
        if (type[i] == 0) { S->slot[i] = slots; slots += nact[i]; }
        else S->slot[i] = -1;
    }
    S->n_slots = slots;
    size_t sz = (size_t)slots * NCLS;
    S->regret = (float *)xcalloc(sz, sizeof(float));
    S->ssum = (float *)xcalloc(sz, sizeof(float));
    S->lock_strat = (float *)xcalloc(sz, sizeof(float));
    S->lock_mask = (unsigned char *)xcalloc((size_t)n_nodes * NCLS, 1);
    S->seed = seed;
    S->exact_mw = 1;
    S->dcfr_alpha = 1.5; S->dcfr_beta = 0.0; S->dcfr_gamma = 2.0;
    S->subtree = (int *)xcalloc(n_nodes, sizeof(int));
    for (int i = n_nodes - 1; i >= 0; i--) {
        int sz2 = 1;
        if (type[i] == 0) for (int a = 0; a < nact[i]; a++) sz2 += S->subtree[children[child0[i] + a]];
        S->subtree[i] = sz2;
    }
    S->frontier = (unsigned char *)xcalloc(n_nodes, 1);
    S->frontier[0] = 1;
    S->nthreads = 1;
    if (!S->regret || !S->ssum || !S->lock_strat) return NULL;
    return S;
}

EXPORT void sv_set_multiway(void *p, int exact, int blockers, int deals) {
    solver_t *S = (solver_t *)p;
    S->exact_mw = exact;
    S->blk_on = blockers;
    S->blk_deals = deals > 0 ? deals : 32;
}

EXPORT void sv_set_speed(void *p, int blk_every, int mw_every) {
    solver_t *S = (solver_t *)p;
    S->blk_every = blk_every > 0 ? blk_every : 4;
    S->mw_every = mw_every > 0 ? mw_every : 1;
}

EXPORT void sv_set_dcfr(void *p, double alpha, double beta, double gamma, int regret_norm) {
    solver_t *S = (solver_t *)p;
    S->dcfr_alpha = alpha; S->dcfr_beta = beta; S->dcfr_gamma = gamma;
    S->regret_norm = regret_norm;
}

EXPORT size_t sv_slots(void *p) { return ((solver_t *)p)->n_slots; }

EXPORT void sv_free(void *p) {
    solver_t *S = (solver_t *)p;
    if (!S) return;
    free(S->type); free(S->player); free(S->nact); free(S->child0); free(S->children); free(S->term);
    free(S->t_kind); free(S->t_k); free(S->t_act); free(S->t_ip); free(S->t_off); free(S->outv);
    free(S->slot); free(S->subtree); free(S->frontier); free(S->blk_off); free(S->blk_n); free(S->blk);
    free(S->mw_cache); free(S->mw_iter); free(S->mw_off); free(S->warm);
    for (int i = 0; i < S->nctx; i++) ctx_free(S->ctx[i]);
    for (int i = 0; i < S->cap_tasks; i++) { free(S->tasks[i].reach); free(S->tasks[i].out); }
    free(S->tasks); free(S->task_order);
    free(S->regret); free(S->ssum); free(S->lock_strat); free(S->lock_mask);
    free(S);
}

/* strat: nact x 169, mask: 169 (1 = class locked). */
EXPORT void sv_set_lock(void *p, int node, const float *strat, const unsigned char *mask) {
    solver_t *S = (solver_t *)p;
    int A = S->nact[node], base = S->slot[node];
    if (base < 0) return;
    memcpy(S->lock_mask + (size_t)node * NCLS, mask, NCLS);
    memcpy(S->lock_strat + (size_t)base * NCLS, strat, sizeof(float) * (size_t)A * NCLS);
}

EXPORT void sv_clear_locks(void *p) {
    solver_t *S = (solver_t *)p;
    memset(S->lock_mask, 0, (size_t)S->n_nodes * NCLS);
}

EXPORT void sv_reset(void *p) {
    solver_t *S = (solver_t *)p;
    free(S->warm);
    S->warm = NULL;
    memset(S->regret, 0, sizeof(float) * (size_t)S->n_slots * NCLS);
    memset(S->ssum, 0, sizeof(float) * (size_t)S->n_slots * NCLS);
    S->iter = 0;
}

/* normalised opponent "mass": compatible combos of the opponent's range per
 * hero combo of class h, divided by 1225 so an untouched range gives 1. */
static void opp_mass(const float *pi, double *M) {
    double tot = 0, R[13];
    memset(R, 0, sizeof R);
    for (int v = 0; v < NCLS; v++) {
        double w = pi[v];
        if (w == 0) continue;
        tot += w * cls_ncombo[v];
        int a = cls_r1[v], b = cls_r2[v];
        if (cls_kind[v] == 0) R[a] += 3 * w;
        else if (cls_kind[v] == 1) { R[a] += w; R[b] += w; }
        else { R[a] += 3 * w; R[b] += 3 * w; }
    }
    for (int h = 0; h < NCLS; h++) {
        double m = tot - R[cls_r1[h]] - R[cls_r2[h]] + pi[h];
        M[h] = m > 0 ? m * (1.0 / 1225.0) : 0;
    }
}

static int all_zero(const float *x) {
    for (int h = 0; h < NCLS; h++) if (x[h] > 0) return 0;
    return 1;
}

static void cur_strategy(solver_t *S, int node, float *sig, int use_avg) {
    int A = S->nact[node], base = S->slot[node];
    const unsigned char *lm = S->lock_mask + (size_t)node * NCLS;
    const float *src = use_avg ? S->ssum : S->regret;
    const float *wrm = use_avg ? NULL : S->warm;
    for (int h = 0; h < NCLS; h++) {
        if (lm[h]) {
            for (int a = 0; a < A; a++) sig[a * NCLS + h] = S->lock_strat[(size_t)(base + a) * NCLS + h];
            continue;
        }
        double tot = 0, xs[MAXA];
        for (int a = 0; a < A; a++) {
            size_t ix = (size_t)(base + a) * NCLS + h;
            double x = src[ix] + (wrm ? wrm[ix] : 0.0f);
            xs[a] = x;
            if (x > 0) tot += x;
        }
        for (int a = 0; a < A; a++) {
            double x = xs[a];
            sig[a * NCLS + h] = tot > 0 ? (float)((x > 0 ? x : 0) / tot) : 1.0f / A;
        }
    }
}

/* class CDF sampler over a range (weights pi * combos) */
typedef struct { double cum[NCLS]; double tot; } cdf_t;
static void cdf_build(cdf_t *c, const float *pi) {
    double t = 0;
    for (int v = 0; v < NCLS; v++) { t += (double)pi[v] * cls_ncombo[v]; c->cum[v] = t; }
    c->tot = t;
}
static int cdf_sample_combo(const cdf_t *c, rng_t *r) {
    double x = rng_unit(r) * c->tot;
    int lo = 0, hi = NCLS - 1;
    while (lo < hi) { int mid = (lo + hi) >> 1; if (c->cum[mid] > x) hi = mid; else lo = mid + 1; }
    int v = lo;
    return cls_combos[cls_first[v] + rng_below(r, (uint32_t)cls_ncombo[v])];
}

/* Lehmer index of an ordering (best first) of k items 0..k-1 */
static int lehmer(const int *perm, int k) {
    int idx = 0;
    for (int i = 0; i < k; i++) {
        int c = 0;
        for (int j = i + 1; j < k; j++) if (perm[j] < perm[i]) c++;
        idx += c * fact[k - 1 - i];
    }
    return idx;
}

/* ---------------------------------------------------------------------------
 * Terminal values.  Every traversal computes counterfactual values for all
 * players at once (simultaneous updates).  out is n x 169.  need[j] says
 * which players' values are wanted (a player whose range is empty makes every
 * other player's value zero, so only that player still needs values).
 * ------------------------------------------------------------------------- */

static void sample_hand_keys(ctx_t *X, int b, uint64_t *used, int k, const int *skip, cdf_t *cdf,
                             int *combo, int *ok) {
    rng_t *rg = &X->rng;
    *ok = 1;
    for (int i = 0; i < k; i++) {
        if (skip[i]) { combo[i] = -1; continue; }
        int c = -1;
        for (int tries = 0; tries < 8; tries++) {
            int cc = cdf_sample_combo(&cdf[i], rg);
            if (!(combo_mask[cc] & *used)) { c = cc; break; }
        }
        if (c < 0) { *ok = 0; return; }
        *used |= combo_mask[c];
        combo[i] = c;
    }
    (void)b;
}

static int order_index(const uint32_t *key, int k) {
    int perm[MAXK];
    for (int i = 0; i < k; i++) perm[i] = i;
    for (int i = 1; i < k; i++) {
        int x = perm[i], j = i - 1;
        while (j >= 0 && key[perm[j]] < key[x]) { perm[j + 1] = perm[j]; j--; }
        perm[j + 1] = x;
    }
    return lehmer(perm, k);
}

/* Multiway pot (3+ players) by Monte Carlo over deals and a fixed pool of
 * boards.  vals[j][h]: average value for active player j holding class h;
 * fold_ev[j]: expected value for every player (used for those not in the pot).
 * For each sampled deal the hero's payoff is precomputed for every finishing
 * position, so each of the 169 hero classes costs one rank lookup. */
static void multiway_all(solver_t *S, ctx_t *X, int t, const float *reach, const int *need, double *vals, double *fold_ev, int samples) {
    int k = S->t_k[t], n = S->n, kind = S->t_kind[t];
    const int *act = S->t_act + t * MAXP;
    const int *ipf = S->t_ip + t * MAXP;
    const double *ov = S->outv + S->t_off[t];
    rng_t *rg = &X->rng;
    cdf_t cdf[MAXK];
    int zero[MAXK], nz = 0;
    for (int i = 0; i < k; i++) {
        cdf_build(&cdf[i], reach + act[i] * NCLS);
        zero[i] = cdf[i].tot <= 0;
        nz += zero[i];
    }
    int hero_need[MAXK];
    for (int i = 0; i < k; i++) hero_need[i] = need[act[i]];
    int any_fold_need = 0;
    for (int j = 0; j < n; j++) {
        int is_act = 0;
        for (int i = 0; i < k; i++) if (act[i] == j) is_act = 1;
        if (!is_act && need[j]) any_fold_need = 1;
    }
    /* acc[i][h][0..k-1]: showdown -> [0] value sum; ER -> winner weights.  [MAXK] count */
    double *acc = X->mw_acc;
    memset(acc, 0, sizeof(double) * (size_t)MAXK * NCLS * (MAXK + 1));
    double facc[MAXP], fw[MAXK], fcnt = 0;
    for (int j = 0; j < n; j++) facc[j] = 0;
    for (int i = 0; i < k; i++) fw[i] = 0;
    uint32_t key[MAXK];
    int combo[MAXK], cls[MAXK];
    for (int s = 0; s < samples; s++) {
        int b = (int)rng_below(rg, (uint32_t)NB);
        const uint32_t *brank = board_rank + (size_t)b * NCOMBO;
        uint64_t used = board_mask[b];
        int ok;
        sample_hand_keys(X, b, &used, k, zero, cdf, combo, &ok);
        if (!ok) continue;
        uint64_t rbits = rng_next(rg);
        for (int i = 0; i < k; i++) {
            if (combo[i] < 0) continue;
            cls[i] = combo_cls[combo[i]];
            key[i] = (brank[combo[i]] << 8) | (uint32_t)((rbits >> (8 * i)) & 0xFF);
        }
        if (nz == 0 && any_fold_need) {
            if (kind == T_SHOWDOWN) {
                int oi = order_index(key, k);
                for (int j = 0; j < n; j++) facc[j] += ov[(size_t)oi * n + j];
            } else {
                int best = 0;
                for (int i = 1; i < k; i++) if (key[i] > key[best]) best = i;
                fw[best] += ER[ipf[best] ? 0 : 1][cls[best]];
            }
            fcnt += 1;
        }
        for (int i = 0; i < k; i++) {
            if (!hero_need[i]) continue;
            /* the other players sorted best first */
            int oth[MAXK] = {0}, no = 0;
            uint64_t others = board_mask[b];
            for (int q = 0; q < k; q++) if (q != i) { oth[no++] = q; others |= combo_mask[combo[q]]; }
            for (int x = 1; x < no; x++) {
                int y = oth[x], z = x - 1;
                while (z >= 0 && key[oth[z]] < key[y]) { oth[z + 1] = oth[z]; z--; }
                oth[z + 1] = y;
            }
            uint32_t okey[MAXK];
            for (int x = 0; x < no; x++) okey[x] = key[oth[x]];
            /* payoff (showdown) or winner (ER) for each finishing position of the hero */
            double upos[MAXK];
            if (kind == T_SHOWDOWN) {
                for (int pos = 0; pos <= no; pos++) {
                    int perm[MAXK], m = 0;
                    for (int x = 0; x < no; x++) { if (x == pos) perm[m++] = i; perm[m++] = oth[x]; }
                    if (pos == no) perm[m++] = i;
                    upos[pos] = ov[(size_t)lehmer(perm, k) * n + act[i]];
                }
            }
            double best_w = no ? ER[ipf[oth[0]] ? 0 : 1][cls[oth[0]]] : 0;
            const float *erh = ER[ipf[i] ? 0 : 1];
            uint32_t tb = (uint32_t)(rbits >> 56);
            /* every combo of the class that is compatible with this deal (a ratio
             * estimator over (deal, combo) pairs: unbiased with card removal) */
            for (int h = 0; h < NCLS; h++) {
                int nc = cls_ncombo[h], first = cls_first[h];
                double *a = acc + ((size_t)i * NCLS + h) * (MAXK + 1);
                for (int q = 0; q < nc; q++) {
                    int c = cls_combos[first + q];
                    if (combo_mask[c] & others) continue;
                    uint32_t hk = (brank[c] << 8) | ((tb + (uint32_t)c * 37u) & 0xFF);
                    int pos = 0;
                    while (pos < no && okey[pos] > hk) pos++;
                    if (kind == T_SHOWDOWN) a[0] += upos[pos];
                    else if (pos == 0) a[i] += erh[h];
                    else a[oth[0]] += best_w;
                    a[MAXK] += 1;
                }
            }
        }
    }
    for (int i = 0; i < k; i++) {
        if (!hero_need[i]) continue;
        int j = act[i];
        for (int h = 0; h < NCLS; h++) {
            double *a = acc + ((size_t)i * NCLS + h) * (MAXK + 1);
            double v = 0;
            if (a[MAXK] > 0) {
                if (kind == T_SHOWDOWN) v = a[0] / a[MAXK];
                else {
                    double tw = 0;
                    for (int q = 0; q < k; q++) tw += a[q];
                    for (int q = 0; q < k; q++) v += a[q] * ov[(size_t)q * n + j];
                    v = tw > 0 ? v / tw : 0;
                }
            }
            vals[j * NCLS + h] = v;
        }
    }
    for (int j = 0; j < n; j++) {
        if (kind == T_SHOWDOWN) fold_ev[j] = fcnt > 0 ? facc[j] / fcnt : 0;
        else {
            double tw = 0, v = 0;
            for (int q = 0; q < k; q++) { tw += fw[q]; v += fw[q] * ov[(size_t)q * n + j]; }
            fold_ev[j] = tw > 0 ? v / tw : 0;
        }
    }
}

/* Multiway pot (3-5 players), exact over every player's whole range on each
 * sampled board.  Given the board, players' hands are treated as independent
 * (blockers between players are only counted through the board), and the
 * probability of every finishing order is computed from rank distributions:
 * for the hero at rank level l, P(order) = P(the players below are in that
 * order and below l) x P(the players above are in that order and above l).
 * Ties count half each way.  vals[j][h]: average value for active player j
 * holding class h; fold_ev[j]: expected value for every player. */
static void multiway_exact(solver_t *S, ctx_t *X, int t, const float *reach, const int *need, double *vals,
                           double *fold_ev, int nboards) {
    int k = S->t_k[t], n = S->n, kind = S->t_kind[t];
    const int *act = S->t_act + t * MAXP;
    const int *ipf = S->t_ip + t * MAXP;
    const double *ov = S->outv + S->t_off[t];
    rng_t *rg = &X->rng;
    double *f = X->ex;                         /* EXK x NCOMBO  rank-level weights */
    double *fer = f + (size_t)EXK * NCOMBO;    /* EXK x NCOMBO  ER-weighted */
    double *Fm = fer + (size_t)EXK * NCOMBO;   /* EXK x NCOMBO  mid CDF */
    double *Cb = Fm + (size_t)EXK * NCOMBO;    /* MAXSEQ x NCOMBO */
    double *Da = Cb + (size_t)MAXSEQ * NCOMBO; /* MAXSEQ x NCOMBO */
    double *Ev = Da + (size_t)MAXSEQ * NCOMBO; /* NCOMBO (and a second NCOMBO for ER) */
    double *Ev2 = Ev + NCOMBO;
    double *acc = Ev2 + NCOMBO;                /* EXK x NCLS sums */
    double *cnt = acc + (size_t)EXK * NCLS;    /* EXK x NCLS counts */
    double *pr = cnt + (size_t)EXK * NCLS;     /* MAXOUT */
    memset(acc, 0, sizeof(double) * 2 * EXK * NCLS);
    int zero[EXK], nz = 0, isact[MAXP];
    for (int j = 0; j < n; j++) isact[j] = 0;
    for (int i = 0; i < k; i++) {
        isact[act[i]] = 1;
        zero[i] = all_zero(reach + act[i] * NCLS);
        nz += zero[i];
    }
    int fold_need = 0;
    for (int j = 0; j < n; j++) if (!isact[j] && need[j]) fold_need = 1;
    fold_need = fold_need && nz == 0;
    double fsum[MAXP], fw[EXK], fnorm = 0;
    for (int j = 0; j < n; j++) fsum[j] = 0;
    for (int i = 0; i < k; i++) fw[i] = 0;
    const seqtab_t *T = &SEQ[k - 1];
    for (int bi = 0; bi < nboards; bi++) {
        int b = (int)rng_below(rg, (uint32_t)NB);
        const uint16_t *lvl = board_lvl + (size_t)b * NCOMBO;
        int L = board_nlvl[b];
        int bad = 0;
        for (int i = 0; i < k; i++) {
            double *fi = f + (size_t)i * NCOMBO, *ei = fer + (size_t)i * NCOMBO, *Fi = Fm + (size_t)i * NCOMBO;
            memset(fi, 0, sizeof(double) * L);
            memset(ei, 0, sizeof(double) * L);
            if (zero[i]) continue;
            const float *ri = reach + act[i] * NCLS;
            const float *eri = ER[ipf[i] ? 0 : 1];
            double tot = 0;
            for (int c = 0; c < NCOMBO; c++) {
                uint16_t l = lvl[c];
                if (l == 0xFFFF) continue;
                int h = combo_cls[c];
                double w = ri[h];
                if (w == 0) continue;
                fi[l] += w;
                ei[l] += w * eri[h];
                tot += w;
            }
            if (tot <= 0) { bad = 1; break; }
            double inv = 1.0 / tot, run = 0;
            for (int l = 0; l < L; l++) {
                fi[l] *= inv; ei[l] *= inv;
                Fi[l] = run + 0.5 * fi[l];
                run += fi[l];
            }
        }
        if (bad) continue;
        int pivot = -1;
        if (fold_need) pivot = 0;
        for (int hero = 0; hero < k; hero++) {
            if (!need[act[hero]] && hero != pivot) continue;
            if (zero[hero] && hero == pivot) continue;
            int opp[EXK], no = 0;
            for (int i = 0; i < k; i++) if (i != hero) opp[no++] = i;
            if (kind == T_SHOWDOWN) {
                for (int id = 0; id < T->nseq; id++) {
                    int l0 = T->len[id];
                    int last = opp[T->el[id][l0 - 1]], first = opp[T->el[id][0]];
                    const double *fl = f + (size_t)last * NCOMBO, *ff = f + (size_t)first * NCOMBO;
                    double *cb = Cb + (size_t)id * NCOMBO, *da = Da + (size_t)id * NCOMBO;
                    const double *pb = T->par_below[id] >= 0 ? Cb + (size_t)T->par_below[id] * NCOMBO : NULL;
                    const double *pa = T->par_above[id] >= 0 ? Da + (size_t)T->par_above[id] * NCOMBO : NULL;
                    double run = 0;
                    for (int l = 0; l < L; l++) {
                        double x = fl[l] * (pb ? pb[l] : 1.0);
                        cb[l] = run + 0.5 * x;
                        run += x;
                    }
                    run = 0;
                    for (int l = L - 1; l >= 0; l--) {
                        double x = ff[l] * (pa ? pa[l] : 1.0);
                        da[l] = run + 0.5 * x;
                        run += x;
                    }
                }
                const outtab_t *O = &OUTS[k][hero];
                const double *fh = f + (size_t)hero * NCOMBO;
                for (int l = 0; l < L; l++) {
                    double norm = 0, e = 0;
                    for (int o = 0; o < O->n; o++) {
                        double p = (O->below[o] >= 0 ? Cb[(size_t)O->below[o] * NCOMBO + l] : 1.0) *
                                   (O->above[o] >= 0 ? Da[(size_t)O->above[o] * NCOMBO + l] : 1.0);
                        pr[o] = p;
                        norm += p;
                        e += p * ov[(size_t)O->lehmer[o] * n + act[hero]];
                    }
                    Ev[l] = norm > 0 ? e / norm : 0;
                    if (hero == pivot && fh[l] > 0 && norm > 0) {
                        double wl = fh[l] / norm;
                        for (int j = 0; j < n; j++) {
                            if (isact[j] || !need[j]) continue;
                            double ej = 0;
                            for (int o = 0; o < O->n; o++) ej += pr[o] * ov[(size_t)O->lehmer[o] * n + j];
                            fsum[j] += wl * ej;
                        }
                        fnorm += fh[l];
                    }
                }
                if (need[act[hero]]) {
                    double *a = acc + (size_t)hero * NCLS, *cn = cnt + (size_t)hero * NCLS;
                    for (int c = 0; c < NCOMBO; c++) {
                        uint16_t l = lvl[c];
                        if (l == 0xFFFF) continue;
                        a[combo_cls[c]] += Ev[l];
                        cn[combo_cls[c]] += 1;
                    }
                }
            } else {
                /* equity realisation: only who wins matters.  Ev = P(hero has the best hand),
                 * Cb[q] = ER-weighted P(opponent q has the best hand and beats the hero) */
                for (int l = 0; l < L; l++) {
                    double p = 1;
                    for (int q = 0; q < no; q++) p *= Fm[(size_t)opp[q] * NCOMBO + l];
                    Ev[l] = p;
                }
                for (int q = 0; q < no; q++) {
                    const double *eq_ = fer + (size_t)opp[q] * NCOMBO;
                    double *w = Cb + (size_t)q * NCOMBO, run = 0;
                    for (int l = L - 1; l >= 0; l--) {
                        double others = 1;
                        for (int q2 = 0; q2 < no; q2++) if (q2 != q) others *= Fm[(size_t)opp[q2] * NCOMBO + l];
                        double x = eq_[l] * others;
                        w[l] = run + 0.5 * x;
                        run += x;
                    }
                }
                const float *erh = ER[ipf[hero] ? 0 : 1];
                double uh = ov[(size_t)hero * n + act[hero]];
                if (need[act[hero]]) {
                    double *a = acc + (size_t)hero * NCLS, *cn = cnt + (size_t)hero * NCLS;
                    for (int c = 0; c < NCOMBO; c++) {
                        uint16_t l = lvl[c];
                        if (l == 0xFFFF) continue;
                        int h = combo_cls[c];
                        double num = erh[h] * Ev[l] * uh, den = erh[h] * Ev[l];
                        for (int q = 0; q < no; q++) {
                            double w = Cb[(size_t)q * NCOMBO + l];
                            num += w * ov[(size_t)opp[q] * n + act[hero]];
                            den += w;
                        }
                        a[h] += den > 0 ? num / den : 0;
                        cn[h] += 1;
                    }
                }
                if (hero == pivot) {
                    const double *eh = fer + (size_t)hero * NCOMBO, *fh = f + (size_t)hero * NCOMBO;
                    for (int l = 0; l < L; l++) {
                        fw[hero] += eh[l] * Ev[l];
                        for (int q = 0; q < no; q++) fw[opp[q]] += fh[l] * Cb[(size_t)q * NCOMBO + l];
                    }
                }
            }
        }
    }
    for (int i = 0; i < k; i++) {
        if (!need[act[i]]) continue;
        int j = act[i];
        const double *a = acc + (size_t)i * NCLS, *cn = cnt + (size_t)i * NCLS;
        for (int h = 0; h < NCLS; h++) vals[j * NCLS + h] = cn[h] > 0 ? a[h] / cn[h] : 0;
    }
    for (int j = 0; j < n; j++) {
        if (kind == T_SHOWDOWN) fold_ev[j] = fnorm > 0 ? fsum[j] / fnorm : 0;
        else {
            double tw = 0, v = 0;
            for (int q = 0; q < k; q++) { tw += fw[q]; v += fw[q] * ov[(size_t)q * n + j]; }
            fold_ev[j] = tw > 0 ? v / tw : 0;
        }
    }
}

/* Card-removal correction for exact multiway values: on the same sampled deals,
 * (value with every blocker respected) - (value with players' hands independent
 * given the board).  The two share almost every deal, so the difference has
 * little noise.  dv[i*169+h] for active i, df[j] for every player. */
static int redraw_free(const cdf_t *c, rng_t *rg, uint64_t avoid) {
    for (int tries = 0; tries < 32; tries++) {
        int cc = cdf_sample_combo(c, rg);
        if (!(combo_mask[cc] & avoid)) return cc;
    }
    return -1;
}

static void blocker_correction(solver_t *S, ctx_t *X, int t, const float *reach, const int *need, double *dv,
                               double *df, int deals) {
    int k = S->t_k[t], n = S->n, kind = S->t_kind[t];
    const int *act = S->t_act + t * MAXP;
    const int *ipf = S->t_ip + t * MAXP;
    const double *ov = S->outv + S->t_off[t];
    rng_t *rg = &X->rng;
    cdf_t cdf[EXK];
    int zero[EXK], nz = 0, isact[MAXP];
    for (int j = 0; j < n; j++) isact[j] = 0;
    for (int i = 0; i < k; i++) {
        isact[act[i]] = 1;
        cdf_build(&cdf[i], reach + act[i] * NCLS);
        zero[i] = cdf[i].tot <= 0;
        nz += zero[i];
    }
    /* Showdown: [blk sum, blk cnt, ind sum, ind cnt]; ER: blk winner weights [0,k), ind [k,2k), counts */
    int W = kind == T_SHOWDOWN ? 4 : 2 * k + 2;
    double *acc = X->mw_acc;   /* MAXK * NCLS * (2 * MAXK + 2) >= EXK * NCLS * W */
    memset(acc, 0, sizeof(double) * (size_t)k * NCLS * W);
    double fb[MAXP], fi[MAXP], nfold = 0, fwb[EXK], fwi[EXK];
    for (int j = 0; j < n; j++) fb[j] = fi[j] = 0;
    for (int i = 0; i < k; i++) fwb[i] = fwi[i] = 0;
    int fold_need = 0;
    if (nz == 0) for (int j = 0; j < n; j++) if (!isact[j] && need[j]) fold_need = 1;
    /* Coupled deals.  "ind": each player's hand drawn from their range, clashing only with the
     * board.  "blk": the same hands, except that a hand sharing a card with an earlier one is
     * re-drawn, so the two versions differ only on the rare clashing deals. */
    int ci[EXK], cbk[EXK];
    uint32_t ki[EXK], kb[EXK];
    for (int s = 0; s < deals; s++) {
        int b = (int)rng_below(rg, (uint32_t)NB);
        const uint32_t *brank = board_rank + (size_t)b * NCOMBO;
        uint64_t bm = board_mask[b];
        int ok = 1;
        for (int i = 0; i < k && ok; i++) {
            if (zero[i]) { ci[i] = -1; continue; }
            ci[i] = redraw_free(&cdf[i], rg, bm);
            if (ci[i] < 0) ok = 0;
        }
        if (!ok) continue;
        uint64_t rbits = rng_next(rg);
        for (int i = 0; i < k; i++) if (ci[i] >= 0) ki[i] = (brank[ci[i]] << 8) | (uint32_t)((rbits >> (8 * i)) & 0xFF);
        if (fold_need) {
            /* all k players, re-drawing clashes in seat order */
            uint64_t used = bm;
            int okb = 1;
            for (int i = 0; i < k; i++) {
                cbk[i] = ci[i];
                if (combo_mask[cbk[i]] & used) {
                    cbk[i] = redraw_free(&cdf[i], rg, used);
                    if (cbk[i] < 0) { okb = 0; break; }
                }
                used |= combo_mask[cbk[i]];
                kb[i] = cbk[i] == ci[i] ? ki[i] : ((brank[cbk[i]] << 8) | (uint32_t)rng_below(rg, 256));
            }
            if (okb) {
                if (kind == T_SHOWDOWN) {
                    int oi = order_index(ki, k), ob = order_index(kb, k);
                    for (int j = 0; j < n; j++) { fi[j] += ov[(size_t)oi * n + j]; fb[j] += ov[(size_t)ob * n + j]; }
                } else {
                    int bi = 0, bb = 0;
                    for (int i = 1; i < k; i++) { if (ki[i] > ki[bi]) bi = i; if (kb[i] > kb[bb]) bb = i; }
                    fwi[bi] += ER[ipf[bi] ? 0 : 1][combo_cls[ci[bi]]];
                    fwb[bb] += ER[ipf[bb] ? 0 : 1][combo_cls[cbk[bb]]];
                }
                nfold += 1;
            }
        }
        for (int i = 0; i < k; i++) {
            if (!need[act[i]]) continue;
            /* the hero's opponents, ind and blk versions */
            int oth[EXK], no = 0;
            for (int q = 0; q < k; q++) if (q != i) oth[no++] = q;
            uint64_t used = bm, others_i = 0, others_b = 0;
            int okb = 1;
            for (int x = 0; x < no; x++) {
                int q = oth[x];
                cbk[q] = ci[q];
                if (combo_mask[cbk[q]] & used) {
                    cbk[q] = redraw_free(&cdf[q], rg, used);
                    if (cbk[q] < 0) { okb = 0; break; }
                }
                used |= combo_mask[cbk[q]];
                kb[q] = cbk[q] == ci[q] ? ki[q] : ((brank[cbk[q]] << 8) | (uint32_t)rng_below(rg, 256));
                others_i |= combo_mask[ci[q]];
                others_b |= combo_mask[cbk[q]];
            }
            if (!okb) continue;
            /* both versions sorted best first */
            int oi_[EXK], ob_[EXK];
            for (int x = 0; x < no; x++) { oi_[x] = oth[x]; ob_[x] = oth[x]; }
            for (int x = 1; x < no; x++) {
                int y = oi_[x], z = x - 1;
                while (z >= 0 && ki[oi_[z]] < ki[y]) { oi_[z + 1] = oi_[z]; z--; }
                oi_[z + 1] = y;
                y = ob_[x]; z = x - 1;
                while (z >= 0 && kb[ob_[z]] < kb[y]) { ob_[z + 1] = ob_[z]; z--; }
                ob_[z + 1] = y;
            }
            double upi[EXK], upb[EXK];
            if (kind == T_SHOWDOWN) {
                for (int pos = 0; pos <= no; pos++) {
                    int pi[EXK], pb[EXK], m = 0;
                    for (int x = 0; x < no; x++) {
                        if (x == pos) { pi[m] = i; pb[m] = i; m++; }
                        pi[m] = oi_[x]; pb[m] = ob_[x]; m++;
                    }
                    if (pos == no) { pi[m] = i; pb[m] = i; m++; }
                    upi[pos] = ov[(size_t)lehmer(pi, k) * n + act[i]];
                    upb[pos] = ov[(size_t)lehmer(pb, k) * n + act[i]];
                }
            }
            double bwi = ER[ipf[oi_[0]] ? 0 : 1][combo_cls[ci[oi_[0]]]];
            double bwb = ER[ipf[ob_[0]] ? 0 : 1][combo_cls[cbk[ob_[0]]]];
            const float *erh = ER[ipf[i] ? 0 : 1];
            uint32_t tb = (uint32_t)(rbits >> 56);
            for (int c = 0; c < NCOMBO; c++) {
                if (combo_mask[c] & bm) continue;
                int h = combo_cls[c];
                uint32_t hk = (brank[c] << 8) | ((tb + (uint32_t)c * 37u) & 0xFF);
                int pi = 0, pb = 0;
                while (pi < no && ki[oi_[pi]] > hk) pi++;
                while (pb < no && kb[ob_[pb]] > hk) pb++;
                int blk = !(combo_mask[c] & others_b);
                double *a = acc + ((size_t)i * NCLS + h) * W;
                if (kind == T_SHOWDOWN) {
                    a[2] += upi[pi]; a[3] += 1;
                    if (blk) { a[0] += upb[pb]; a[1] += 1; }
                } else {
                    int wi = pi == 0 ? i : oi_[0], wb = pb == 0 ? i : ob_[0];
                    a[k + wi] += pi == 0 ? erh[h] : bwi;
                    a[2 * k + 1] += 1;
                    if (blk) { a[wb] += pb == 0 ? erh[h] : bwb; a[2 * k] += 1; }
                }
            }
            (void)others_i;
        }
    }
    for (int i = 0; i < k; i++) {
        if (!need[act[i]]) continue;
        for (int h = 0; h < NCLS; h++) {
            double *a = acc + ((size_t)i * NCLS + h) * W, d = 0;
            if (kind == T_SHOWDOWN) {
                if (a[1] > 0 && a[3] > 0) d = a[0] / a[1] - a[2] / a[3];
            } else {
                double tb2 = 0, vb = 0, ti = 0, vi = 0;
                for (int q = 0; q < k; q++) {
                    tb2 += a[q]; vb += a[q] * ov[(size_t)q * n + act[i]];
                    ti += a[k + q]; vi += a[k + q] * ov[(size_t)q * n + act[i]];
                }
                if (tb2 > 0 && ti > 0) d = vb / tb2 - vi / ti;
            }
            dv[i * NCLS + h] = d;
        }
    }
    for (int j = 0; j < n; j++) {
        df[j] = 0;
        if (!fold_need || isact[j] || !need[j] || nfold <= 0) continue;
        if (kind == T_SHOWDOWN) df[j] = (fb[j] - fi[j]) / nfold;
        else {
            double tb2 = 0, vb = 0, ti = 0, vi = 0;
            for (int q = 0; q < k; q++) {
                tb2 += fwb[q]; vb += fwb[q] * ov[(size_t)q * n + j];
                ti += fwi[q]; vi += fwi[q] * ov[(size_t)q * n + j];
            }
            if (tb2 > 0 && ti > 0) df[j] = vb / tb2 - vi / ti;
        }
    }
}

static void eval_terminal_all(solver_t *S, ctx_t *X, int t, const float *reach, const int *need, double *out, int samples) {
    int n = S->n, k = S->t_k[t], kind = S->t_kind[t];
    const int *act = S->t_act + t * MAXP;
    const int *ipf = S->t_ip + t * MAXP;
    const double *ov = S->outv + S->t_off[t];
    double *M = X->mass;
    int isact[MAXP];
    for (int j = 0; j < n; j++) isact[j] = 0;
    for (int i = 0; i < k; i++) isact[act[i]] = 1;
    for (int j = 0; j < n; j++) opp_mass(reach + j * NCLS, M + j * NCLS);
    /* prod_excl[j] = product of every other player's mass */
    double pre[MAXP + 1][NCLS];
    for (int h = 0; h < NCLS; h++) pre[0][h] = 1.0;
    for (int j = 0; j < n; j++) for (int h = 0; h < NCLS; h++) pre[j + 1][h] = pre[j][h] * M[j * NCLS + h];
    double suf[NCLS];
    for (int h = 0; h < NCLS; h++) suf[h] = 1.0;
    double *prod = X->prod_buf;
    for (int j = n - 1; j >= 0; j--) {
        for (int h = 0; h < NCLS; h++) prod[j * NCLS + h] = pre[j][h] * suf[h];
        for (int h = 0; h < NCLS; h++) suf[h] *= M[j * NCLS + h];
    }
    for (int j = 0; j < n; j++) if (!need[j]) for (int h = 0; h < NCLS; h++) out[j * NCLS + h] = 0;
    if (kind == T_FOLD || k == 1) {
        for (int j = 0; j < n; j++) {
            if (!need[j]) continue;
            double u = ov[j];
            for (int h = 0; h < NCLS; h++) out[j * NCLS + h] = u * prod[j * NCLS + h];
        }
        return;
    }
    if (k == 2) {
        int a = act[0], b = act[1];
        int sd = kind == T_SHOWDOWN;
        for (int side = 0; side < 2; side++) {
            int hero = side ? b : a, vil = side ? a : b;
            if (!need[hero]) continue;
            const float *rv = reach + vil * NCLS;
            int nzv[NCLS], nn = 0;
            for (int v = 0; v < NCLS; v++) if (rv[v] > 0) nzv[nn++] = v;
            double uw = ov[(size_t)side * n + hero], ul = ov[(size_t)(1 - side) * n + hero];
            double ut = sd ? ov[(size_t)2 * n + hero] : 0;
            float (*A1)[NCLS] = sd ? CW : CS[ipf[side] ? 0 : 1];
            for (int h = 0; h < NCLS; h++) {
                double sw = 0, st = 0, sn = 0;
                const float *a1 = A1[h], *ct = CT[h], *cn = CNT[h];
                for (int q = 0; q < nn; q++) {
                    int v = nzv[q];
                    double w = rv[v];
                    sw += a1[v] * w;
                    sn += cn[v] * w;
                    if (sd) st += ct[v] * w;
                }
                double other = 1.0;
                for (int j = 0; j < n; j++) if (j != hero && j != vil) other *= M[j * NCLS + h];
                double sl = sn - sw - st;
                out[hero * NCLS + h] = other * (uw * sw + ul * sl + ut * st) * (1.0 / 1225.0);
            }
        }
        int any_fold = 0;
        for (int j = 0; j < n; j++) if (!isact[j] && need[j]) any_fold = 1;
        if (any_fold) {
            const float *ra = reach + a * NCLS, *rb = reach + b * NCLS;
            int nzb[NCLS], nb = 0;
            for (int y = 0; y < NCLS; y++) if (rb[y] > 0) nzb[nb++] = y;
            double pw = 0, pt = 0, tot = 0;
            float (*A1)[NCLS] = sd ? CW : CS[ipf[0] ? 0 : 1];
            for (int x = 0; x < NCLS; x++) {
                double wa = ra[x];
                if (wa == 0) continue;
                double sw = 0, st = 0, sn = 0;
                for (int q = 0; q < nb; q++) {
                    int y = nzb[q];
                    double wb = rb[y];
                    sn += CNT[x][y] * wb;
                    sw += A1[x][y] * wb;
                    if (sd) st += CT[x][y] * wb;
                }
                double m = wa * cls_ncombo[x];
                pw += m * sw; pt += m * st; tot += m * sn;
            }
            if (tot > 0) { pw /= tot; pt /= tot; }
            double pl = 1 - pw - pt;
            for (int j = 0; j < n; j++) {
                if (isact[j] || !need[j]) continue;
                double e = sd ? pw * ov[j] + pl * ov[n + j] + pt * ov[2 * n + j]
                              : pw * ov[j] + (1 - pw) * ov[n + j];
                for (int h = 0; h < NCLS; h++) out[j * NCLS + h] = e * prod[j * NCLS + h];
            }
        }
        return;
    }
    double *vals = X->mw_vals;
    double fold_ev[MAXP];
    /* reuse this pot's recent per-hand values when every needed player has them */
    float *mc = NULL;
    int *mi = S->mw_iter + (size_t)t * MAXP;
    if (S->mw_every > 1 && S->blk_off[t] >= 0) mc = S->mw_cache + S->mw_off[t];
    if (mc && S->mw_reuse && S->iter > 32 && S->iter % S->mw_every != 0) {
        int ok = 1;
        for (int j = 0; j < n; j++) if (need[j] && mi[j] == 0) ok = 0;
        if (ok) {
            for (int j = 0; j < n; j++) {
                if (!need[j]) continue;
                if (isact[j]) for (int h = 0; h < NCLS; h++) out[j * NCLS + h] = mc[j * NCLS + h] * prod[j * NCLS + h];
                else { double e = mc[(size_t)n * NCLS + j];
                       for (int h = 0; h < NCLS; h++) out[j * NCLS + h] = e * prod[j * NCLS + h]; }
            }
            return;
        }
    }
    if (k <= EXK && S->exact_mw) {
        multiway_exact(S, X, t, reach, need, vals, fold_ev, samples);
        int off = S->blk_off[t];
        if (S->blk_on && off >= 0) {
            float *cv = S->blk + off, *cf = cv + (size_t)k * NCLS;
            if (S->blk_refresh || S->blk_n[t] == 0) {
                double dv[EXK * NCLS], df[MAXP];
                blocker_correction(S, X, t, reach, need, dv, df, S->blk_refresh == 2 ? samples * 4 : S->blk_deals);
                int m = S->blk_n[t] + 1;
                double a = S->blk_refresh == 2 ? 1.0 : 1.0 / (m < 64 ? m : 64);  /* running mean of the last ~64 refreshes */
                for (int i = 0; i < k; i++) {
                    if (!need[act[i]]) continue;
                    for (int h = 0; h < NCLS; h++) cv[i * NCLS + h] += (float)(a * (dv[i * NCLS + h] - cv[i * NCLS + h]));
                }
                for (int j = 0; j < n; j++) if (need[j]) cf[j] += (float)(a * (df[j] - cf[j]));
                if (S->blk_refresh != 2) S->blk_n[t] = m;
            }
            for (int i = 0; i < k; i++) {
                int j = act[i];
                if (!need[j]) continue;
                for (int h = 0; h < NCLS; h++) vals[j * NCLS + h] += cv[i * NCLS + h];
            }
            for (int j = 0; j < n; j++) fold_ev[j] += cf[j];
        }
    } else multiway_all(S, X, t, reach, need, vals, fold_ev, samples * 4);
    if (mc && S->mw_reuse) {
        for (int j = 0; j < n; j++) {
            if (!need[j]) continue;
            if (isact[j]) for (int h = 0; h < NCLS; h++) mc[j * NCLS + h] = (float)vals[j * NCLS + h];
            mc[(size_t)n * NCLS + j] = (float)fold_ev[j];
            mi[j] = S->iter;
        }
    }
    for (int j = 0; j < n; j++) {
        if (!need[j]) continue;
        if (isact[j]) for (int h = 0; h < NCLS; h++) out[j * NCLS + h] = vals[j * NCLS + h] * prod[j * NCLS + h];
        else for (int h = 0; h < NCLS; h++) out[j * NCLS + h] = fold_ev[j] * prod[j * NCLS + h];
    }
}

/* mode: 0 = CFR update, 1 = evaluate average strategy, 2 = best response for everyone */
static void add_task(solver_t *S, int node, const float *reach, const int *need);

/* phase -1: normal recursive traversal (worker threads).
 * phase  0: walk the top of the tree and queue every frontier subtree as a task.
 * phase  1: walk the top again, take each frontier's result from its task and
 *           do the updates for the top nodes. */
static void traverse(solver_t *S, ctx_t *X, int node, int depth, const float *reach, const int *need_in, double *out,
                     int mode, double weight, int samples, int phase) {
    int n = S->n;
    if (phase >= 0 && S->frontier[node]) {
        if (phase == 0) add_task(S, node, reach, need_in);
        else memcpy(out, S->tasks[S->task_pos++].out, sizeof(double) * (size_t)n * NCLS);
        return;
    }
    /* which players still need values: a player with an empty range zeroes everyone else */
    int zcount = 0, zp = -1, need[MAXP];
    for (int j = 0; j < n; j++) if (all_zero(reach + j * NCLS)) { zcount++; zp = j; }
    for (int j = 0; j < n; j++) need[j] = need_in[j] && (zcount == 0 || (zcount == 1 && j == zp));
    int anyneed = 0;
    for (int j = 0; j < n; j++) anyneed |= need[j];
    if (!anyneed) { memset(out, 0, sizeof(double) * (size_t)n * NCLS); return; }
    if (S->type[node] == 1) { eval_terminal_all(S, X, S->term[node], reach, need, out, samples); return; }
    int A = S->nact[node], q = S->player[node], base = S->slot[node];
    float *sig = X->sig_buf + (size_t)depth * MAXA * NCLS;
    double *vals = X->val_buf + (size_t)depth * MAXA * MAXP * NCLS;
    float *child_reach = X->reach_buf + (size_t)depth * MAXP * NCLS;
    cur_strategy(S, node, sig, mode != 0);
    memcpy(child_reach, reach, sizeof(float) * (size_t)n * NCLS);
    float *cq = child_reach + q * NCLS;
    const float *rq = reach + q * NCLS;
    for (int a = 0; a < A; a++) {
        for (int h = 0; h < NCLS; h++) {
            float x = rq[h] * sig[a * NCLS + h];
            cq[h] = x < 1e-9f ? 0 : x;
        }
        traverse(S, X, S->children[S->child0[node] + a], depth + 1, child_reach, need, vals + (size_t)a * MAXP * NCLS,
                 mode, weight, samples, phase);
    }
    if (phase == 0) return;
    const unsigned char *lm = S->lock_mask + (size_t)node * NCLS;
    for (int j = 0; j < n; j++) {
        double *o = out + j * NCLS;
        if (!need[j]) { memset(o, 0, sizeof(double) * NCLS); continue; }
        if (j != q) {
            for (int h = 0; h < NCLS; h++) {
                double v = 0;
                for (int a = 0; a < A; a++) v += vals[((size_t)a * MAXP + j) * NCLS + h];
                o[h] = v;
            }
            continue;
        }
        for (int h = 0; h < NCLS; h++) {
            double v = 0;
            if (mode == 2 && !lm[h]) {
                v = -1e300;
                for (int a = 0; a < A; a++) { double x = vals[((size_t)a * MAXP + q) * NCLS + h]; if (x > v) v = x; }
            } else {
                for (int a = 0; a < A; a++) v += sig[a * NCLS + h] * vals[((size_t)a * MAXP + q) * NCLS + h];
            }
            o[h] = v;
        }
    }
    if (!need[q]) return;
    if (mode == 0) {
        const double *oq = out + q * NCLS;
        /* optional: per-node update scaled up by 1 / (opponents' chance of getting here), so
         * deep, rarely reached nodes are not frozen by regrets from early iterations */
        double scale = 1.0;
        if (S->regret_norm) {
            double pm = 1.0;
            for (int j = 0; j < n; j++) {
                if (j == q) continue;
                const float *rj = reach + j * NCLS;
                double tot = 0;
                for (int h = 0; h < NCLS; h++) tot += rj[h] * cls_ncombo[h];
                pm *= tot / NCOMBO;
            }
            scale = pm > 1e-12 ? 1.0 / pm : 0.0;
        }
        for (int h = 0; h < NCLS; h++) {
            if (lm[h]) {
                for (int a = 0; a < A; a++) S->ssum[(size_t)(base + a) * NCLS + h] += (float)(weight * rq[h] * sig[a * NCLS + h]);
                continue;
            }
            for (int a = 0; a < A; a++) {
                size_t ix = (size_t)(base + a) * NCLS + h;
                S->regret[ix] += (float)(scale * (vals[((size_t)a * MAXP + q) * NCLS + h] - oq[h]));
                S->ssum[ix] += (float)(weight * rq[h] * sig[a * NCLS + h]);
            }
        }
    } else if (mode == 1 && S->ev_out && zcount == 0) {
        double *M = X->mass;
        double prod[NCLS];
        for (int h = 0; h < NCLS; h++) prod[h] = 1.0;
        for (int j = 0; j < n; j++) {
            if (j == q) continue;
            opp_mass(reach + j * NCLS, M + j * NCLS);
            for (int h = 0; h < NCLS; h++) prod[h] *= M[j * NCLS + h];
        }
        for (int a = 0; a < A; a++)
            for (int h = 0; h < NCLS; h++)
                S->ev_out[(size_t)(base + a) * NCLS + h] =
                    prod[h] > 1e-300 ? (float)(vals[((size_t)a * MAXP + q) * NCLS + h] / prod[h]) : NAN;
        for (int h = 0; h < NCLS; h++) S->reach_out[(size_t)node * NCLS + h] = rq[h];
    } else if (mode == 1 && S->ev_out && zcount == 1 && zp == q) {
        /* nobody else reaches this node with the solved strategies, except the
         * acting player's own range is empty: EVs still well defined */
        double *M = X->mass;
        double prod[NCLS];
        for (int h = 0; h < NCLS; h++) prod[h] = 1.0;
        for (int j = 0; j < n; j++) {
            if (j == q) continue;
            opp_mass(reach + j * NCLS, M + j * NCLS);
            for (int h = 0; h < NCLS; h++) prod[h] *= M[j * NCLS + h];
        }
        for (int a = 0; a < A; a++)
            for (int h = 0; h < NCLS; h++)
                S->ev_out[(size_t)(base + a) * NCLS + h] =
                    prod[h] > 1e-300 ? (float)(vals[((size_t)a * MAXP + q) * NCLS + h] / prod[h]) : NAN;
    }
}


/* ------------------------------------------------------------- threading */
static void add_task(solver_t *S, int node, const float *reach, const int *need) {
    if (S->ntasks >= S->cap_tasks) {
        int cap = S->cap_tasks ? S->cap_tasks * 2 : 64;
        S->tasks = (task_t *)realloc(S->tasks, sizeof(task_t) * (size_t)cap);
        S->task_order = (int *)realloc(S->task_order, sizeof(int) * (size_t)cap);
        for (int i = S->cap_tasks; i < cap; i++) {
            S->tasks[i].reach = (float *)malloc(sizeof(float) * MAXP * NCLS);
            S->tasks[i].out = (double *)malloc(sizeof(double) * MAXP * NCLS);
        }
        S->cap_tasks = cap;
    }
    task_t *T = &S->tasks[S->ntasks++];
    T->node = node;
    memcpy(T->reach, reach, sizeof(float) * (size_t)S->n * NCLS);
    for (int j = 0; j < MAXP; j++) T->need[j] = j < S->n ? need[j] : 0;
}

static void mark_frontier(solver_t *S, int node, int limit) {
    if (S->type[node] == 1 || S->subtree[node] <= limit) { S->frontier[node] = 1; return; }
    S->frontier[node] = 0;
    for (int a = 0; a < S->nact[node]; a++) mark_frontier(S, S->children[S->child0[node] + a], limit);
}

/* Use up to `threads` threads (1 = single threaded). */
EXPORT int sv_set_threads(void *ptr, int threads) {
    solver_t *S = (solver_t *)ptr;
    if (threads < 1) threads = 1;
    if (threads > MAXTHREADS) threads = MAXTHREADS;
    while (S->nctx < threads) {
        ctx_t *X = ctx_new(S->seed * 7919u + (uint64_t)S->nctx * 104729u + 1);
        if (!X) break;
        S->ctx[S->nctx++] = X;
    }
    if (S->nctx < 1) return 0;
    S->nthreads = threads < S->nctx ? threads : S->nctx;
    memset(S->frontier, 0, (size_t)S->n_nodes);
    if (S->nthreads == 1) S->frontier[0] = 1;
    else mark_frontier(S, 0, S->n_nodes / (S->nthreads * 8) + 1);
    return S->nthreads;
}

typedef struct { solver_t *S; ctx_t *X; int mode; double weight; int samples; } work_t;

static long next_index(volatile long *p) {
#ifdef _WIN32
    return InterlockedIncrement(p) - 1;
#else
    return __atomic_fetch_add(p, 1, __ATOMIC_SEQ_CST);
#endif
}

static void work_loop(work_t *w) {
    solver_t *S = w->S;
    for (;;) {
        long i = next_index(&S->next_task);
        if (i >= S->ntasks) break;
        task_t *T = &S->tasks[S->task_order[i]];
        traverse(S, w->X, T->node, 0, T->reach, T->need, T->out, w->mode, w->weight, w->samples, -1);
    }
}

#ifdef _WIN32
static DWORD WINAPI thread_main(LPVOID p) { work_loop((work_t *)p); return 0; }
#else
static void *thread_main(void *p) { work_loop((work_t *)p); return NULL; }
#endif

static solver_t *sort_ctx;
static int by_size(const void *a, const void *b) {
    int x = sort_ctx->subtree[sort_ctx->tasks[*(const int *)a].node];
    int y = sort_ctx->subtree[sort_ctx->tasks[*(const int *)b].node];
    return y - x;
}

/* one full traversal from the root, split over the threads */
static void run_pass(solver_t *S, const float *reach, const int *need, double *out, int mode, double weight, int samples) {
    ctx_t *X0 = S->ctx[0];
    if (S->nthreads <= 1) {
        traverse(S, X0, 0, 0, reach, need, out, mode, weight, samples, -1);
        return;
    }
    S->ntasks = 0;
    traverse(S, X0, 0, 0, reach, need, out, mode, weight, samples, 0);
    for (int i = 0; i < S->ntasks; i++) S->task_order[i] = i;
    sort_ctx = S;
    qsort(S->task_order, (size_t)S->ntasks, sizeof(int), by_size);
    S->next_task = 0;
    int nt = S->nthreads;
    work_t w[MAXTHREADS];
    for (int i = 0; i < nt; i++) { w[i].S = S; w[i].X = S->ctx[i]; w[i].mode = mode; w[i].weight = weight; w[i].samples = samples; }
#ifdef _WIN32
    HANDLE th[MAXTHREADS];
    for (int i = 1; i < nt; i++) th[i] = CreateThread(NULL, 0, thread_main, &w[i], 0, NULL);
    work_loop(&w[0]);
    for (int i = 1; i < nt; i++) if (th[i]) { WaitForSingleObject(th[i], INFINITE); CloseHandle(th[i]); }
#else
    pthread_t th[MAXTHREADS];
    int started[MAXTHREADS];
    for (int i = 1; i < nt; i++) started[i] = pthread_create(&th[i], NULL, thread_main, &w[i]) == 0;
    work_loop(&w[0]);
    for (int i = 1; i < nt; i++) if (started[i]) pthread_join(th[i], NULL);
#endif
    S->task_pos = 0;
    traverse(S, X0, 0, 0, reach, need, out, mode, weight, samples, 1);
}

static void discount_all(solver_t *S, int t) {
    double ta = pow((double)t, S->dcfr_alpha), tb = pow((double)t, S->dcfr_beta);
    float pos = (float)(ta / (ta + 1.0)), neg = (float)(tb / (tb + 1.0));
    size_t cnt = (size_t)S->n_slots * NCLS;
    float *r = S->regret;
    for (size_t i = 0; i < cnt; i++) r[i] *= r[i] > 0 ? pos : neg;
    if (S->warm) {
        float d = S->warm_decay;
        for (size_t i = 0; i < cnt; i++) S->warm[i] *= d;
    }
}

/* Runs up to `iters` DCFR iterations; stops early when *stop becomes nonzero. */
EXPORT int sv_run(void *ptr, int iters, volatile int *stop) {
    solver_t *S = (solver_t *)ptr;
    if (S->nctx == 0 && !sv_set_threads(S, 1)) return 0;
    int n = S->n, done = 0;
    float *reach = (float *)malloc(sizeof(float) * MAXP * NCLS);
    double *out = (double *)malloc(sizeof(double) * MAXP * NCLS);
    int need[MAXP];
    for (int j = 0; j < MAXP; j++) need[j] = 1;
    for (int it = 0; it < iters; it++) {
        if (stop && *stop) break;
        S->iter++;
        double t = S->iter;
        discount_all(S, S->iter);
        S->blk_refresh = S->iter <= 16 || S->iter % (S->iter <= 128 ? 4 : S->blk_every) == 0;
        S->mw_reuse = 1;
        for (int i = 0; i < n * NCLS; i++) reach[i] = 1.0f;
        run_pass(S, reach, need, out, 0, pow(t, S->dcfr_gamma), S->samples);
        S->blk_refresh = 0;
        S->mw_reuse = 0;
        if (S->iter % 64 == 0) {
            float mx = 0;
            for (size_t i = 0; i < (size_t)S->n_slots * NCLS; i++) if (S->ssum[i] > mx) mx = S->ssum[i];
            if (mx > 1e30f) for (size_t i = 0; i < (size_t)S->n_slots * NCLS; i++) S->ssum[i] *= 1e-20f;
        }
        done++;
    }
    free(reach); free(out);
    return done;
}

/* Average strategy (nact x 169 per decision node, laid out by slot), action
 * EVs for the acting player (same layout), the acting player's reach per node
 * (n_nodes x 169), and per player: EV of the average strategy and of a best
 * response at the root (expected over all dealt hands). */
EXPORT void sv_evaluate(void *ptr, int samples, float *strat_out, float *ev_out, float *reach_out,
                        double *root_ev, double *br_ev) {
    solver_t *S = (solver_t *)ptr;
    if (S->nctx == 0 && !sv_set_threads(S, 1)) return;
    int n = S->n;
    float sig[MAXA * NCLS];
    for (int node = 0; node < S->n_nodes; node++) {
        if (S->type[node] != 0) continue;
        cur_strategy(S, node, sig, 1);
        memcpy(strat_out + (size_t)S->slot[node] * NCLS, sig, sizeof(float) * (size_t)S->nact[node] * NCLS);
    }
    float *reach = (float *)malloc(sizeof(float) * MAXP * NCLS);
    double *out = (double *)malloc(sizeof(double) * MAXP * NCLS);
    int need[MAXP];
    for (int j = 0; j < MAXP; j++) need[j] = 1;
    S->ev_out = ev_out; S->reach_out = reach_out;
    for (int i = 0; i < n * NCLS; i++) reach[i] = 1.0f;
    S->blk_refresh = 0;  /* use the averaged corrections (they match the averaged strategy best) */
    run_pass(S, reach, need, out, 1, 0, samples);
    for (int p = 0; p < n; p++) {
        double e = 0;
        for (int h = 0; h < NCLS; h++) e += out[p * NCLS + h] * cls_ncombo[h];
        if (root_ev) root_ev[p] = e / NCOMBO;
    }
    S->ev_out = NULL; S->reach_out = NULL;
    if (br_ev) {
        for (int i = 0; i < n * NCLS; i++) reach[i] = 1.0f;
        run_pass(S, reach, need, out, 2, 0, samples);
        for (int p = 0; p < n; p++) {
            double e = 0;
            for (int h = 0; h < NCLS; h++) e += out[p * NCLS + h] * cls_ncombo[h];
            br_ev[p] = e / NCOMBO;
        }
    }
    free(reach); free(out);
}


/* Debug: values of one multiway terminal for given ranges.  mode 0 exact (no
 * blockers), 1 Monte Carlo with blockers, 2 the blocker correction only. */
EXPORT void sv_debug_terminal(void *ptr, int t, const float *reach, int mode, int samples, double *out) {
    solver_t *S = (solver_t *)ptr;
    if (S->nctx == 0) sv_set_threads(S, 1);
    ctx_t *X = S->ctx[0];
    int n = S->n, k = S->t_k[t], need[MAXP];
    for (int j = 0; j < MAXP; j++) need[j] = j < n;
    double fold_ev[MAXP];
    memset(out, 0, sizeof(double) * (size_t)n * NCLS);
    if (mode == 0) multiway_exact(S, X, t, reach, need, out, fold_ev, samples);
    else if (mode == 1) multiway_all(S, X, t, reach, need, out, fold_ev, samples);
    else {
        double dv[EXK * NCLS], df[MAXP];
        blocker_correction(S, X, t, reach, need, dv, df, samples);
        const int *act = S->t_act + t * MAXP;
        for (int i = 0; i < k; i++) for (int h = 0; h < NCLS; h++) out[act[i] * NCLS + h] = dv[i * NCLS + h];
    }
}

EXPORT int sv_iterations(void *p) { return ((solver_t *)p)->iter; }

/* Warm starts: copy the regrets out of a solve, or into one (n_slots x 169 floats). */
EXPORT void sv_get_regrets(void *p, float *out) {
    solver_t *S = (solver_t *)p;
    memcpy(out, S->regret, sizeof(float) * (size_t)S->n_slots * NCLS);
}

/* Restore a saved solve: regrets and average strategy (strategy sums, any scale). */
EXPORT void sv_set_state(void *p, const float *regret, const float *ssum, int iter0) {
    solver_t *S = (solver_t *)p;
    free(S->warm);
    S->warm = NULL;
    memcpy(S->regret, regret, sizeof(float) * (size_t)S->n_slots * NCLS);
    memcpy(S->ssum, ssum, sizeof(float) * (size_t)S->n_slots * NCLS);
    S->iter = iter0;
}

EXPORT void sv_get_ssum(void *p, float *out) {
    solver_t *S = (solver_t *)p;
    memcpy(out, S->ssum, sizeof(float) * (size_t)S->n_slots * NCLS);
}

/* Warm start that fades: `in` is added to the regrets when picking strategies and is
 * multiplied by `decay` every iteration.  decay <= 0 removes it. */
EXPORT void sv_set_warm(void *p, const float *in, float decay, int iter0) {
    solver_t *S = (solver_t *)p;
    free(S->warm);
    S->warm = NULL;
    memset(S->regret, 0, sizeof(float) * (size_t)S->n_slots * NCLS);
    memset(S->ssum, 0, sizeof(float) * (size_t)S->n_slots * NCLS);
    S->iter = iter0;
    if (decay <= 0 || !in) return;
    S->warm = (float *)malloc(sizeof(float) * (size_t)S->n_slots * NCLS);
    memcpy(S->warm, in, sizeof(float) * (size_t)S->n_slots * NCLS);
    S->warm_decay = decay;
}

/* iter0: iteration count to continue from (sets how strongly DCFR discounts what follows). */
EXPORT void sv_set_regrets(void *p, const float *in, int iter0) {
    solver_t *S = (solver_t *)p;
    memcpy(S->regret, in, sizeof(float) * (size_t)S->n_slots * NCLS);
    memset(S->ssum, 0, sizeof(float) * (size_t)S->n_slots * NCLS);
    S->iter = iter0;
}
