/* IEEE binary128 kernels for Phazer.

   Samples are IEEE binary128 (__float128, 113-bit significand), not
   x86 extended precision. NumPy has no dtype for this format, so the
   buffers are raw 16-byte values. Every cast to double happens here.
   Arithmetic is software emulation from libgcc; libquadmath supplies
   the transcendental functions. Do not build with -ffast-math.
*/

#include <quadmath.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef __float128 __attribute__((__may_alias__)) qf;

typedef struct {
    qf re;
    qf im;
} qc;

_Static_assert(sizeof(qf) == 16, "IEEE binary128 must be 16 bytes");
_Static_assert(sizeof(qc) == 32, "complex binary128 must be two binary128s");
_Static_assert(FLT128_MANT_DIG == 113, "expected a 113-bit binary128 significand");

enum { IIR_MAX_SECTIONS = 32 };

static qf q_load(const void *p)
{
    qf v;
    memcpy(&v, p, sizeof v);
    return v;
}

static void q_store(void *p, qf v)
{
    memcpy(p, &v, sizeof v);
}

static qc qc_load(const void *p)
{
    qc v;
    memcpy(&v, p, sizeof v);
    return v;
}

static void qc_store(void *p, qc v)
{
    memcpy(p, &v, sizeof v);
}

static qf pi_q(void)
{
    static qf pi;
    static int ready;
    if (!ready) {
        pi = acosq(-1.0Q);
        ready = 1;
    }
    return pi;
}

static qc cq(qf re, qf im)
{
    qc v;
    v.re = re;
    v.im = im;
    return v;
}

static qc c_add(qc a, qc b)
{
    return cq(a.re + b.re, a.im + b.im);
}

static qc c_sub(qc a, qc b)
{
    return cq(a.re - b.re, a.im - b.im);
}

static qc c_mul(qc a, qc b)
{
    return cq(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}

static qc c_scale(qc a, qf k)
{
    return cq(a.re * k, a.im * k);
}

static qc c_conj(qc a)
{
    return cq(a.re, -a.im);
}

static qc c_div(qc a, qc b)
{
    qf den = b.re * b.re + b.im * b.im;
    return cq((a.re * b.re + a.im * b.im) / den, (a.im * b.re - a.re * b.im) / den);
}

static int stopped(volatile int *cancel)
{
    return cancel != NULL && *cancel != 0;
}

static void mark(volatile uint64_t *done, uint64_t value)
{
    if (done != NULL)
        *done = value;
}

int quad_mant_dig(void)
{
    return FLT128_MANT_DIG;
}

/* ulp(2^112) is 1, so the last bit of a 113-bit significand is visible.
   An 80-bit long double collapses 2^112 + 1. */
int quad_holds_113(void)
{
    volatile qf one = 1.0Q;
    qf a = ldexpq(one, 112);
    return (a + one) != a;
}

void quad_one_bytes(unsigned char out[16])
{
    qf one = 1.0Q;
    memcpy(out, &one, 16);
}

void q_set_f64(void *dst, double x)
{
    q_store(dst, (qf)x);
}

double q_get_f64(const void *src)
{
    return (double)q_load(src);
}

void q_copy(void *dst, const void *src)
{
    q_store(dst, q_load(src));
}

void q_add(void *dst, const void *a, const void *b)
{
    q_store(dst, q_load(a) + q_load(b));
}

void q_sub(void *dst, const void *a, const void *b)
{
    q_store(dst, q_load(a) - q_load(b));
}

void q_mul(void *dst, const void *a, const void *b)
{
    q_store(dst, q_load(a) * q_load(b));
}

void q_div(void *dst, const void *a, const void *b)
{
    q_store(dst, q_load(a) / q_load(b));
}

void q_neg(void *dst, const void *a)
{
    q_store(dst, -q_load(a));
}

void q_abs(void *dst, const void *a)
{
    q_store(dst, fabsq(q_load(a)));
}

void q_sin(void *dst, const void *a)
{
    q_store(dst, sinq(q_load(a)));
}

void q_cos(void *dst, const void *a)
{
    q_store(dst, cosq(q_load(a)));
}

void q_tan(void *dst, const void *a)
{
    q_store(dst, tanq(q_load(a)));
}

void q_acos(void *dst, const void *a)
{
    q_store(dst, acosq(q_load(a)));
}

void q_pow(void *dst, const void *a, const void *b)
{
    q_store(dst, powq(q_load(a), q_load(b)));
}

int q_cmp(const void *a, const void *b)
{
    qf x = q_load(a);
    qf y = q_load(b);
    if (x < y)
        return -1;
    if (x > y)
        return 1;
    return 0;
}

void q_format(const void *src, char *buf, int n)
{
    quadmath_snprintf(buf, (size_t)n, "%.34Qe", q_load(src));
}

void qc_set(void *dst, const void *re, const void *im)
{
    qc_store(dst, cq(q_load(re), q_load(im)));
}

void qc_copy(void *dst, const void *src)
{
    qc_store(dst, qc_load(src));
}

void qc_real(void *dst, const void *src)
{
    q_store(dst, qc_load(src).re);
}

void qc_imag(void *dst, const void *src)
{
    q_store(dst, qc_load(src).im);
}

void qc_neg(void *dst, const void *a)
{
    qc v = qc_load(a);
    qc_store(dst, cq(-v.re, -v.im));
}

void qc_conj(void *dst, const void *a)
{
    qc_store(dst, c_conj(qc_load(a)));
}

void qc_add(void *dst, const void *a, const void *b)
{
    qc_store(dst, c_add(qc_load(a), qc_load(b)));
}

void qc_sub(void *dst, const void *a, const void *b)
{
    qc_store(dst, c_sub(qc_load(a), qc_load(b)));
}

void qc_mul(void *dst, const void *a, const void *b)
{
    qc_store(dst, c_mul(qc_load(a), qc_load(b)));
}

void qc_div(void *dst, const void *a, const void *b)
{
    qc_store(dst, c_div(qc_load(a), qc_load(b)));
}

void qc_scale(void *dst, const void *a, const void *k)
{
    qc_store(dst, c_scale(qc_load(a), q_load(k)));
}

void f64_to_quad(const double *src, void *dst, uint64_t n)
{
    qf *out = dst;
    uint64_t i;
    for (i = 0; i < n; i++)
        out[i] = (qf)src[i];
}

void quad_to_f64(const void *src, double *dst, uint64_t n)
{
    const qf *in = src;
    uint64_t i;
    for (i = 0; i < n; i++)
        dst[i] = (double)in[i];
}

/* dst[i] = 2*src[0] - src[edge - i], i = 0..edge-1.
   That is src[edge], src[edge-1], ..., src[1] reflected about src[0]. */
void q_odd_left(const void *src, uint64_t edge, void *dst)
{
    const qf *x = src;
    qf *y = dst;
    qf twice = x[0] + x[0];
    uint64_t i;
    for (i = 0; i < edge; i++)
        y[i] = twice - x[edge - i];
}

/* dst[i] = 2*src[n-1] - src[n-2-i]. */
void q_odd_right(const void *src, uint64_t n, uint64_t edge, void *dst)
{
    const qf *x = src;
    qf *y = dst;
    qf twice = x[n - 1] + x[n - 1];
    uint64_t i;
    for (i = 0; i < edge; i++)
        y[i] = twice - x[n - 2 - i];
}

void q_scale_array(void *dst, const void *src, uint64_t n, const void *k)
{
    qf scale = q_load(k);
    qf *out = dst;
    const qf *in = src;
    uint64_t i;
    for (i = 0; i < n; i++)
        out[i] = in[i] * scale;
}

/* Raised cosine from a onto b. m == 1 keeps a, matching linspace(0, 1, 1). */
void q_crossfade(void *dst, const void *a, const void *b, uint64_t m)
{
    qf *out = dst;
    const qf *aa = a;
    const qf *bb = b;
    qf pi;
    qf denom;
    uint64_t i;

    if (m == 0)
        return;
    if (m == 1) {
        out[0] = aa[0];
        return;
    }
    pi = pi_q();
    denom = (qf)(m - 1);
    for (i = 0; i < m; i++) {
        qf ramp = (qf)i / denom;
        qf w = (1.0Q - cosq(pi * ramp)) * 0.5Q;
        out[i] = aa[i] * (1.0Q - w) + bb[i] * w;
    }
}

int i16_to_volts(
    const int16_t *codes,
    qf *volts,
    uint64_t n,
    double sample_offset,
    double sample_resolution,
    double input_range_mv,
    double dc_offset_mv,
    volatile uint64_t *done,
    volatile int *cancel)
{
    const qf scale = (qf)input_range_mv / 2000.0Q;
    const qf dc = (qf)dc_offset_mv / 1000.0Q;
    const qf inv_res = 1.0Q / (qf)sample_resolution;
    const qf offset = (qf)sample_offset;
    const uint64_t step = 1048576ULL;
    uint64_t i = 0;

    mark(done, 0);
    while (i < n) {
        uint64_t end;
        uint64_t j;
        if (stopped(cancel))
            return 1;
        end = i + step;
        if (end > n)
            end = n;
        for (j = i; j < end; j++)
            volts[j] = ((offset - (qf)codes[j]) * inv_res) * scale + dc;
        i = end;
        mark(done, i);
    }
    return 0;
}

/* Direct-form II transposed. sos rows are b0,b1,b2,a0,a1,a2.
   x and y may alias. zi is nsec*2 and is updated. NULL zi starts at rest.
   Returns 0, 1 if cancelled, 2 if nsec is out of range. */
int sosfilt_q(
    const qf *sos,
    int nsec,
    qf *zi,
    const qf *x,
    qf *y,
    uint64_t n,
    volatile uint64_t *done,
    volatile int *cancel)
{
    qf zstack[IIR_MAX_SECTIONS * 2];
    qf b0[IIR_MAX_SECTIONS];
    qf b1[IIR_MAX_SECTIONS];
    qf b2[IIR_MAX_SECTIONS];
    qf a1[IIR_MAX_SECTIONS];
    qf a2[IIR_MAX_SECTIONS];
    qf *z;
    int s;
    uint64_t i;
    const uint64_t step = 262144ULL;

    if (nsec < 1 || nsec > IIR_MAX_SECTIONS)
        return 2;
    z = zi;
    if (z == NULL) {
        for (s = 0; s < nsec * 2; s++)
            zstack[s] = 0.0Q;
        z = zstack;
    }
    for (s = 0; s < nsec; s++) {
        const qf *c = sos + (ptrdiff_t)s * 6;
        qf a0 = c[3];
        if (a0 == 0.0Q)
            a0 = 1.0Q;
        b0[s] = c[0] / a0;
        b1[s] = c[1] / a0;
        b2[s] = c[2] / a0;
        a1[s] = c[4] / a0;
        a2[s] = c[5] / a0;
    }

    mark(done, 0);
    i = 0;
    while (i < n) {
        uint64_t end;
        uint64_t j;
        if (stopped(cancel))
            return 1;
        end = i + step;
        if (end > n)
            end = n;
        for (j = i; j < end; j++) {
            qf v = x[j];
            for (s = 0; s < nsec; s++) {
                qf yv = b0[s] * v + z[s * 2];
                z[s * 2] = b1[s] * v - a1[s] * yv + z[s * 2 + 1];
                z[s * 2 + 1] = b2[s] * v - a2[s] * yv;
                v = yv;
            }
            y[j] = v;
        }
        i = end;
        mark(done, i);
    }
    return 0;
}

void reverse_q(qf *x, uint64_t n)
{
    uint64_t a = 0;
    uint64_t b = n;
    while (a + 1 < b) {
        qf t;
        b--;
        t = x[a];
        x[a] = x[b];
        x[b] = t;
        a++;
    }
}

/* Min/max decimation. out_x receives indices from 0 of this slice.
   Volts are cast to IEEE binary64 here, for the plot only. */
uint64_t minmax_decimate_q(
    const qf *y,
    uint64_t n,
    uint64_t max_points,
    double *out_x,
    double *out_y)
{
    uint64_t n_bins;
    uint64_t bin_len;
    uint64_t rem;
    uint64_t start;
    uint64_t b;
    uint64_t w;

    if (y == NULL || n == 0 || max_points < 2 || out_x == NULL || out_y == NULL)
        return 0;
    if (n <= max_points) {
        uint64_t i;
        for (i = 0; i < n; i++) {
            out_x[i] = (double)i;
            out_y[i] = (double)y[i];
        }
        return n;
    }

    n_bins = max_points / 2;
    if (n_bins < 1)
        n_bins = 1;
    bin_len = n / n_bins;
    rem = n - bin_len * n_bins;
    start = 0;
    w = 0;
    for (b = 0; b < n_bins; b++) {
        uint64_t len = bin_len + ((b + 1 == n_bins) ? rem : 0);
        uint64_t end = start + len;
        uint64_t i_min = start;
        uint64_t i_max = start;
        uint64_t first;
        uint64_t second;
        uint64_t i;
        qf v_min;
        qf v_max;

        if (len == 0)
            continue;
        v_min = y[start];
        v_max = y[start];
        for (i = start + 1; i < end; i++) {
            qf v = y[i];
            if (v < v_min) {
                v_min = v;
                i_min = i;
            }
            if (v > v_max) {
                v_max = v;
                i_max = i;
            }
        }
        if (i_min <= i_max) {
            first = i_min;
            second = i_max;
        } else {
            first = i_max;
            second = i_min;
        }
        out_x[w] = (double)first;
        out_y[w] = (double)y[first];
        w++;
        out_x[w] = (double)second;
        out_y[w] = (double)y[second];
        w++;
        start = end;
    }
    return w;
}

static int is_pow2(uint64_t n)
{
    return n != 0 && (n & (n - 1)) == 0;
}

static uint64_t next_pow2(uint64_t x)
{
    uint64_t p = 1;
    if (x == 0)
        return 1;
    while (p < x) {
        if (p > (UINT64_MAX >> 1))
            return 0;
        p <<= 1;
    }
    return p;
}

/* In-place radix-2 DFT. sign -1 matches NumPy (e^{-2πik/n}). n is a power of two. */
static int fft_pow2(qc *a, uint64_t n, int sign, volatile int *cancel)
{
    uint64_t i;
    uint64_t j = 0;
    uint64_t len;

    if (n <= 1)
        return 0;
    for (i = 1; i < n; i++) {
        uint64_t bit = n >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j) {
            qc t = a[i];
            a[i] = a[j];
            a[j] = t;
        }
    }
    for (len = 2; len <= n; len <<= 1) {
        qf ang = (qf)sign * 2.0Q * pi_q() / (qf)len;
        qc wlen = cq(cosq(ang), sinq(ang));
        uint64_t half = len >> 1;
        if (stopped(cancel))
            return 1;
        for (i = 0; i < n; i += len) {
            qc w = cq(1.0Q, 0.0Q);
            for (j = 0; j < half; j++) {
                qc u = a[i + j];
                qc v = c_mul(a[i + j + half], w);
                a[i + j] = c_add(u, v);
                a[i + j + half] = c_sub(u, v);
                w = c_mul(w, wlen);
            }
        }
    }
    return 0;
}

/* Forward DFT of any length. Powers of two use radix-2; the rest use Bluestein. */
static int dft_forward(qc *x, uint64_t n, volatile int *cancel)
{
    uint64_t m;
    uint64_t k;
    qc *a;
    qc *b;
    int rc;
    qf inv;

    if (n <= 1)
        return 0;
    if (is_pow2(n))
        return fft_pow2(x, n, -1, cancel);

    m = next_pow2(2 * n - 1);
    if (m == 0)
        return 3;
    a = calloc(m, sizeof(qc));
    b = calloc(m, sizeof(qc));
    if (a == NULL || b == NULL) {
        free(a);
        free(b);
        return 3;
    }
    for (k = 0; k < n; k++) {
        qf ang = -pi_q() * (qf)k * (qf)k / (qf)n;
        qf twopi = pi_q() * 2.0Q;
        qc w;
        ang = fmodq(ang, twopi);
        w = cq(cosq(ang), sinq(ang));
        a[k] = c_mul(x[k], w);
        b[k] = c_conj(w);
    }
    for (k = 1; k < n; k++)
        b[m - k] = b[k];

    rc = fft_pow2(a, m, -1, cancel);
    if (rc == 0)
        rc = fft_pow2(b, m, -1, cancel);
    if (rc == 0) {
        for (k = 0; k < m; k++)
            a[k] = c_mul(a[k], b[k]);
        for (k = 0; k < m; k++)
            a[k].im = -a[k].im;
        rc = fft_pow2(a, m, -1, cancel);
    }
    if (rc == 0) {
        inv = 1.0Q / (qf)m;
        for (k = 0; k < m; k++) {
            a[k].re *= inv;
            a[k].im = -a[k].im * inv;
        }
        for (k = 0; k < n; k++) {
            qf ang = -pi_q() * (qf)k * (qf)k / (qf)n;
            qf twopi = pi_q() * 2.0Q;
            qc w;
            ang = fmodq(ang, twopi);
            w = cq(cosq(ang), sinq(ang));
            x[k] = c_mul(a[k], w);
        }
    }
    free(a);
    free(b);
    return rc;
}

static int dft_inverse(qc *a, uint64_t n, volatile int *cancel)
{
    uint64_t i;
    qf inv;
    int rc;

    if (n <= 1)
        return 0;
    for (i = 0; i < n; i++)
        a[i].im = -a[i].im;
    rc = dft_forward(a, n, cancel);
    if (rc)
        return rc;
    inv = 1.0Q / (qf)n;
    for (i = 0; i < n; i++) {
        a[i].re *= inv;
        a[i].im = -a[i].im * inv;
    }
    return 0;
}

/* data is n complex samples, real then imag, each binary128. inverse includes /n. */
int dft_q(void *data, uint64_t n, int inverse, volatile int *cancel)
{
    qc *a = data;
    if (n == 0)
        return 0;
    if (inverse)
        return dft_inverse(a, n, cancel);
    return dft_forward(a, n, cancel);
}

/* Magnitude of the analytic signal. src is fully read before dst is written. */
int hilbert_magnitude(const void *src, void *dst, uint64_t n, volatile int *cancel)
{
    const qf *in = src;
    qf *out = dst;
    qc *X;
    uint64_t i;
    int rc;

    if (n == 0)
        return 0;
    X = malloc(n * sizeof(qc));
    if (X == NULL)
        return 3;
    for (i = 0; i < n; i++) {
        X[i].re = in[i];
        X[i].im = 0.0Q;
    }
    rc = dft_forward(X, n, cancel);
    if (rc == 0) {
        if ((n & 1ULL) == 0) {
            uint64_t half = n >> 1;
            for (i = 1; i < half; i++) {
                X[i].re *= 2.0Q;
                X[i].im *= 2.0Q;
            }
            for (i = half + 1; i < n; i++)
                X[i] = cq(0.0Q, 0.0Q);
        } else {
            uint64_t half = n >> 1;
            for (i = 1; i <= half; i++) {
                X[i].re *= 2.0Q;
                X[i].im *= 2.0Q;
            }
            for (i = half + 1; i < n; i++)
                X[i] = cq(0.0Q, 0.0Q);
        }
        rc = dft_inverse(X, n, cancel);
    }
    if (rc == 0) {
        for (i = 0; i < n; i++)
            out[i] = hypotq(X[i].re, X[i].im);
    }
    free(X);
    return rc;
}
