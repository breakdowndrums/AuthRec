/*
 * How two lenses' pictures of the same view lie to each other (stab/LensMatch.kt has the why and
 * the terms). In C because it runs on every frame of a lens change: in Kotlin, in a debug build, one
 * comparison took the phone longer than the change itself, and most were given up (2026-12-22).
 */
#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

enum { W = 128, H = 96, GX = 7, GY = 5, REACH = 6, PATCH_X = 15, PATCH_Y = 14 };
#define GOOD 0.45f

/* The picture less its surroundings' average (r pixels around): lenses differ in brightness and shading. */
static void edges(const float *p, int w, int h, int r, float *out) {
    static _Thread_local double sum[(W + 1) * (H + 1)];
    for (int x = 0; x <= w; x++) sum[x] = 0;
    for (int y = 0; y < h; y++) {
        double line = 0;
        sum[(y + 1) * (w + 1)] = 0;
        for (int x = 0; x < w; x++) {
            line += p[y * w + x];
            sum[(y + 1) * (w + 1) + x + 1] = sum[y * (w + 1) + x + 1] + line;
        }
    }
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        int x0 = x - r < 0 ? 0 : x - r, x1 = x + r + 1 > w ? w : x + r + 1;
        int y0 = y - r < 0 ? 0 : y - r, y1 = y + r + 1 > h ? h : y + r + 1;
        double mean = (sum[y1 * (w + 1) + x1] - sum[y0 * (w + 1) + x1] - sum[y1 * (w + 1) + x0] + sum[y0 * (w + 1) + x0]) / ((x1 - x0) * (y1 - y0));
        out[y * w + x] = (float) (p[y * w + x] - mean);
    }
}

static void half(const float *p, int w, int h, float *out) {
    for (int y = 0; y < h / 2; y++) for (int x = 0; x < w / 2; x++) {
        const float *q = p + 2 * y * w + 2 * x;
        out[y * (w / 2) + x] = (q[0] + q[1] + q[w] + q[w + 1]) / 4;
    }
}

/* Correlation of a with b taken s times as large and (dx, dy) pixels on, every step-th pixel where both reach. */
static float alike(const float *a, const float *b, int w, int h, float s, float dx, float dy, int step) {
    float ab = 0, aa = 1e-6f, bb = 1e-6f;
    int n = 0;
    const float cx = (w - 1) / 2.f, cy = (h - 1) / 2.f;
    for (int y = 0; y < h; y += step) {
        float v = cy + (y - cy) * s + dy;
        int iv = (int) floorf(v);
        if (iv < 0 || iv > h - 2) continue;
        float fv = v - iv;
        const float *r0 = b + iv * w, *r1 = r0 + w;
        for (int x = 0; x < w; x += step) {
            float u = cx + (x - cx) * s + dx;
            int iu = (int) floorf(u);
            if (iu < 0 || iu > w - 2) continue;
            float fu = u - iu;
            float q = (r0[iu] * (1 - fu) + r0[iu + 1] * fu) * (1 - fv) + (r1[iu] * (1 - fu) + r1[iu + 1] * fu) * fv;
            float p = a[y * w + x];
            ab += p * q; aa += p * p; bb += q * q;
            n++;
        }
    }
    return n < w * h / (step * step) / 2 ? -1 : ab / sqrtf(aa * bb);
}

static float peak(float l, float m, float r) {
    float c = l - 2 * m + r;
    if (c >= -1e-6f) return 0;
    float p = (l - r) / (2 * c);
    return p < -0.5f ? -0.5f : p > 0.5f ? 0.5f : p;
}

typedef struct { float dx, dy, scale, score; } offset; /* dx, dy in pixels here */

/* The last pixels, and what lies between them. */
static bool settle(const float *a, const float *b, offset *o, int around) {
    float best = -1, bx = o->dx, by = o->dy, scale = o->scale;
    for (int y = -around; y <= around; y++) for (int x = -around; x <= around; x++) {
        float c = alike(a, b, W, H, o->scale, o->dx + x, o->dy + y, 1);
        if (c > best) { best = c; bx = o->dx + x; by = o->dy + y; }
    }
    if (best < GOOD) return false;
    /* The size: up the slope as far as it goes, then between the steps (left at the first step it was up to 1.5 % off, a
       visible jump at a change of lens; 2026-12-22). */
    const float ds = 0.006f;
    for (int turn = 0; turn < 2; turn++) {
        float l = alike(a, b, W, H, scale - ds, bx, by, 1), r = alike(a, b, W, H, scale + ds, bx, by, 1);
        for (int n = 0; n < 5 && (l > best || r > best); n++) {
            if (r > l) { scale += ds; l = best; best = r; r = alike(a, b, W, H, scale + ds, bx, by, 1); }
            else { scale -= ds; r = best; best = l; l = alike(a, b, W, H, scale - ds, bx, by, 1); }
        }
        if (turn == 1) { scale += peak(l, best, r) * ds; break; }
        /* Another size can want another place. */
        float cx = bx, cy = by;
        for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
            if (!x && !y) continue;
            float c = alike(a, b, W, H, scale, cx + x, cy + y, 1);
            if (c > best) { best = c; bx = cx + x; by = cy + y; }
        }
    }
    best = alike(a, b, W, H, scale, bx, by, 1);
    float fx = peak(alike(a, b, W, H, scale, bx - 1, by, 1), best, alike(a, b, W, H, scale, bx + 1, by, 1));
    float fy = peak(alike(a, b, W, H, scale, bx, by - 1, 1), best, alike(a, b, W, H, scale, bx, by + 1, 1));
    *o = (offset) { bx + fx, by + fy, scale, best };
    return true;
}

/* From nothing: up to a sixth of the picture apart, up to 8 % larger or smaller. */
static bool find(const float *first, const float *second, const float *a, const float *b, offset *o) {
    float f2[W * H / 4], s2[W * H / 4], f4[W * H / 16], s4[W * H / 16];
    float a2[W * H / 4], b2[W * H / 4], a4[W * H / 16], b4[W * H / 16];
    half(first, W, H, f2); half(second, W, H, s2);
    half(f2, W / 2, H / 2, f4); half(s2, W / 2, H / 2, s4);
    edges(f2, W / 2, H / 2, 4, a2); edges(s2, W / 2, H / 2, 4, b2);
    edges(f4, W / 4, H / 4, 3, a4); edges(s4, W / 4, H / 4, 3, b4);
    /* A quarter size: the few best places of each size, looked at again at half size. */
    offset best = { 0, 0, 1, -1 };
    for (int s = -4; s <= 4; s++) {
        float scale = 1 + s * 0.02f;
        offset top[3] = { { 0, 0, scale, -1 }, { 0, 0, scale, -1 }, { 0, 0, scale, -1 } };
        for (int y = -5; y <= 5; y++) for (int x = -6; x <= 6; x++) {
            float c = alike(a4, b4, W / 4, H / 4, scale, x, y, 1);
            for (int k = 0; k < 3; k++) if (c > top[k].score) {
                for (int j = 2; j > k; j--) top[j] = top[j - 1];
                top[k] = (offset) { x, y, scale, c };
                break;
            }
        }
        for (int k = 0; k < 3; k++) if (top[k].score > 0) for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
            float c = alike(a2, b2, W / 2, H / 2, scale, top[k].dx * 2 + x, top[k].dy * 2 + y, 2);
            if (c > best.score) best = (offset) { top[k].dx * 2 + x, top[k].dy * 2 + y, scale, c };
        }
    }
    if (fabsf(best.dx) > 11 || fabsf(best.dy) > 9) return false;
    *o = (offset) { best.dx * 2, best.dy * 2, best.scale, 0 };
    return settle(a, b, o, 2);
}

/* How alike b around (cx, cy) is to a around the place (sx, sy) before it. */
static float patch(const float *a, const float *b, int cx, int cy, int sx, int sy) {
    int x0 = cx - PATCH_X, x1 = cx + PATCH_X, y0 = cy - PATCH_Y, y1 = cy + PATCH_Y;
    if (x0 < sx) x0 = sx;
    if (y0 < sy) y0 = sy;
    if (x1 > W - 1 + sx) x1 = W - 1 + sx;
    if (y1 > H - 1 + sy) y1 = H - 1 + sy;
    float ab = 0, aa = 1e-6f, bb = 1e-6f;
    int n = 0;
    for (int y = y0; y <= y1; y++) {
        const float *q = b + y * W, *p = a + (y - sy) * W - sx;
        for (int x = x0; x <= x1; x++) {
            int there = p[x] < 1e8f; /* 1e9: the first picture doesn't reach here */
            float pv = there ? p[x] : 0, qv = there ? q[x] : 0;
            ab += pv * qv; aa += pv * pv; bb += qv * qv;
            n += there;
        }
    }
    /* Flat patches (walls, sky) match anything. */
    if (n < (2 * PATCH_X + 1) * (2 * PATCH_Y + 1) / 2 || aa / n < 6 || bb / n < 6) return -1;
    return ab / sqrtf(aa * bb);
}

static int up(const void *a, const void *b) { float d = *(const float *) a - *(const float *) b; return d < 0 ? -1 : d > 0; }

/* Place by place, how much further things lie off than o says; the share of places it was seen at. */
static float bend(const float *a, const float *b, offset o, float *out) {
    enum { N = GX * GY, R = 2 * REACH + 1 };
    static _Thread_local float laid[W * H];
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        float u = (W - 1) / 2.f + (x - (W - 1) / 2.f - o.dx) / o.scale, v = (H - 1) / 2.f + (y - (H - 1) / 2.f - o.dy) / o.scale;
        int iu = (int) floorf(u), iv = (int) floorf(v);
        if (iu < 0 || iu > W - 2 || iv < 0 || iv > H - 2) { laid[y * W + x] = 1e9f; continue; }
        const float *p = a + iv * W + iu;
        float fu = u - iu, fv = v - iv;
        laid[y * W + x] = (p[0] * (1 - fu) + p[1] * fu) * (1 - fv) + (p[W] * (1 - fu) + p[W + 1] * fu) * fv;
    }
    float dx[N] = { 0 }, dy[N] = { 0 }, weight[N] = { 0 };
    for (int g = 0; g < N; g++) {
        int cx = g % GX * (W - 1) / (GX - 1), cy = g / GX * (H - 1) / (GY - 1);
        /* Patches at the edge are looked at a little further in. */
        cx = cx < PATCH_X ? PATCH_X : cx > W - 1 - PATCH_X ? W - 1 - PATCH_X : cx;
        cy = cy < PATCH_Y ? PATCH_Y : cy > H - 1 - PATCH_Y ? H - 1 - PATCH_Y : cy;
        float score[R * R], best = -1;
        int at = 0;
        for (int s = 0; s < R * R; s++) {
            int sx = s % R - REACH, sy = s / R - REACH;
            score[s] = patch(laid, b, cx, cy, sx, sy);
            float c = score[s] - 0.002f * (abs(sx) + abs(sy)); /* of two places as good, the nearer */
            if (c > best) { best = c; at = s; }
        }
        int sx = at % R - REACH, sy = at / R - REACH;
        if (score[at] < 0.6f || abs(sx) == REACH || abs(sy) == REACH) continue;
        dx[g] = sx + peak(score[at - 1], score[at], score[at + 1]);
        dy[g] = sy + peak(score[at - R], score[at], score[at + R]);
        weight[g] = (score[at] - 0.5f) * 2;
    }
    /* One patch that says something else than all around it has seen something else. */
    int seen = 0;
    for (int g = 0; g < N; g++) {
        if (weight[g] == 0) continue;
        float ax[8], ay[8];
        int n = 0;
        for (int h = 0; h < N; h++) if (h != g && weight[h] > 0 && abs(h % GX - g % GX) <= 1 && abs(h / GX - g / GX) <= 1) { ax[n] = dx[h]; ay[n++] = dy[h]; }
        if (n >= 3) {
            qsort(ax, n, sizeof *ax, up);
            qsort(ay, n, sizeof *ay, up);
            if (fabsf(dx[g] - ax[n / 2]) + fabsf(dy[g] - ay[n / 2]) > 4) { weight[g] = 0; continue; }
        }
        seen++;
    }
    /* Filled in and smoothed from around; where nothing is known near by, no bend. */
    for (int g = 0; g < N; g++) {
        float w = 0.12f, x = 0, y = 0;
        for (int h = 0; h < N; h++) if (weight[h] > 0) {
            int ex = h % GX - g % GX, ey = h / GX - g / GX;
            float k = weight[h] * expf(-(ex * ex + ey * ey) / 0.7f);
            w += k; x += k * dx[h]; y += k * dy[h];
        }
        out[g * 2] = x / w / W;
        out[g * 2 + 1] = y / w / H;
    }
    return (float) seen / N;
}

/*
 * first on second (W × H brightness, row 0 on top). last: dx, dy, scale found a moment ago, or NULL.
 * out: dx, dy (shares), scale, score, share of places seen, then GX × GY bends (x, y; shares).
 */
bool lens_match_fit(const float *first, const float *second, const float *last, float *out) {
    static _Thread_local float a[W * H], b[W * H];
    edges(first, W, H, 6, a);
    edges(second, W, H, 6, b);
    offset o = { 0, 0, 1, -1 };
    bool ok = false;
    if (last) {
        o = (offset) { last[0] * W, last[1] * H, last[2], -1 };
        offset near = o;
        for (int y = -6; y <= 6; y += 2) for (int x = -6; x <= 6; x += 2) {
            float c = alike(a, b, W, H, o.scale, o.dx + x, o.dy + y, 2);
            if (c > near.score) near = (offset) { o.dx + x, o.dy + y, o.scale, c };
        }
        o = near;
        ok = settle(a, b, &o, 2);
    }
    if (!ok && !find(first, second, a, b, &o)) return false;
    out[0] = o.dx / W; out[1] = o.dy / H; out[2] = o.scale; out[3] = o.score;
    out[4] = bend(a, b, o, out + 5);
    return true;
}

/* RGBA pixels, k × k of them averaged to one brightness, turned the right way up (glReadPixels starts at the bottom). */
void lens_match_brightness(const unsigned char *px, int k, float *out) {
    memset(out, 0, sizeof(float) * W * H);
    for (int y = 0; y < H * k; y++) {
        float *row = out + (H - 1 - y / k) * W;
        for (int x = 0; x < W; x++) {
            int sum = 0;
            for (int i = 0; i < k; i++, px += 4) sum += px[0] + 2 * px[1] + px[2];
            row[x] += sum / 4.f;
        }
    }
    for (int i = 0; i < W * H; i++) out[i] /= k * k;
}

/*
 * How first's colours come out of second's: first = gain * second + offset, for red, green and blue
 * (0..1; out: 3 gains, 3 offsets). Both as glReadPixels gives them, W * k x H * k; whole: how first
 * lies on second (dx, dy, scale). By the averages and the spread of what both show, which a small
 * error in how they lie doesn't change.
 */
bool lens_match_colour(const unsigned char *first, const unsigned char *second, int k, const float *whole, float *out) {
    const int w = W / 2, h = H / 2, q = k * 2;
    double sa[3] = { 0 }, sb[3] = { 0 }, saa[3] = { 0 }, sbb[3] = { 0 };
    int n[3] = { 0 };
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        int u = (int) floorf((0.5f + ((x + 0.5f) / w - 0.5f) * whole[2] + whole[0]) * w);
        int v = (int) floorf((0.5f + ((y + 0.5f) / h - 0.5f) * whole[2] + whole[1]) * h);
        if (u < 0 || u >= w || v < 0 || v >= h) continue;
        int a[3] = { 0 }, b[3] = { 0 };
        /* Row 0 is on top, glReadPixels starts at the bottom. */
        for (int j = 0; j < q; j++) {
            const unsigned char *p = first + (((h - 1 - y) * q + j) * w * q + x * q) * 4, *r = second + (((h - 1 - v) * q + j) * w * q + u * q) * 4;
            for (int i = 0; i < q; i++, p += 4, r += 4) for (int c = 0; c < 3; c++) { a[c] += p[c]; b[c] += r[c]; }
        }
        for (int c = 0; c < 3; c++) {
            double av = a[c] / (255. * q * q), bv = b[c] / (255. * q * q);
            /* Burnt out or black, it says nothing about the rest. */
            if (av > 0.98 || bv > 0.98 || av < 0.01 || bv < 0.01) continue;
            sa[c] += av; sb[c] += bv; saa[c] += av * av; sbb[c] += bv * bv; n[c]++;
        }
    }
    for (int c = 0; c < 3; c++) {
        if (n[c] < w * h / 8) return false;
        double ma = sa[c] / n[c], mb = sb[c] / n[c];
        double da = sqrt(fmax(0, saa[c] / n[c] - ma * ma)), db = sqrt(fmax(0, sbb[c] / n[c] - mb * mb));
        double offset = 0;
        /* Not all of the offset: it would push what is dark outside the shared part into black. */
        if (da > 0.02 && db > 0.02) offset = 0.6 * (ma - da / db * mb);
        offset = offset < -0.15 ? -0.15 : offset > 0.15 ? 0.15 : offset;
        double gain = (ma - offset) / mb;
        out[c] = (float) (gain < 0.4 ? 0.4 : gain > 3 ? 3 : gain);
        out[3 + c] = (float) offset;
    }
    return true;
}

#ifdef __ANDROID__
#include <jni.h>

JNIEXPORT jboolean JNICALL
Java_com_authrec_stab_LensMatch_nativeColour(JNIEnv *env, jclass cls, jobject first, jobject second, jint k, jfloatArray whole, jfloatArray out) {
    (void) cls;
    const unsigned char *a = (*env)->GetDirectBufferAddress(env, first), *b = (*env)->GetDirectBufferAddress(env, second);
    const jlong size = (jlong) W * H * k * k * 4;
    float t[3], o[6];
    if (!a || !b || (*env)->GetDirectBufferCapacity(env, first) < size || (*env)->GetDirectBufferCapacity(env, second) < size ||
        (*env)->GetArrayLength(env, whole) != 3 || (*env)->GetArrayLength(env, out) != 6) return JNI_FALSE;
    (*env)->GetFloatArrayRegion(env, whole, 0, 3, t);
    if (!lens_match_colour(a, b, k, t, o)) return JNI_FALSE;
    (*env)->SetFloatArrayRegion(env, out, 0, 6, o);
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_com_authrec_stab_LensMatch_nativeFit(JNIEnv *env, jclass cls, jfloatArray first, jfloatArray second, jfloatArray last, jfloatArray out) {
    (void) cls;
    static _Thread_local float a[W * H], b[W * H];
    float l[3], o[5 + GX * GY * 2];
    if ((*env)->GetArrayLength(env, first) != W * H || (*env)->GetArrayLength(env, second) != W * H ||
        (*env)->GetArrayLength(env, out) != (jsize) (sizeof o / sizeof *o)) return JNI_FALSE;
    (*env)->GetFloatArrayRegion(env, first, 0, W * H, a);
    (*env)->GetFloatArrayRegion(env, second, 0, W * H, b);
    if (last) (*env)->GetFloatArrayRegion(env, last, 0, 3, l);
    if (!lens_match_fit(a, b, last ? l : NULL, o)) return JNI_FALSE;
    (*env)->SetFloatArrayRegion(env, out, 0, sizeof o / sizeof *o, o);
    return JNI_TRUE;
}

JNIEXPORT void JNICALL
Java_com_authrec_stab_LensMatch_nativeBrightness(JNIEnv *env, jclass cls, jobject pixels, jint k, jfloatArray out) {
    (void) cls;
    static _Thread_local float o[W * H];
    const unsigned char *px = (*env)->GetDirectBufferAddress(env, pixels);
    if (!px || (*env)->GetDirectBufferCapacity(env, pixels) < (jlong) W * H * k * k * 4 || (*env)->GetArrayLength(env, out) != W * H) return;
    lens_match_brightness(px, k, o);
    (*env)->SetFloatArrayRegion(env, out, 0, W * H, o);
}
#endif
