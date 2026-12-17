/* Tier 0 noise-leaf kernel (CL 1.2), Phase 3.
 *
 * Mirrors production PerlinNoise::sample (horizon-core noise/perlin.rs)
 * operation-for-operation in f32: gradient selection, corner dot products
 * (left-associative), smoothstep, lerp3 nesting. Coordinate reduction
 * (wrap, offsets, floor, fudge) happens on the host in f64 (leaves.rs),
 * exactly as production coordinates() does before narrowing to f32.
 *
 * Layouts (flat buffers, no vector-type alignment assumptions):
 *   cells:  int32  [point][octave][3]
 *   points: float  [point][octave][4]  (px, py, pz, interp_y)
 *   perms:  uchar  [octave][256]
 *   amps:   float  [octave]
 *   out:    float  [point]
 */

__constant float kGrad[48] = {
    1.0f, 1.0f, 0.0f, -1.0f, 1.0f, 0.0f,
    1.0f, -1.0f, 0.0f, -1.0f, -1.0f, 0.0f,
    1.0f, 0.0f, 1.0f, -1.0f, 0.0f, 1.0f,
    1.0f, 0.0f, -1.0f, -1.0f, 0.0f, -1.0f,
    0.0f, 1.0f, 1.0f, 0.0f, -1.0f, 1.0f,
    0.0f, 1.0f, -1.0f, 0.0f, -1.0f, -1.0f,
    1.0f, 1.0f, 0.0f, 0.0f, -1.0f, 1.0f,
    -1.0f, 1.0f, 0.0f, 0.0f, -1.0f, -1.0f,
};

static float js_smoothstep(float v) {
    return v * v * v * (v * (v * 6.0f - 15.0f) + 10.0f);
}

static float js_lerp(float delta, float start, float end) {
    return start + delta * (end - start);
}

static int js_permute(__global const uchar *perms, uint octave, int index) {
    return (int)perms[(size_t)octave * 256u + ((uint)index & 255u)];
}

static float js_perlin_sample(__global const uchar *perms, uint octave,
                              int cx, int cy, int cz,
                              float px, float py, float pz, float interp_y) {
    int p = js_permute(perms, octave, cx);
    int q = js_permute(perms, octave, cx + 1);
    int lower = js_permute(perms, octave, p + cy);
    int upper = js_permute(perms, octave, p + cy + 1);
    int lower_x = js_permute(perms, octave, q + cy);
    int upper_x = js_permute(perms, octave, q + cy + 1);
    int rows0 = lower;
    int rows1 = lower_x;
    int rows2 = upper;
    int rows3 = upper_x;
    float values[8];
    for (int i = 0; i < 8; i++) {
        int row = (i == 0) ? rows0 : (i == 1) ? rows1 : (i == 2) ? rows2 : (i == 3) ? rows3
                  : (i == 4) ? rows0 : (i == 5) ? rows1 : (i == 6) ? rows2 : rows3;
        int gi = js_permute(perms, octave, row + cz + (i / 4)) & 15;
        float gx = kGrad[gi * 3];
        float gy = kGrad[gi * 3 + 1];
        float gz = kGrad[gi * 3 + 2];
        float dx = px - (float)(i & 1);
        float dy = py - (float)((i >> 1) & 1);
        float dz = pz - (float)((i >> 2) & 1);
        values[i] = gx * dx + gy * dy + gz * dz;
    }
    float fx = js_smoothstep(px);
    float fy = js_smoothstep(interp_y);
    float fz = js_smoothstep(pz);
    float lo0 = js_lerp(fx, values[0], values[1]);
    float lo1 = js_lerp(fx, values[2], values[3]);
    float lo = js_lerp(fy, lo0, lo1);
    float hi0 = js_lerp(fx, values[4], values[5]);
    float hi1 = js_lerp(fx, values[6], values[7]);
    float hi = js_lerp(fy, hi0, hi1);
    return js_lerp(fz, lo, hi);
}

/* Bulk-volume variant (production add_volume): corner values associate as
 * (gx*dx + gz*dz) + gy*dy, unlike the scalar triple-dot. Mirrors
 * PerlinNoise::add_volume exactly; used by Tier 1b chunk paths. */
static float js_perlin_sample_bulk(__global const uchar *perms, uint octave,
                                   int cx, int cy, int cz,
                                   float px, float py, float pz, float interp_y) {
    int p = js_permute(perms, octave, cx);
    int q = js_permute(perms, octave, cx + 1);
    int lower = js_permute(perms, octave, p + cy);
    int upper = js_permute(perms, octave, p + cy + 1);
    int lower_x = js_permute(perms, octave, q + cy);
    int upper_x = js_permute(perms, octave, q + cy + 1);
    int rows0 = lower;
    int rows1 = lower_x;
    int rows2 = upper;
    int rows3 = upper_x;
    float values[8];
    for (int i = 0; i < 8; i++) {
        int row = (i == 0) ? rows0 : (i == 1) ? rows1 : (i == 2) ? rows2 : (i == 3) ? rows3
                  : (i == 4) ? rows0 : (i == 5) ? rows1 : (i == 6) ? rows2 : rows3;
        int gi = js_permute(perms, octave, row + cz + (i / 4)) & 15;
        float gx = kGrad[gi * 3];
        float gy = kGrad[gi * 3 + 1];
        float gz = kGrad[gi * 3 + 2];
        float dx = px - (float)(i & 1);
        float dy = py - (float)((i >> 1) & 1);
        float dz = pz - (float)((i >> 2) & 1);
        values[i] = gx * dx + gz * dz + gy * dy;
    }
    float fx = js_smoothstep(px);
    float fy = js_smoothstep(interp_y);
    float fz = js_smoothstep(pz);
    float lo0 = js_lerp(fx, values[0], values[1]);
    float lo1 = js_lerp(fx, values[2], values[3]);
    float lo = js_lerp(fy, lo0, lo1);
    float hi0 = js_lerp(fx, values[4], values[5]);
    float hi1 = js_lerp(fx, values[6], values[7]);
    float hi = js_lerp(fy, hi0, hi1);
    return js_lerp(fz, lo, hi);
}

__kernel void perlin_stack(__global const int *cells,
                           __global const float *points,
                           __global const uchar *perms,
                           __global const float *amps,
                           __global float *out,
                           uint count,
                           uint n_octaves) {
    size_t i = get_global_id(0);
    if (i >= (size_t)count) {
        return;
    }
    float acc = 0.0f;
    for (uint o = 0; o < n_octaves; o++) {
        size_t base = (i * (size_t)n_octaves + (size_t)o);
        int cx = cells[base * 3u];
        int cy = cells[base * 3u + 1u];
        int cz = cells[base * 3u + 2u];
        float px = points[base * 4u];
        float py = points[base * 4u + 1u];
        float pz = points[base * 4u + 2u];
        float iy = points[base * 4u + 3u];
        float value = js_perlin_sample(perms, o, cx, cy, cz, px, py, pz, iy);
        acc += amps[o] * value;
    }
    out[i] = acc;
}
