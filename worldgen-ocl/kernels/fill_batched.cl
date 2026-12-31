/* Batched Tier 1b device fill (Phase 14.1 replay): one launch covers
 * many chunks' interpolation fills. Descriptor stride is 20 int32:
 *   [0..2] vol_min, [3..5] vol_sizes, [6..8] vol_steps (unused here),
 *   [9..11] coarse_min, [12..14] coarse_sizes, [15..17] cell_size,
 *   [18] lattice_off (elements), [19] vol_size (uniform per batch).
 * Lattice and output buffers are the concatenations of the per-chunk
 * volumes in batch order. Mirrors kernels/fill.cl arithmetic exactly
 * (repeated-add Y with the production start_y multiply).
 */

static float fb_lerp(float alpha, float first, float second) {
    return first + alpha * (second - first);
}

static int fb_div_euclid_i(int a, int b) {
    int q = a / b;
    int r = a % b;
    if (r != 0 && ((r ^ b) < 0)) {
        q -= 1;
    }
    return q;
}

__kernel void fill_interpolated_batched(__global const float *lattice,
                                        __global float *out,
                                        __global const int *desc,
                                        int vol_size,
                                        float inv_x, float inv_y, float inv_z,
                                        int count) {
    size_t idx = get_global_id(0);
    if (idx >= (size_t)count) {
        return;
    }
    uint chunk = (uint)(idx / (size_t)vol_size);
    uint loc_idx = (uint)(idx % (size_t)vol_size);
    const __global int *d = desc + chunk * 20u;
    int vol_min_x = d[0];
    int vol_min_y = d[1];
    int vol_min_z = d[2];
    int vol_sx = d[3];
    int vol_sy = d[4];
    int coarse_min_x = d[9];
    int coarse_min_y = d[10];
    int coarse_min_z = d[11];
    int coarse_sx = d[12];
    int coarse_sy = d[13];
    int coarse_sz = d[14];
    int cell_x = d[15];
    int cell_y = d[16];
    int cell_z = d[17];
    int lattice_off = d[18];

    int y = (int)(loc_idx % (uint)vol_sy);
    int x = (int)((loc_idx / (uint)vol_sy) % (uint)vol_sx);
    int z = (int)(loc_idx / ((uint)vol_sy * (uint)vol_sx));
    int wx = vol_min_x + x;
    int wy = vol_min_y + y;
    int wz = vol_min_z + z;

    int mins[3];
    int cells[3];
    int coord[3];
    int coarse_sizes[3];
    mins[0] = coarse_min_x;
    mins[1] = coarse_min_y;
    mins[2] = coarse_min_z;
    cells[0] = cell_x;
    cells[1] = cell_y;
    cells[2] = cell_z;
    coord[0] = wx;
    coord[1] = wy;
    coord[2] = wz;
    coarse_sizes[0] = coarse_sx;
    coarse_sizes[1] = coarse_sy;
    coarse_sizes[2] = coarse_sz;

    float corners[8];
    for (int c = 0; c < 8; c++) {
        int pos[3];
        for (int a = 0; a < 3; a++) {
            int cell_a = fb_div_euclid_i(coord[a] - mins[a], cells[a]);
            int p = cell_a + ((c >> a) & 1);
            int max_i = coarse_sizes[a] - 1;
            pos[a] = p < max_i ? p : max_i;
        }
        size_t li = (size_t)lattice_off
            + (size_t)(pos[1] + (pos[0] + pos[2] * coarse_sx) * coarse_sy);
        corners[c] = lattice[li];
    }
    int loc[3];
    int cell3[3];
    for (int a = 0; a < 3; a++) {
        int cell_a = fb_div_euclid_i(coord[a] - mins[a], cells[a]);
        cell3[a] = cell_a;
        loc[a] = coord[a] - (mins[a] + cell_a * cells[a]);
    }
    float alpha_z = (float)loc[2] * inv_z;
    float z00 = fb_lerp(alpha_z, corners[0], corners[4]);
    float z01 = fb_lerp(alpha_z, corners[2], corners[6]);
    float z10 = fb_lerp(alpha_z, corners[1], corners[5]);
    float z11 = fb_lerp(alpha_z, corners[3], corners[7]);
    float alpha_x = (float)loc[0] * inv_x;
    float low = fb_lerp(alpha_x, z00, z10);
    float high = fb_lerp(alpha_x, z01, z11);
    float increment = (high - low) * inv_y;
    int start_y = vol_min_y - (mins[1] + cell3[1] * cells[1]);
    if (start_y < 0) {
        start_y = 0;
    }
    float value = low + increment * (float)start_y;
    for (int k = start_y; k < loc[1]; k++) {
        value += increment;
    }
    out[idx] = value;
}
