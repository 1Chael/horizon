/* L0 conformance probe kernel (CL 1.2). Op codes are enumerated in
 * src/probe.rs (Op enum). Inputs are raw bit patterns; outputs are raw
 * bit patterns zero-extended to ulong. */

__kernel void probe_op(__global const ulong *in_a,
                       __global const ulong *in_b,
                       __global ulong *out,
                       uint op,
                       uint count) {
    size_t i = get_global_id(0);
    if (i >= (size_t)count) {
        return; /* padded launch tail: padded items do no work and write nothing */
    }
    ulong ab = in_a[i];
    ulong bb = in_b[i];
    double a = as_double(ab);
    double b = as_double(bb);
    float af = as_float((uint)ab);
    float bf = as_float((uint)bb);
    ulong r = 0;
    switch (op) {
        case 0: r = as_ulong(a + b); break;
        case 1: r = as_ulong(a - b); break;
        case 2: r = as_ulong(a * b); break;
        case 3: r = as_ulong(a / b); break;
        case 4: r = as_ulong(sqrt(a)); break;
        case 5: r = as_ulong(js_min_f64(a, b)); break;
        case 6: r = as_ulong(js_max_f64(a, b)); break;
        case 10: r = (ulong)as_uint(af + bf); break;
        case 11: r = (ulong)as_uint(af - bf); break;
        case 12: r = (ulong)as_uint(af * bf); break;
        case 13: r = (ulong)as_uint(af / bf); break;
        case 14: r = (ulong)as_uint(sqrt(af)); break;
        case 15: r = (ulong)as_uint(js_min_f32(af, bf)); break;
        case 16: r = (ulong)as_uint(js_max_f32(af, bf)); break;
        case 20: {
            double p = a * b;
            r = as_ulong(p + a); /* contract case: addend is a */
            break;
        }
        case 21: {
            float p = af * bf;
            r = (ulong)as_uint(p + af);
            break;
        }
        case 30: r = (ulong)(uint)js_to_int_saturating(a); break;
        case 31: r = as_ulong((ulong)js_to_long_saturating(a)); break;
        case 32: r = (ulong)(uint)js_floor_to_int(a); break;
        case 33: r = (ulong)(uint)js_floormod_int((int)ab, (int)bb); break;
        case 34: r = (ulong)(uint)js_abs_int((int)ab); break;
        case 35: r = (ulong)(uint)js_shl_int((int)ab, (int)bb); break;
        case 36: r = (ulong)(uint)js_shr_int((int)ab, (int)bb); break;
        case 37: r = (ulong)((uint)ab + (uint)bb); break;
        case 38: r = (ulong)((uint)ab * (uint)bb); break;
        case 39: r = as_ulong(js_abs_f64(a)); break;
        case 40: r = (ulong)as_uint(js_abs_f32(af)); break;
        case 41: r = (ulong)as_uint(js_math_round_f32(af)); break;
        default: r = 0xdeadbeefUL; break;
    }
    out[i] = r;
}
