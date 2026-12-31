/* Shared Java-semantics helpers for exact kernels (CL 1.2 level).
 *
 * Mirrors the production Rust semantics in horizon-core density
 * (arithmetic.rs java_min/java_max, rounding.rs) and Java Math behavior
 * where the production code follows Java. Every function here is tested
 * bit-for-bit by the L0 probe (src/probe.rs) against a Rust reference.
 */

float js_min_f32(float a, float b) {
    if (isnan(a)) {
        return a;
    }
    if (a == 0.0f && b == 0.0f) {
        return as_float(as_uint(a) | as_uint(b));
    }
    return a <= b ? a : b;
}

float js_max_f32(float a, float b) {
    if (isnan(a)) {
        return a;
    }
    if (a == 0.0f && b == 0.0f) {
        return as_float(as_uint(a) & as_uint(b));
    }
    return a >= b ? a : b;
}

double js_min_f64(double a, double b) {
    if (isnan(a)) {
        return a;
    }
    if (a == 0.0 && b == 0.0) {
        return as_double(as_ulong(a) | as_ulong(b));
    }
    return a <= b ? a : b;
}

double js_max_f64(double a, double b) {
    if (isnan(a)) {
        return a;
    }
    if (a == 0.0 && b == 0.0) {
        return as_double(as_ulong(a) & as_ulong(b));
    }
    return a >= b ? a : b;
}

float js_abs_f32(float a) {
    return as_float(as_uint(a) & 0x7fffffffu);
}

double js_abs_f64(double a) {
    return as_double(as_ulong(a) & 0x7fffffffffffffffUL);
}

/* Java (int) cast: NaN -> 0, saturate, truncate toward zero.
 * Clamp BEFORE converting: raw double->int conversion out of range is
 * undefined in OpenCL C, so the range is narrowed first. */
int js_to_int_saturating(double x) {
    if (isnan(x)) {
        return 0;
    }
    if (x >= 2147483647.0) {
        return INT_MAX;
    }
    if (x <= -2147483648.0) {
        return INT_MIN;
    }
    return (int)x;
}

long js_to_long_saturating(double x) {
    if (isnan(x)) {
        return 0L;
    }
    if (x >= 9223372036854775808.0) {
        return LONG_MAX;
    }
    if (x <= -9223372036854775808.0) {
        return LONG_MIN;
    }
    return (long)x;
}

int js_floor_to_int(double x) {
    return js_to_int_saturating(floor(x));
}

/* Java Math.floorMod(int, int): result has the divisor's sign.
 * Divisor zero is an arithmetic error in Java; density callers never pass
 * zero. The kernel contract defines 0 here (documented, probed). */
int js_floormod_int(int a, int b) {
    if (b == 0) {
        return 0;
    }
    if (a == INT_MIN && b == -1) {
        return 0; /* Java: Math.floorMod(Integer.MIN_VALUE, -1) == 0; C % would overflow */
    }
    int r = a % b;
    if (r != 0 && ((r ^ b) < 0)) {
        r += b;
    }
    return r;
}

/* Java Math.abs(int): Integer.MIN_VALUE stays Integer.MIN_VALUE. */
int js_abs_int(int a) {
    if (a == INT_MIN) {
        return INT_MIN;
    }
    return a >= 0 ? a : -a;
}

/* Java shift counts are masked (5 bits int, 6 bits long). */
int js_shl_int(int x, int n) {
    return x << (n & 31);
}

int js_shr_int(int x, int n) {
    return x >> (n & 31);
}

long js_shl_long(long x, long n) {
    return x << (n & 63L);
}

long js_shr_long(long x, long n) {
    return x >> (n & 63L);
}

/* production RoundMode::Round::integer (Java Math.round(float) on f32):
 * ties toward positive infinity, NaN -> 0, saturates to int domain. */
float js_math_round_f32(float value) {
    int bits = as_int(as_uint(value));
    int shift = 149 - ((bits >> 23) & 0xff);
    int rounded;
    if (shift >= 0 && shift < 32) {
        int significand = (bits & 0x7fffff) | 0x800000;
        if (bits < 0) {
            significand = -significand;
        }
        rounded = ((significand >> shift) + 1) >> 1;
    } else {
        rounded = js_to_int_saturating((double)value);
    }
    return (float)rounded;
}
