/* Shared packed/unpacked polyphase window kernel. */
Q64_ATTR void
LAME_WINDOW_KERNEL_NAME(const double *x1, const double *wp, double *a)
{
    const double *x2 = x1 - 62;
    int i = 0;
    for (; i + Q64_N <= 15; i += Q64_N) {
        Q64_V s, t, w;
        double sv[Q64_N], tv[Q64_N];
#if LAME_WINDOW_KERNEL_PACKED
#define Q64_W(offset) w = Q64_LOAD(wp + 16*((offset)+10) + i)
#else
        double weights[Q64_N];
#define Q64_W(offset) do { \
    for (int lane = 0; lane < Q64_N; ++lane) weights[lane] = wp[18*(i+lane)+(offset)]; \
    w = Q64_LOAD(weights); \
} while (0)
#endif
#define Q64_X1(offset) Q64_REVERSE(Q64_LOAD(x1-i-(Q64_N-1)+(offset)))
#define Q64_X2(offset) Q64_LOAD(x2+i+(offset))
        Q64_W(-10);
        s = Q64_MUL(Q64_X2(-224),w);
        t = Q64_MUL(Q64_X1(224),w);
        for (int j = 1; j < 8; ++j) {
            int k = -224 + 64*j;
            Q64_W(-10+j);
            s = Q64_ADD(s,Q64_MUL(Q64_X2(k),w));
            t = Q64_ADD(t,Q64_MUL(Q64_X1(-k),w));
        }
        for (int j = 0; j < 8; ++j) {
            int k = -256 + 64*j;
            Q64_W(-2+j);
            s = Q64_ADD(s,Q64_MUL(Q64_X1(k),w));
            t = Q64_SUB(t,Q64_MUL(Q64_X2(-k),w));
        }
        Q64_W(6);
        s = Q64_MUL(s,w);
        Q64_W(7);
        Q64_STORE(sv,Q64_ADD(t,s));
        Q64_STORE(tv,Q64_MUL(w,Q64_SUB(t,s)));
        for (int j = 0; j < Q64_N; ++j) {
            a[2*(i+j)] = sv[j];
            a[2*(i+j)+1] = tv[j];
        }
#undef Q64_W
#undef Q64_X1
#undef Q64_X2
    }
    for (; i < 15; ++i) {
#if LAME_WINDOW_KERNEL_PACKED
#define Q64_TAIL(offset) wp[16*((offset)+10)+i]
#else
        const double *p = wp + 18*i;
#define Q64_TAIL(offset) p[offset]
#endif
        const double *u = x1-i, *v = x2+i;
        double s = v[-224]*Q64_TAIL(-10), t = u[224]*Q64_TAIL(-10);
        for (int j = 1; j < 8; ++j) {
            int k = -224 + 64*j;
            s += v[k]*Q64_TAIL(-10+j);
            t += u[-k]*Q64_TAIL(-10+j);
        }
        for (int j = 0; j < 8; ++j) {
            int k = -256 + 64*j;
            s += u[k]*Q64_TAIL(-2+j);
            t -= v[-k]*Q64_TAIL(-2+j);
        }
        s *= Q64_TAIL(6);
        a[2*i] = t+s;
        a[2*i+1] = Q64_TAIL(7)*(t-s);
#undef Q64_TAIL
    }
}
