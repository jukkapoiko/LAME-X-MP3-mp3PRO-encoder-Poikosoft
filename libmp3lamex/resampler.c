/* LAME-X adaptive polyphase FIR. Linear phase, unity DC, integer timebase. */
#ifdef HAVE_CONFIG_H
#include <config.h>
#endif
#include "lame.h"
#include "machine.h"
#include "encoder.h"
#include "util.h"
#include <stdint.h>

#define SRC_BLOCK 8192
#define SRC_MAX_RADIUS 32768
#define SRC_MAX_COEFFICIENTS (8u * 1024u * 1024u)
#define SRC_MAX_PHASES 1024
#define SRC_DESIGN_DB 108.0

struct lame_src_state {
	int step, denominator, whole_step, fractional_step, phases, exact, radius, taps, history, channels;
	int64_t position;
	sample_t *coeff, *work[2];
	lame_src_dot_t dot;
	lame_src_dot_stereo_t dot_stereo;
};

static int src_gcd(int a, int b)
{
	while(b) {
		int r = a % b;
		a = b;
		b = r;
	}
	return a;
}

static double src_i0(double x)
{
	double t = 1.0, sum = 1.0, y = x*x*0.25;
	int k;
	for(k = 1; k < 64; ++k) {
		t *= y / ((double)k*k);
		sum += t;
		if(t < sum*1e-17) break;
	}
	return sum;
}

sample_t lame_src_dot_scalar(const sample_t *x, const sample_t *h, int n)
{
	double a = 0, b = 0, c = 0, d = 0;
	int i = 0;
	for(; i + 3 < n; i += 4) {
		a += (double)x[i]*h[i];
		b += (double)x[i+1]*h[i+1];
		c += (double)x[i+2]*h[i+2];
		d += (double)x[i+3]*h[i+3];
	}
	for(; i < n; ++i) a += (double)x[i]*h[i];
	return (sample_t)((a+b)+(c+d));
}

void lame_src_destroy(lame_src_state *s)
{
	if(!s) return;
	free(s->coeff);
	free(s->work[0]);
	free(s->work[1]);
	free(s);
}

lame_src_state *lame_src_create(int in_rate, int out_rate, int channels,
		double encoder_stop_hz, lame_src_dot_t dot)
{
	lame_src_state *s;
	double nyq, pass, delta, cutoff, radius, beta, inv_i0;
	int g, p, i, count, max_phases;
	double *tmp;

	if(in_rate <= 0 || out_rate <= 0 || channels < 1 || channels > 2) return NULL;
	s = lame_calloc(lame_src_state, 1);
	if(!s) return NULL;
	g = src_gcd(in_rate, out_rate);
	s->step = in_rate/g;
	s->denominator = out_rate/g;
	s->whole_step = s->step/s->denominator;
	s->fractional_step = s->step%s->denominator;
	s->channels = channels;
	s->dot = dot ? dot : lame_src_dot_scalar;
#if defined(LAME_F64_X86) && (defined(_M_X64) || defined(__x86_64__))
	/* Reuse the already selected tier. Eight vector accumulators are
	 * practical on x64; keep the existing kernel on 32-bit targets. */
	if(channels == 2) {
		if(dot == lame_src_dot_sse2) s->dot_stereo = lame_src_dot_stereo_sse2;
		else if(dot == lame_src_dot_avx) s->dot_stereo = lame_src_dot_stereo_avx;
		else if(dot == lame_src_dot_avx2) s->dot_stereo = lame_src_dot_stereo_avx2;
	}
#endif

	/* Preserve the encoder's effective transition band plus two subband
	 * widths. At full bandwidth the passband is 95% of the lower Nyquist. */
	nyq = 0.5*Min(in_rate, out_rate);
	pass = 0.95*nyq;
	if(encoder_stop_hz > 0) pass = Min(pass, encoder_stop_hz + out_rate/32.0);
	delta = (nyq-pass)/in_rate;
	cutoff = (nyq+pass)/in_rate;
	radius = ceil((SRC_DESIGN_DB-8.0)/(2.285*2.0*PI*delta)*0.53)+2.0;
	/* Bound pathological ratios and extreme upsampling lookahead. */
	if(radius > SRC_MAX_RADIUS) radius = SRC_MAX_RADIUS;
	if(radius*out_rate/in_rate > 1500.0) radius = floor(1500.0*in_rate/out_rate);
	if(radius < 8) radius = 8;
	s->radius = (int)radius;
	s->taps = 2*s->radius+1;
	s->history = s->taps+1;
	max_phases = (int)(SRC_MAX_COEFFICIENTS/(unsigned)s->taps)-1;
	s->phases = Min(SRC_MAX_PHASES, max_phases);
	if(s->phases < 1) goto failed;
	s->exact = s->denominator <= s->phases;
	if(s->exact) s->phases = s->denominator;
	count = s->phases + !s->exact;
	s->coeff = lame_calloc(sample_t, (size_t)count*s->taps);
	s->work[0] = lame_calloc(sample_t, (size_t)s->history+SRC_BLOCK);
	if(channels == 2) s->work[1] = lame_calloc(sample_t, (size_t)s->history+SRC_BLOCK);
	tmp = lame_calloc(double, s->taps);
	if(!s->coeff || !s->work[0] || (channels == 2 && !s->work[1]) || !tmp) {
		free(tmp);
		goto failed;
	}
	beta = 0.1102*(SRC_DESIGN_DB-8.7);
	inv_i0 = 1.0/src_i0(beta);
	for(p = 0; p < count; ++p) {
		double frac = (double)p/s->phases, sum = 0.0;
		sample_t *h = s->coeff+(size_t)p*s->taps;

		/* Complementary fractional phases are mirrored with a one-tap
		 * offset. The omitted endpoint and h[0] are zero by construction.
		 * Reuse the already normalized phase instead of recomputing I0/sinc. */
		if(p > s->phases/2) {
			const sample_t *mirror = s->coeff+(size_t)(s->phases-p)*s->taps;
			h[0] = 0;
			for(i = 1; i < s->taps; ++i) h[i] = mirror[s->taps-i];
			continue;
		}
		for(i = 0; i < s->taps; ++i) {
			double x = i-s->radius-frac, u = x/s->radius;
			double v = fabs(u) >= 1.0 ? 0.0 : src_i0(beta*sqrt(1.0-u*u))*inv_i0;
			tmp[i] = v*(fabs(x) < 1e-15 ? cutoff : sin(PI*cutoff*x)/(PI*x));
			sum += tmp[i];
		}
		if(fabs(sum) < 1e-20) { free(tmp); goto failed; }
		for(i = 0; i < s->taps; ++i) h[i] = (sample_t)(tmp[i]/sum);
	}
	free(tmp);
	return s;
failed:
	lame_src_destroy(s);
	return NULL;
}

static int64_t src_floor(int64_t a, int b, int *remainder)
{
	int64_t q = a/b;
	int r = (int)(a%b);
	if(r < 0) { --q; r += b; }
	*remainder = r;
	return q;
}

int lame_src_process(lame_src_state *s, sample_t *const out[2],
		const sample_t *const in[2], int len, int capacity, int *used)
{
	int k, ch, rem, unused_rem;
	int64_t center = src_floor(s->position, s->denominator, &rem);
	int64_t right = src_floor(s->position+(int64_t)capacity*s->step,
		s->denominator, &unused_rem)+s->radius+1;
	int take = (int)Min((int64_t)Min(len, SRC_BLOCK), Max((int64_t)1, right));
	for(ch = 0; ch < s->channels; ++ch)
		memcpy(s->work[ch]+s->history, in[ch], (size_t)take*sizeof(sample_t));

	for(k = 0; k < capacity; ++k) {
		int phase;
		double blend = 0;
		const sample_t *h;
		if(center+s->radius >= take) break;
		assert(center-s->radius >= -s->history);
		if(s->exact) phase = rem;
		else {
			int64_t index = (int64_t)rem*s->phases;
			phase = (int)(index/s->denominator);
			blend = (double)(index%s->denominator)/s->denominator;
		}
		h = s->coeff+(size_t)phase*s->taps;
		if(s->dot_stereo) {
			const sample_t *left = s->work[0]+s->history+(int)center-s->radius;
			const sample_t *right_ch = s->work[1]+s->history+(int)center-s->radius;
			sample_t yl, yr;
			s->dot_stereo(left, right_ch, h, s->taps, &yl, &yr);
			if(blend != 0.0) {
				sample_t zl, zr;
				s->dot_stereo(left, right_ch, h+s->taps, s->taps, &zl, &zr);
				yl = (sample_t)(yl+blend*((double)zl-yl));
				yr = (sample_t)(yr+blend*((double)zr-yr));
			}
			out[0][k] = yl;
			out[1][k] = yr;
		}
		else for(ch = 0; ch < s->channels; ++ch) {
			const sample_t *x = s->work[ch]+s->history+(int)center-s->radius;
			sample_t y = s->dot(x, h, s->taps);
			if(blend != 0.0) {
				sample_t z = s->dot(x, h+s->taps, s->taps);
				y = (sample_t)(y+blend*((double)z-y));
			}
			out[ch][k] = y;
		}
		center += s->whole_step;
		rem += s->fractional_step;
		if(rem >= s->denominator) {
			rem -= s->denominator;
			++center;
		}
	}
	*used = (int)Min((int64_t)take, Max((int64_t)0, center+s->radius));
	for(ch = 0; ch < s->channels; ++ch)
		memmove(s->work[ch], s->work[ch]+*used, (size_t)s->history*sizeof(sample_t));
	s->position = (center-*used)*s->denominator+rem;
	return k;
}

/* Number of grid points t < consumed input length not yet emitted. */
int lame_src_pending(const lame_src_state *s)
{
	if(!s || s->position >= 0) return 0;
	return (int)((-s->position+s->step-1)/s->step);
}

int lame_src_history(const lame_src_state *s)
{
	return s ? s->history : 0;
}
