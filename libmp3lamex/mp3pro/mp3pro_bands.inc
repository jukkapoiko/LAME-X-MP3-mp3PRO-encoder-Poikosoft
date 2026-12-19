/* Frequency-table arithmetic from the locked mp3PRO v23 reference.
 * Attribution and notices: SOURCE-NOTICES.txt. */
static int nearest(double x) {
	return (int)floor(x + 0.5);
}

static void sort(int *a, int n) {
	for (int i = 1; i < n; ++i) {
		int v = a[i], j = i;

		while (j && a[j - 1] > v) {
			a[j] = a[j - 1];
			--j;
		}
		a[j] = v;
	}
}

static int logarithmic_widths(int *d, int a, int z, int n) {
	if (n < 1 || n > 64 || a < 1 || z <= a || z > 64)
		return 0;

	int prev = a;

	for (int i = 1; i <= n; ++i) {
		int k = nearest(a * pow((double)z / a, (double)i / n));

		d[i - 1] = k - prev;
		prev = k;
	}
	sort(d, n);
	return d[0] > 0;
}

static int count_bands(int a, int z, int bpo, double warp) {
	return 2 * nearest(bpo * log2((double)z / a) / (2 * warp));
}

static int bands(struct mp3pro_bands *h) {
	static const int offset[16] = { 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16, 20, 24, 28, 33 };
	// Frequency table minima follow the rate-dependent 14496-3 rule:
	// 3/6 kHz below 32 kHz output, 4/8 kHz at 32-48 kHz.
	const double start_min = h->rate < 32000 ? 384000.0 : 512000.0;
	int a = nearest(start_min / h->rate) + offset[h->start], z;
	int d[64], e[64], n = 0, m = 0, master[65];

	if (h->stop < 14) {
		int base = nearest(2 * start_min / h->rate);

		if (!logarithmic_widths(d, base, 64, 13))
			return 0;
		z = base;
		for (int i = 0; i < h->stop; ++i)
			z += d[i];
	} else
		z = a * (h->stop == 14 ? 2 : 3);
	if (z > 64)
		z = 64;
	if (a < 1 || a > 32 || z <= a)
		return 0;
	if (h->freq_scale) {
		int bpo = 14 - 2 * h->freq_scale;
		int split = (double)z / a > 2.2449 ? 2 * a : z;

		n = count_bands(a, split, bpo, 1.0);
		if (!logarithmic_widths(d, a, split, n))
			return 0;
		if (split < z) {
			m = count_bands(split, z, bpo, h->alter ? 1.3 : 1.0);
			if (!logarithmic_widths(e, split, z, m) || n + m > 64)
				return 0;
			if (d[n - 1] > e[0]) {
				int v = d[n - 1] - e[0], lim = (e[m - 1] - e[0]) / 2;

				if (v > lim)
					v = lim;
				e[0] += v;
				e[m - 1] -= v;
				sort(e, m);
			}
			memcpy(d + n, e, (size_t)m * sizeof(int));
			n += m;
		}
	} else {
		int step = 1 + h->alter, diff = z - a;

		n = h->alter ? 2 * nearest(diff / 4.0) : 2 * (diff / 2);
		if (n < 1 || n > 64)
			return 0;
		for (int i = 0; i < n; ++i)
			d[i] = step;

		int rem = diff - step * n;

		for (int i = 0; rem && i < n; ++i) {
			if (rem > 0) {
				++d[n - 1 - i];
				--rem;
			} else {
				--d[i];
				++rem;
			}
		}
		if (rem)
			return 0;
	}
	master[0] = a;
	for (int i = 0; i < n; ++i) {
		if (d[i] < 1)
			return 0;
		master[i + 1] = master[i] + d[i];
	}
	if (master[n] != z || h->xover >= n)
		return 0;
	h->nh = n - h->xover;
	for (int i = 0; i <= h->nh; ++i)
		h->hi[i] = master[i + h->xover];
	h->nl = (h->nh + 1) / 2;
	h->lo[0] = h->hi[0];
	for (int i = 1; i <= h->nl; ++i)
		h->lo[i] = h->hi[2 * i - (h->nh & 1)];
	h->nq = nearest(h->noise_bands * log2((double)z / h->hi[0]));
	if (h->nq < 1)
		h->nq = 1;
	if (h->nq > h->nl)
		return 0;

	int idx = 0;

	h->noise[0] = h->lo[0];
	for (int i = 0; i < h->nq; ++i) {
		idx += (h->nl - idx) / (h->nq - i);
		h->noise[i + 1] = h->lo[idx];
	}
	return 1;
}

