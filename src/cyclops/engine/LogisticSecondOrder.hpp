/*
 * LogisticSecondOrder.hpp
 *
 * The second-order API of AbstractModelSpecifics (Newton plan 2.2, Phase 7) for logistic regression in double
 * precision: l = sum_k w_k (y_k eta_k - log(1 + exp(eta_k))), so g = X_F'(w (p - y)) and H = X_F' diag(w p (1 - p)) X_F,
 * with p read from e = offsExpXBeta as the coordinate-descent gradient reads it. Every call flushes a pending lazy
 * intercept first. Rows of weight 0 are skipped: under a fold fit with held-out rows unused their eta is stale. A
 * commit moves only the rows the direction moves (only the training rows when held-out rows are unused), then
 * starts a new drift epoch. Everything is computed from X's own column storage: the gradient, Hv, the diagonal and
 * the direction are column passes, and the dense Hessian block transposes a chunk of rows at a time.
 * Included at the end of ModelSpecifics.hpp, after GroupedSecondOrder.hpp.
 */

#ifndef LOGISTICSECONDORDER_HPP_
#define LOGISTICSECONDORDER_HPP_

namespace bsccs {

namespace logistic {
inline double log1pExp(double x) { // log(1 + exp(x)) without overflow
	return (x > 0.0) ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x));
}
} // namespace logistic

template <class BaseModel, typename RealType>
bool ModelSpecifics<BaseModel,RealType>::lrReady() const {
	return logisticSecondOrder && offsExpXBeta.size() >= K && hKWeight.size() == K && hXjY.size() >= J;
}


// Column passes over X's own storage (no row-wise copy: the full gradient of prox-Newton's violator check, Hv, the
// direction): the dot of column j with a row vector, and the row vector plus a times column j
template <class BaseModel, typename RealType>
double ModelSpecifics<BaseModel,RealType>::lrColumnDot(int j, const std::vector<double>& a, bool squared) const {
	// one loop per column format (no format test per entry): the same terms in the same order, rounded the same way
	auto pass = [&](auto it) {
		double sum = 0.0;
		for (; it; ++it) {
			const double x = static_cast<double>(it.value());
			sum = addProduct(sum, squared ? x * x : x, a[it.index()]);
		}
		return sum;
	};
	switch (hX.getFormatType(j)) {
		case INDICATOR : return pass(IndicatorIterator<RealType>(hX, j));
		case SPARSE : return pass(SparseIterator<RealType>(hX, j));
		case DENSE : return pass(DenseIterator<RealType>(hX, j));
		case INTERCEPT : return pass(InterceptIterator<RealType>(hX, j));
	}
	return 0.0;
}

template <class BaseModel, typename RealType>
void ModelSpecifics<BaseModel,RealType>::lrColumnAxpy(int j, double a, std::vector<double>& y) const {
	if (a == 0.0) {
		return;
	}
	for (GenericIterator<RealType> it(hX, j); it; ++it) {
		y[it.index()] += a * static_cast<double>(it.value());
	}
}

// w p (curvature = false) or w p (1 - p) (true) by row, 0 for rows of weight 0
template <class BaseModel, typename RealType>
void ModelSpecifics<BaseModel,RealType>::lrRowWeights(bool curvature, std::vector<double>& a) const {
	a.assign(K, 0.0);
	logistic::runTasks(lrPool.get(), (K + logistic::rowBlock - 1) / logistic::rowBlock, [&](size_t b, int) {
		for (size_t k = b * logistic::rowBlock; k < std::min(static_cast<size_t>(K), (b + 1) * logistic::rowBlock); ++k) {
			const double w = static_cast<double>(hKWeight[k]);
			if (w != 0.0) {
				const double p = readP(offsExpXBeta[k]);
				a[k] = curvature ? w * p * (1.0 - p) : w * p;
			}
		}
	});
}

template <class BaseModel, typename RealType>
bool ModelSpecifics<BaseModel,RealType>::lrFullGradient(const std::vector<int>& F, std::vector<double>& g) {
	flushIntercept();
	if (!lrReady()) {
		return false;
	}
	std::vector<double> a;
	lrRowWeights(false, a);
	g.resize(F.size());
	logistic::runTasks(lrPool.get(), (F.size() + logistic::columnBlock - 1) / logistic::columnBlock, [&](size_t b, int) {
		for (size_t p = b * logistic::columnBlock; p < std::min(F.size(), (b + 1) * logistic::columnBlock); ++p) {
			g[p] = lrColumnDot(F[p], a, false) - static_cast<double>(hXjY[F[p]]);
		}
	});
	return true;
}

// The duality-gap certificate of L1 logistic regression. With eta = o + X_F beta_F (o the fixed part: fixed
// coefficients, offsets), the problem min_beta_F sum_k w_k (log(1 + e^eta_k) - y_k eta_k) + sum_j lambda_j |beta_j| has
// the dual  max_theta  -sum_k w_k h(y_k - theta_k / w_k) - theta' o,  h(u) = u log u + (1 - u) log(1 - u),
// subject to |X_j' theta| <= lambda_j for the penalized columns of F and sum_k theta_k = 0 when an intercept is free
// (by Fenchel-Young, f(beta) >= that objective - beta_0 sum_k theta_k for any beta). A column with a lower bound
// l_j <= 0 (beta_j >= l_j) has the conjugate of lambda_j |b| over b >= l_j instead: X_j' theta <= lambda_j, and the
// dual loses -l_j max(0, -X_j' theta - lambda_j) (0 for l_j = 0); bounded unpenalized columns are excluded by the
// caller (dualEligible), since refitting a bounded intercept as free could leave a non-closing gap. A point from the current state:
// theta = s w (y - q), q = sigma(eta + c) + r / sum(w): c refits the free intercept alone and the residual r of that
// refit is shifted out, so sum_k theta_k = 0 whatever the refit reached (without a free intercept c = r = 0); s =
// min(1, lambda_j / |X_j' theta|) over the penalized columns, so y_k - theta_k / w_k stays in [0, 1]; and theta' o =
// theta' eta - sum_{j in F} beta_j X_j' theta. Any feasible theta bounds f*, so a poor refit only loosens the bound.
// False (no certificate) unless every row with weight has y in {0, 1}, both occur there when the intercept is free, the
// free intercept is one on every row (weighted or not), the shifted q stays in [0, 1], and every value is finite
template <class BaseModel, typename RealType>
bool ModelSpecifics<BaseModel,RealType>::dualObjective(const std::vector<int>& F, const std::vector<double>& lambda,
                                                        const std::vector<double>& lowerBound,
                                                        const std::vector<double>& beta, int intercept, double* dual) {
	if (!logisticSecondOrder) {
		return false;
	}
	flushIntercept();
	if (!lrReady() || lambda.size() != F.size() || beta.size() != F.size() || hXBeta.size() < K ||
			(!lowerBound.empty() && lowerBound.size() != F.size())) {
		return false;
	}
	double weightSum = 0.0, positive = 0.0;
	for (size_t k = 0; k < K; ++k) {
		const double w = static_cast<double>(hKWeight[k]);
		if (w == 0.0) continue;
		const double y = static_cast<double>(hY[k]);
		if (!(w > 0.0) || (y != 0.0 && y != 1.0) || !std::isfinite(static_cast<double>(hXBeta[k]))) {
			return false;
		}
		weightSum += w;
		positive += w * y;
	}
	if (intercept >= 0) {
		if (!(positive > 0.0 && positive < weightSum)) {
			return false; // no finite intercept refit
		}
		size_t entries = 0;
		for (GenericIterator<RealType> it(hX, F[intercept]); it; ++it) {
			if (static_cast<double>(it.value()) != 1.0) return false;
			++entries;
		}
		if (entries != K) {
			return false;
		}
	}
	auto sigma = [](double t) { // stable logistic function
		if (t >= 0.0) return 1.0 / (1.0 + std::exp(-t));
		const double e = std::exp(t);
		return e / (1.0 + e);
	};
	// sum_k w_k (y_k - sigma(eta_k + c)), compensated (Neumaier), and its derivative
	auto residual = [&](double c, double* curvature) {
		double sum = 0.0, compensation = 0.0, slope = 0.0;
		for (size_t k = 0; k < K; ++k) {
			const double w = static_cast<double>(hKWeight[k]);
			if (w == 0.0) continue;
			const double q = sigma(static_cast<double>(hXBeta[k]) + c);
			grouped::addCompensated(sum, compensation, w * (static_cast<double>(hY[k]) - q));
			slope += w * q * (1.0 - q);
		}
		if (curvature) *curvature = slope;
		return sum + compensation;
	};
	double c = 0.0;
	if (intercept >= 0) { // the residual decreases in c: bracket its root, then Newton kept inside the bracket
		double lo = 0.0, hi = 0.0;
		const double r0 = residual(0.0, nullptr);
		if (r0 > 0.0) {
			double step = 1.0;
			for (hi = 1.0; residual(hi, nullptr) > 0.0 && step < 1e3; step *= 2.0) { lo = hi; hi += step; }
		} else if (r0 < 0.0) {
			double step = 1.0;
			for (lo = -1.0; residual(lo, nullptr) < 0.0 && step < 1e3; step *= 2.0) { hi = lo; lo -= step; }
		}
		c = 0.5 * (lo + hi);
		for (int iteration = 0; iteration < 200 && r0 != 0.0; ++iteration) {
			double curvature = 0.0;
			const double r = residual(c, &curvature);
			if (r == 0.0) break;
			if (r > 0.0) lo = c; else hi = c;
			double next = (curvature > 0.0) ? c + r / curvature : 0.5 * (lo + hi);
			if (!(next > lo && next < hi)) next = 0.5 * (lo + hi);
			if (next == c || hi - lo <= 4.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(c))) {
				c = next;
				break;
			}
			c = next;
		}
	}
	const double shift = (intercept >= 0) ? residual(c, nullptr) / weightSum : 0.0;
	if (!std::isfinite(shift)) {
		return false;
	}
	std::vector<double> a(K, 0.0), q(K, 0.0);
	double thetaEta = 0.0, thetaEtaComp = 0.0;
	for (size_t k = 0; k < K; ++k) {
		const double w = static_cast<double>(hKWeight[k]);
		if (w == 0.0) continue;
		q[k] = sigma(static_cast<double>(hXBeta[k]) + c) + shift;
		if (!(q[k] >= 0.0 && q[k] <= 1.0)) return false;
		a[k] = w * (static_cast<double>(hY[k]) - q[k]);
		grouped::addCompensated(thetaEta, thetaEtaComp, a[k] * static_cast<double>(hXBeta[k]));
	}
	thetaEta += thetaEtaComp;
	double sActive = 1.0, sInactive = 1.0;
	auto boundOf = [&](size_t i) {
		return lowerBound.empty() ? -std::numeric_limits<double>::infinity() : lowerBound[i];
	};
	std::vector<double> dots(F.size());
	for (size_t i = 0; i < F.size(); ++i) {
		double dot = 0.0, dotComp = 0.0;
		for (GenericIterator<RealType> it(hX, F[i]); it; ++it) {
			grouped::addCompensated(dot, dotComp, static_cast<double>(it.value()) * a[it.index()]);
		}
		dot += dotComp;
		if (!std::isfinite(dot)) return false;
		dots[i] = dot;
		const double lb = boundOf(i);
		sActive = dualScaleLimit(sActive, dot, lambda[i], lb);
		// Columns strictly above a finite bound may also be scaled two-sidedly (a smaller valid scale avoids
		// amplifying rounding noise by -lb when a loose negative bound is inactive)
		sInactive = dualScaleLimit(sInactive, dot, lambda[i],
			(std::isfinite(lb) && beta[i] > lb) ? -std::numeric_limits<double>::infinity() : lb);
	}
	auto evaluateAt = [&](double s, double* out) {
		double value = 0.0, compensation = 0.0; // compensated (Neumaier)
		for (size_t k = 0; k < K; ++k) {
			const double w = static_cast<double>(hKWeight[k]);
			if (w == 0.0) continue;
			const double y = static_cast<double>(hY[k]);
			const double u = y - s * (y - q[k]);
			if (!(u >= 0.0 && u <= 1.0)) return false;
			grouped::addCompensated(value, compensation,
				-w * ((u > 0.0 ? u * std::log(u) : 0.0) + (u < 1.0 ? (1.0 - u) * std::log(1.0 - u) : 0.0)));
		}
		grouped::addCompensated(value, compensation, -s * thetaEta);
		for (size_t i = 0; i < F.size(); ++i) {
			grouped::addCompensated(value, compensation,
				dualCoordinateTerm(beta[i], s * dots[i], lambda[i], boundOf(i)));
		}
		*out = value + compensation;
		return std::isfinite(*out);
	};
	double best = -std::numeric_limits<double>::infinity();
	bool ok = false;
	double candidate = NAN;
	const double sAct = (sActive < 1.0) ? std::nextafter(sActive, 0.0) : sActive;
	if (evaluateAt(sAct, &candidate)) {
		best = candidate;
		ok = true;
	}
	if (sInactive < sActive) {
		const double sNudged = std::nextafter(sInactive, 0.0); // 1-ULP guard for extreme negative bounds
		if (evaluateAt(sNudged, &candidate)) {
			if (!ok || candidate > best) best = candidate;
			ok = true;
		}
	}
	if (!ok) return false;
	*dual = best;
	return true;
}

template <class BaseModel, typename RealType>
void ModelSpecifics<BaseModel,RealType>::setThreads(int threads) {
	if (!logisticSecondOrder || threads <= 1) {
		lrPool.reset();
	} else if (!lrPool || lrPool->size() != threads) {
		lrPool.reset(new WorkerPool(threads));
	}
}

template <class BaseModel, typename RealType>
bool ModelSpecifics<BaseModel,RealType>::lrHessianBlock(const std::vector<int>& F, std::vector<double>& H) {
	flushIntercept();
	if (!lrReady()) {
		return false;
	}
	const size_t n = F.size();
	if (n == 0) {
		H.clear();
		return true;
	}

	// H = X_F' diag(w p (1 - p)) X_F from each row's outer product. The rows of F's columns are transposed a chunk of
	// rows at a time into a small buffer (columns keep a cursor into their ascending rows), so no row-wise copy of X_F
	// is held: memory is the (permuted) block plus the buffer, then the block and H
	std::vector<const int*> rows(n);
	std::vector<const RealType*> values(n);
	std::vector<size_t> count(n), cursor(n, 0);
	double entries = 0.0;
	for (size_t p = 0; p < n; ++p) {
		const FormatType format = hX.getFormatType(F[p]);
		const bool dense = format == DENSE || format == INTERCEPT;
		rows[p] = dense ? nullptr : hX.getCompressedColumnVector(F[p]);
		values[p] = (format == SPARSE || format == DENSE) ? hX.getDataVector(F[p]) : nullptr;
		count[p] = dense ? K : hX.getNumberOfEntries(F[p]);
		entries += static_cast<double>(count[p]);
	}
	// The accumulation order of the columns: by entries, most first, so the pairs of the densest columns (most of the
	// work) fall in a block that stays in cache; each row then adds its pairs into whole columns of the upper
	// triangle, contiguous in memory (the order of F put each pair n doubles apart). Every entry is a sum over rows in
	// increasing order, whatever the order of the columns or the threads, so the block is the same bit for bit
	std::vector<size_t> order(n);
	std::iota(order.begin(), order.end(), 0);
	std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return count[a] > count[b]; });
	std::vector<double> permuted(n * n, 0.0);
	double* acc = permuted.data();

	const size_t chunk = std::max<size_t>(1024, std::min<size_t>(K, static_cast<size_t>(
		static_cast<double>(1 << 21) / std::max(entries / static_cast<double>(K), 1e-9)))); // about 2M entries
	std::vector<int> rowStart(chunk + 1);
	std::vector<int> position;
	std::vector<double> value;
	// Contiguous ranges of columns (in accumulation order), about equal in work, one task each: a column's pairs are
	// those with the earlier columns of its rows, about its entries times the entries of the denser columns in a row.
	// A task adds the pairs whose later column is in its range; in each row those are a run of the sorted positions.
	// On one thread the ranges are cache tiles, worth it only for a large block (every range passes over the rows):
	// one per 128 columns, at most 16 (measured best on real FeatureExtraction designs); with threads, 8 per thread,
	// at least 32 columns each
	const size_t tasks = lrPool ?
		std::max<size_t>(1, std::min<size_t>(8 * static_cast<size_t>(lrPool->size()), n / 32)) :
		std::max<size_t>(1, std::min<size_t>(16, n / 128));
	std::vector<size_t> rangeStart(tasks + 1, n); // the starts the loop below does not set stay n: empty ranges
	{
		std::vector<double> work(n);
		double before = 0.0, total = 0.0;
		for (size_t slot = 0; slot < n; ++slot) {
			const double c = static_cast<double>(count[order[slot]]);
			work[slot] = c * (before + 1.0);
			before += c / static_cast<double>(K);
			total += work[slot];
		}
		double run = 0.0;
		size_t task = 0;
		rangeStart[0] = 0;
		for (size_t slot = 0; slot < n && task + 1 < tasks; ++slot) {
			run += work[slot];
			while (task + 1 < tasks && run >= total * static_cast<double>(task + 1) / static_cast<double>(tasks)) {
				rangeStart[++task] = slot + 1;
			}
		}
	}
	for (size_t r0 = 0; r0 < K; r0 += chunk) {
		const size_t r1 = std::min(K, r0 + chunk);
		// The rows of the chunk in parts, one task each (more parts with more threads), each column's entries of a
		// part found by bisection. A part counts and fills only its own rows, and fills each row's positions in
		// accumulation order, as one pass over the columns does: the layout is the same for any number of parts
		const size_t parts = lrPool ? std::min<size_t>(4 * static_cast<size_t>(lrPool->size()), (r1 - r0 + 255) / 256) : 1;
		std::vector<size_t> partStart((parts + 1) * n); // entry of column p at the start of part q: [q * n + p]
		for (size_t p = 0; p < n; ++p) {
			for (size_t q = 0; q <= parts; ++q) {
				const size_t k = r0 + (r1 - r0) * q / parts;
				partStart[q * n + p] = (rows[p] == nullptr) ? k : (q == 0 ? cursor[p] :
					static_cast<size_t>(std::lower_bound(rows[p] + cursor[p], rows[p] + count[p], static_cast<int>(k)) - rows[p]));
			}
		}
		std::fill(rowStart.begin(), rowStart.end(), 0);
		logistic::runTasks(lrPool.get(), parts, [&](size_t q, int) { // count
			for (size_t p = 0; p < n; ++p) {
				for (size_t e = partStart[q * n + p]; e < partStart[(q + 1) * n + p]; ++e) {
					++rowStart[(rows[p] == nullptr ? e : static_cast<size_t>(rows[p][e])) - r0 + 1];
				}
			}
		});
		for (size_t i = 0; i < r1 - r0; ++i) {
			rowStart[i + 1] += rowStart[i];
		}
		position.resize(rowStart[r1 - r0]);
		value.resize(rowStart[r1 - r0]);
		std::vector<int> next(rowStart.begin(), rowStart.begin() + (r1 - r0));
		logistic::runTasks(lrPool.get(), parts, [&](size_t q, int) { // fill in accumulation order
			for (size_t slot = 0; slot < n; ++slot) {
				const size_t p = order[slot];
				for (size_t e = partStart[q * n + p]; e < partStart[(q + 1) * n + p]; ++e) {
					const size_t k = (rows[p] == nullptr) ? e : static_cast<size_t>(rows[p][e]);
					const int f = next[k - r0]++;
					position[f] = static_cast<int>(slot);
					value[f] = (values[p] == nullptr) ? 1.0 : static_cast<double>(values[p][e]);
				}
			}
		});
		for (size_t p = 0; p < n; ++p) {
			if (rows[p] != nullptr) cursor[p] = partStart[parts * n + p];
		}
		// task t adds the pairs whose later column is in its range: each entry has one owner
		auto accumulate = [&](size_t task, int) {
			const int lo = static_cast<int>(rangeStart[task]);
			const int hi = static_cast<int>(rangeStart[task + 1]);
			if (lo >= hi) {
				return;
			}
			for (size_t i = 0; i < r1 - r0; ++i) {
				const size_t k = r0 + i;
				const double w = static_cast<double>(hKWeight[k]);
				if (w == 0.0) {
					continue;
				}
				const double pk = readP(offsExpXBeta[k]);
				const double c = w * pk * (1.0 - pk);
				if (c == 0.0) {
					continue;
				}
				const int first = static_cast<int>(std::lower_bound(position.begin() + rowStart[i],
					position.begin() + rowStart[i + 1], lo) - position.begin());
				for (int a = first; a < rowStart[i + 1] && position[a] < hi; ++a) {
					const double ca = c * value[a];
					double* column = acc + static_cast<size_t>(position[a]) * n;
					for (int b = rowStart[i]; b <= a; ++b) {
						column[position[b]] += ca * value[b];
					}
				}
			}
		};
		if (lrPool) {
			lrPool->run(tasks, accumulate);
		} else {
			for (size_t task = 0; task < tasks; ++task) {
				accumulate(task, 0);
			}
		}
	}
	// the upper triangle, in accumulation order, back to the order of F
	std::vector<int>().swap(position);
	std::vector<double>().swap(value);
	H.resize(n * n); // every entry is written below
	std::vector<size_t> slotOf(n);
	for (size_t slot = 0; slot < n; ++slot) {
		slotOf[order[slot]] = slot;
	}
	logistic::runTasks(lrPool.get(), (n + 63) / 64, [&](size_t c, int) {
		for (size_t b = c * 64; b < std::min(n, (c + 1) * 64); ++b) {
			for (size_t a = 0; a < n; ++a) {
				const size_t sa = slotOf[a], sb = slotOf[b];
				H[a + b * n] = (sa <= sb) ? permuted[sa + sb * n] : permuted[sb + sa * n];
			}
		}
	});
	return true;
}

template <class BaseModel, typename RealType>
bool ModelSpecifics<BaseModel,RealType>::lrHessianVector(const std::vector<int>& F, const std::vector<double>& v,
                                                         std::vector<double>& Hv) {
	flushIntercept();
	if (!lrReady() || v.size() != F.size()) {
		return false;
	}
	std::vector<double> c, z(K, 0.0);
	lrRowWeights(true, c);
	for (size_t p = 0; p < F.size(); ++p) {
		lrColumnAxpy(F[p], v[p], z);
	}
	for (size_t k = 0; k < K; ++k) {
		z[k] *= c[k];
	}
	Hv.resize(F.size());
	for (size_t p = 0; p < F.size(); ++p) {
		Hv[p] = lrColumnDot(F[p], z, false);
	}
	return true;
}

template <class BaseModel, typename RealType>
bool ModelSpecifics<BaseModel,RealType>::lrHessianDiagonal(const std::vector<int>& F, std::vector<double>& h) {
	flushIntercept();
	if (!lrReady()) {
		return false;
	}
	std::vector<double> c;
	lrRowWeights(true, c);
	h.resize(F.size());
	for (size_t p = 0; p < F.size(); ++p) {
		h[p] = lrColumnDot(F[p], c, true);
	}
	return true;
}

template <class BaseModel, typename RealType>
bool ModelSpecifics<BaseModel,RealType>::lrSetDirection(const std::vector<int>& F, const std::vector<double>& d) {
	flushIntercept();
	if (!lrReady() || d.size() != F.size()) {
		return false;
	}
	lrDirection.assign(K, 0.0);
	for (size_t p = 0; p < F.size(); ++p) {
		lrColumnAxpy(F[p], d[p], lrDirection);
	}
	gsHasDirection = true;
	return true;
}

template <class BaseModel, typename RealType>
double ModelSpecifics<BaseModel,RealType>::lrTrialLogLikelihood(double t) {
	flushIntercept();
	if (!lrReady() || !gsHasDirection || lrDirection.size() != K) {
		return std::numeric_limits<double>::quiet_NaN();
	}
	auto term = [&](size_t k, double w) { // row k's term (weight w != 0), on either path
		const double eta = static_cast<double>(hXBeta[k]) + t * lrDirection[k];
		return w * (static_cast<double>(hY[k]) * eta - logistic::log1pExp(eta));
	};
	double sum = 0.0, compensation = 0.0;
	if (lrPool) { // the terms on the threads (elementwise), then the same compensated sum in row order here, a window
		// of at most termWindow rows at a time (bounded memory)
		const size_t window = std::min(static_cast<size_t>(K), logistic::termWindow);
		lrTerm.resize(window);
		lrUse.resize(window);
		for (size_t k0 = 0; k0 < K; k0 += window) {
			const size_t k1 = std::min(static_cast<size_t>(K), k0 + window);
			logistic::runTasks(lrPool.get(), (k1 - k0 + logistic::rowBlock - 1) / logistic::rowBlock, [&](size_t b, int) {
				for (size_t k = k0 + b * logistic::rowBlock; k < std::min(k1, k0 + (b + 1) * logistic::rowBlock); ++k) {
					const double w = static_cast<double>(hKWeight[k]);
					lrUse[k - k0] = w != 0.0;
					if (w != 0.0) {
						lrTerm[k - k0] = term(k, w);
					}
				}
			});
			for (size_t k = k0; k < k1; ++k) {
				if (lrUse[k - k0]) grouped::addCompensated(sum, compensation, lrTerm[k - k0]);
			}
		}
		return sum + compensation;
	}
	for (size_t k = 0; k < K; ++k) {
		const double w = static_cast<double>(hKWeight[k]);
		if (w != 0.0) {
			grouped::addCompensated(sum, compensation, term(k, w));
		}
	}
	return sum + compensation;
}

template <class BaseModel, typename RealType>
bool ModelSpecifics<BaseModel,RealType>::lrCommitStep(double t) {
	flushIntercept();
	if (!lrReady() || !gsHasDirection || lrDirection.size() != K) {
		return false;
	}
	logistic::runTasks(lrPool.get(), (K + logistic::rowBlock - 1) / logistic::rowBlock, [&](size_t b, int) {
		for (size_t k = b * logistic::rowBlock; k < std::min(static_cast<size_t>(K), (b + 1) * logistic::rowBlock); ++k) {
			if (lrDirection[k] == 0.0 || (trainingRowsOnly && hKWeight[k] == static_cast<RealType>(0))) {
				continue; // held-out rows stay as coordinate descent leaves them
			}
			hXBeta[k] += static_cast<RealType>(t * lrDirection[k]);
			offsExpXBeta[k] = BaseModel::getOffsExpXBeta(hOffs.data(), hXBeta[k], hY[k], static_cast<int>(k));
		}
	});
	denominatorsStale = true; // denomPid = 1 + e, rebuilt on demand
	restartDrift();           // e rebuilt
	makeDirty();
	return true;
}

template <class BaseModel, typename RealType>
double ModelSpecifics<BaseModel,RealType>::lrDirectionMaxAbs() const {
	if (!gsHasDirection || lrDirection.size() != K) {
		return std::numeric_limits<double>::quiet_NaN();
	}
	double largest = 0.0;
	for (size_t k = 0; k < K; ++k) {
		if (hKWeight[k] != static_cast<RealType>(0)) {
			largest = std::max(largest, std::abs(lrDirection[k]));
		}
	}
	return largest;
}

template <class BaseModel, typename RealType>
double ModelSpecifics<BaseModel,RealType>::lrNewtonCostRatio(const std::vector<int>& F, bool conjugateGradient,
                                                             bool preconditioned) {
	if (!lrReady()) {
		return std::numeric_limits<double>::quiet_NaN();
	}
	// Per-unit costs in ns: a CCD visit per entry; for one Newton iteration, row outer products and the Cholesky
	// factor (dense) or about 45 Hv of two passes over the entries and two over the rows (CG), the gradient, and
	// per row the direction, two trials (log1p, exp) and the commit's exp
	const double aCycle = 4.0, aRows = 0.75, aCholesky = 0.035, aLinear = 1.0, aRow = 2.0, aAll = 40.0;
	std::vector<int> count(K, 0); // entries of F by row
	double entries = 0.0;
	for (int j : F) {
		for (GenericIterator<RealType> it(hX, j); it; ++it) {
			++count[it.index()];
			entries += 1.0;
		}
	}
	double rows = 0.0;
	for (size_t k = 0; k < K; ++k) {
		rows += 0.5 * static_cast<double>(count[k]) * static_cast<double>(count[k]);
	}
	const double f = static_cast<double>(F.size());
	const double fixed = 2.0 * aLinear * entries + aAll * static_cast<double>(K);
	const double newton = conjugateGradient ?
		45.0 * (2.0 * aLinear * entries + 2.0 * aRow * static_cast<double>(K)) + fixed :
		aRows * rows + aCholesky * f * f * f / 3.0 + fixed;
	return (entries > 0.0) ? newton / (aCycle * entries) : std::numeric_limits<double>::quiet_NaN();
}

} // namespace bsccs

#endif /* LOGISTICSECONDORDER_HPP_ */
