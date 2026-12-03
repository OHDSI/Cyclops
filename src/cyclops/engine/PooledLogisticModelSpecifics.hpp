/*
 * PooledLogisticModelSpecifics.hpp
 *
 * CPU engine for pooled logistic regression ("plr"): a binary regression (logit or cloglog link) over the
 * person-interval rows of each subject, without expanding the covariates to those rows. A row of X is a subject;
 * the rows of each subject (PooledRows.h), explicit or implicit, carry an interval into a small dense time basis T.
 * A column j has a time-basis column b(j) (time main effects, and time x covariate interactions, whose X column
 * holds the covariate's values) or none, and enters row r of subject i as x_ij T[t_r, b(j)] (or x_ij). With slot
 * s(j) = b(j) + 1 (0 without a time-basis column), tau_0 = 1 and tau_{b + 1}(t) = T[t, b], the linear predictor of
 * row r is
 *
 *     eta_r = offset_r + sum_s tau_s(t_r) state_is,     state_is = sum_{j: s(j) = s} x_ij beta_j.
 *
 * The state (subjects x S, S = B + 1) is stored with exp(eta_r) in two exact factors, E_i = exp(state_i0 +
 * offset_i) per subject and R_r = exp(eta_r - state_i0 - offset_i) per row (kept only with a time basis or row
 * offsets), each recomputed from the state when it changes. An update of a column without a time-basis column
 * costs one exp per entry (O(nnz_j)); a time column recomputes R_r on the rows where its basis is not 0. The
 * gradient and Hessian of column j cost O(rows of the subjects in column j), a product and a division per row.
 * Under the cloglog link the non-event rows of a subject contribute -E_i A_i, A_i = sum over those rows of
 * w_r R_r, cached per subject, so a column without a time-basis column costs O(nnz_j (1 + events)), as for
 * Poisson and Cox.
 *
 * Second-order kernels (logit link, double precision) use the per-subject slot sums
 * M_ss' = sum_r w_r d2_r tau_s tau_s', so a Hessian block costs O(rows x S^2 + sum_i nnz_i^2), not
 * O(rows x nnz^2) as on the expanded rows.
 *
 * Subclass of the logistic ModelSpecifics, which keeps the weights of the subjects (case weights and
 * cross-validation folds); every per-row computation is overridden here, and the optimizations of the logistic
 * engine that read its per-row state (lazy intercept, fold partitions) are off. Zero certificates
 * (CyclicCoordinateDescent::certifiedZero()) have drift bounds of their own here (recordDrift()).
 *
 * Parents (PooledRows.h): consecutive subjects may share a parent, and an entry of a parent column, stored at its
 * parent's first subject, stands for every subject of the parent (Column::end(), PieceIterator). Every column with a
 * time-basis column is then a parent column, and the subject columns are slot 0, so the state is kept per parent
 * where it can be: parentState (P x S) holds a_p, the parent columns' part of slot 0, and the time slots;
 * pieceState (K) holds b_i, the subject columns' part of slot 0. E_i = F_p G_i with F_p = exp(a_p) per parent and
 * G_i = exp(b_i + offset_i) per subject, computed where it is read, so an update of a slot-0 parent column costs one
 * exp per parent and nothing per subject; R_r is computed from the parent's time slots, a parent's rows at a time.
 * The intercept, the same on every subject, is held in a_p too. The gradient of a parent entry is one pass over its
 * parent's rows (PooledRows gives each row's subject). The second-order kernels sum the slots per parent
 * (forParentRows()): a parent's S x S slot sums once, and per subject only what its slot-0 columns need. Without
 * parents everything is as above.
 */

#ifndef POOLEDLOGISTICMODELSPECIFICS_HPP_
#define POOLEDLOGISTICMODELSPECIFICS_HPP_

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "ModelSpecifics.h"
#include "PieceIterator.h"

// A loop the compiler must not vectorize: a running sum of products that has to be added as the serial code adds it
#if defined(__clang__)
#define PLR_SCALAR_LOOP _Pragma("clang loop vectorize(disable) interleave(disable)")
#elif defined(__GNUC__) && __GNUC__ >= 14
#define PLR_SCALAR_LOOP _Pragma("GCC novector")
#else
#define PLR_SCALAR_LOOP
#endif

namespace bsccs {

template <typename RealType>
class PooledLogisticModelSpecifics :
        public ModelSpecifics<LogisticRegression<RealType>, RealType> {
public:
    typedef ModelSpecifics<LogisticRegression<RealType>, RealType> Base;

    struct Column { // a column's entries: their subjects (none: dense, all K) and values (none: 1); an entry stands
                    // for subjects [row(q), end(q)): its own, or a parent column's its parent's
        const int* rows;
        const RealType* values;
        size_t n;
        const PooledRows* parents = nullptr; // a parent column
        size_t row(size_t q) const { return rows ? static_cast<size_t>(rows[q]) : q; }
        size_t end(size_t q) const { return parents ? parents->parentEnd(row(q)) : row(q) + 1; }
        double value(size_t q) const { return values ? static_cast<double>(values[q]) : 1.0; }
    };

    PooledLogisticModelSpecifics(const ModelData<RealType>& input)
        : Base(input), pooled(input.getPooledRows()) { }

    virtual ~PooledLogisticModelSpecifics() { }

    AbstractModelSpecifics* clone(ComputeDeviceArguments computeDevice) const {
        auto copy = new PooledLogisticModelSpecifics<RealType>(this->modelData);
        copy->setLegacy(this->legacy);
        return copy;
    }

    void initialize(int iN, int iK, int iJ, const void* iXi, double* iNumerPid, double* iNumerPid2,
                    double* iDenomPid, double* iXjY, std::vector<std::vector<int>* >* iSparseIndices,
                    const int* iPid, double* iOffsExpXBeta, double* iXBeta, double* iOffs, double* iBeta,
                    const double* iY) {
        Base::initialize(iN, iK, iJ, iXi, iNumerPid, iNumerPid2, iDenomPid, iXjY, iSparseIndices, iPid,
                         iOffsExpXBeta, iXBeta, iOffs, iBeta, iY);
        if (!pooled.loaded || pooled.rowStart.size() != K + 1) {
            throw std::logic_error("Pooled logistic regression needs the rows of each subject");
        }
        B = pooled.basisColumns;
        S = B + 1;
        slotOf.assign(J, 0);
        for (const auto& column : pooled.timeColumns) {
            slotOf[this->modelData.getColumnIndex(column.first)] = column.second + 1;
        }
        parents = pooled.hasParents();
        isParent = parents ? this->modelData.pooledParentColumns() : std::vector<char>(J, 0);
        P = parents ? pooled.parentStart.size() - 1 : 0;
        parentLevel = isParent;
        parentFirst.clear();
        if (parents) { // the intercept is the same on every subject of a parent: its x beta is held in a_p
            for (size_t j = 0; j < J; ++j) {
                if (hX.getFormatType(static_cast<int>(j)) == INTERCEPT) parentLevel[j] = 1;
            }
            parentFirst.assign(pooled.parentStart.begin(), pooled.parentStart.end() - 1);
        }
        maxSubjectOffset = 0.0; // (here, not in buildDrift(): productsMayNotBeNormal() reads it in every fit)
        for (double o : pooled.subjectOffset) maxSubjectOffset = std::max(maxSubjectOffset, std::abs(o));
        state.assign(parents ? 0 : K * S, 0.0);
        parentState.assign(P * S, 0.0);
        pieceState.assign(parents ? K : 0, 0.0);
        parentExp.assign(P, 1.0);
        pieceExp.assign(parents ? K : 0, 1.0);
        eventStart.assign(K + 1, 0);
        eventRow.clear();
        eventWeight.assign(K, 0.0);
        maxSubjectRows = 1;
        for (size_t i = 0; i < K; ++i) {
            maxSubjectRows = std::max<size_t>(maxSubjectRows, pooled.rowStart[i + 1] - pooled.rowStart[i]);
            for (size_t r = pooled.rowStart[i]; r < pooled.rowStart[i + 1]; ++r) {
                if (pooled.eventOf(i, r, hY[i])) {
                    eventRow.push_back(r);
                    eventWeight[i] += rowWeight(r);
                }
            }
            eventStart[i + 1] = eventRow.size();
        }
        maxParentRows = maxSubjectRows;
        maxParentPieces = 1;
        colPieces.assign(parents ? J : 0, 0);
        if (parents) {
            for (size_t p = 0; p < P; ++p) {
                const size_t i0 = pooled.parentStart[p], i1 = pooled.parentStart[p + 1];
                maxParentPieces = std::max(maxParentPieces, i1 - i0);
                maxParentRows = std::max(maxParentRows, pooled.rowStart[i1] - pooled.rowStart[i0]);
            }
            for (size_t j = 0; j < J; ++j) {
                const FormatType format = hX.getFormatType(static_cast<int>(j));
                if (isParent[j] && format != SPARSE && format != INDICATOR) { // (made dense after loading)
                    throw std::logic_error("A parent column must be sparse or indicator");
                }
                const Column col = column(static_cast<int>(j));
                for (size_t q = 0; q < col.n; ++q) colPieces[j] += col.end(q) - col.row(q);
            }
        }
        intervalSlotStart.assign(1, 0);
        intervalSlot.clear();
        intervalTau.clear();
        if (parents) {
            const size_t T = (B > 0) ? pooled.basis.size() / B : 1;
            for (size_t t = 0; t < T; ++t) {
                intervalSlot.push_back(0);
                intervalTau.push_back(1.0);
                for (int b = 0; b < B; ++b) {
                    const double v = basisValue(static_cast<int>(t), b);
                    if (v == 0.0) continue;
                    intervalSlot.push_back(b + 1);
                    intervalTau.push_back(v);
                }
                intervalSlotStart.push_back(intervalSlot.size());
            }
        }
        subjectExp.assign(parents ? 0 : K, 1.0); // with parents E_i = F_p G_i where it is read (expOf())
        rowExp.assign((B > 0 || !pooled.rowOffset.empty()) ? pooled.rows() : 0, 1.0);
        if (pooled.cloglog) nonEvent.assign(K, 0.0);
        this->driftTracking = false; // the drift structures are built when tracking is next switched on
        driftBuilt = false;
        maxAbsStateSlot.assign(S, 0.0);
        refreshAll();
        rowWiseF.clear();
        rowStartF.clear();
        pieceStartF.clear();
        spareF.clear();
        spareRowStartF.clear();
        sparePieceStartF.clear();
        hasDirection = false;
    }

    // One coordinate's gradient and Hessian, of a large column on the threads (coordinateTasks()): the same sums
    void computeGradientAndHessian(int index, double* ogradient, double* ohessian, bool useWeights) {
        const Column col = column(index);
        const size_t tasks = coordinateTasks(entryWork(index, col));
        if (tasks > 1) {
            parallelGradient(index, col, tasks, ogradient, ohessian);
        } else {
            gradientTerms<false>(index, col, 0, col.n, ogradient, ohessian, nullptr);
        }
        noteHessian(index, *ohessian);
    }

    // The terms of entries [q0, q1) of column index, in the order the gradient adds them: a d1 to the gradient and
    // b d2 to the Hessian, for a row, or for all the rows of an entry's subject at once (the logit sums of p - y and
    // p (1 - p) over its rows, or the cloglog factorization), or under the logit link for all the rows of a parent
    // entry's parent at once (parentTerms()). Keep = false: adds them, into *ogradient and *ohessian (the serial
    // pass); Keep = true: appends their factors to *keep in that order, for parallelGradient(). One body for both, so
    // the threads compute every term in the serial pass's expressions
    struct Term {
        double a, d1, b, d2;
    };

    template <bool Keep>
    void gradientTerms(int index, const Column& col, size_t q0, size_t q1, double* ogradient, double* ohessian,
                       std::vector<Term>* keep) const {
        if (col.parents && !pooled.cloglog) {
            parentTerms<Keep>(index, col, q0, q1, ogradient, ohessian, keep);
        } else if (col.parents) {
            subjectTerms<Keep, true, true>(index, col, q0, q1, ogradient, ohessian, keep);
        } else if (parents) {
            subjectTerms<Keep, false, true>(index, col, q0, q1, ogradient, ohessian, keep);
        } else {
            subjectTerms<Keep, false, false>(index, col, q0, q1, ogradient, ohessian, keep);
        }
    }

    // gradientTerms() by subject: entry q's subject (Parents: a parent column's entry, each subject of its parent,
    // under the cloglog link), the terms of its rows. Without parents the loop over an entry's subjects runs once, a
    // constant. Factored: the engine has parents, E_i = F_p G_i (expOf()); else E_i is read from subjectExp, with no
    // test per subject
    template <bool Keep, bool Parents, bool Factored>
    void subjectTerms(int index, const Column& col, size_t q0, size_t q1, double* ogradient, double* ohessian,
                      std::vector<Term>* keep) const {
        const int s = slotOf[index];
        const double* rw = pooled.rowWeight.empty() ? nullptr : pooled.rowWeight.data();
        const double* re = rowExp.empty() ? nullptr : rowExp.data();
        double gradient = 0.0, hessian = 0.0;
        for (size_t q = q0; q < q1; ++q) {
            for (size_t i = col.row(q), iEnd = Parents ? col.end(q) : i + 1; i < iEnd; ++i) { // the subjects of entry q
                const size_t r0 = pooled.rowStart[i], r1 = pooled.rowStart[i + 1];
                auto addSubject = [&](double a, double d1, double b, double d2) {
                    if (Keep) {
                        keep->push_back(Term{a, d1, b, d2});
                    } else {
                        gradient += a * d1;
                        hessian += b * d2;
                    }
                };
                const double sw = subjectWeight(i);
                if (sw == 0.0) continue;
                const double x = col.value(q);
                const double Ei = Factored ? expOf(i) : subjectExp[i];
                if (pooled.cloglog && s == 0) { // the non-event rows factorize
                    double g = Ei * nonEvent[i], h = g;
                    for (size_t e = eventStart[i]; e < eventStart[i + 1]; ++e) {
                        const size_t r = eventRow[e];
                        double loss, d1, d2;
                        cloglogEvent(eta(i, r, pooled.intervalOf(i, r)), &loss, &d1, &d2);
                        g += rowWeight(r) * d1;
                        h += rowWeight(r) * d2;
                    }
                    addSubject(sw * x, g, sw * x * x, h);
                } else if (!pooled.cloglog && s == 0 && Ei > 0.0 && Ei < std::numeric_limits<double>::max()) {
                    double g = -eventWeight[i], h = 0.0; // sum_r w_r (p_r - y_r), sum_r w_r p_r (1 - p_r)
                    for (size_t r = r0; r < r1; ++r) {
                        const double e = re ? Ei * re[r] : Ei;
                        const double p = std::isinf(e) ? 1.0 : e / (1.0 + e); // R_r may overflow
                        const double w = rw ? rw[r] : 1.0;
                        g += w * p;
                        h += w * p * (1.0 - p);
                    }
                    addSubject(sw * x, g, sw * x * x, h);
                } else {
                    for (size_t r = r0; r < r1; ++r) {
                        const int t = pooled.intervalOf(i, r);
                        const double z = x * tau(t, s);
                        if (z == 0.0) continue;
                        double d1, d2;
                        rowDerivativesAt(Ei, i, r, t, &d1, &d2);
                        const double w = sw * (rw ? rw[r] : 1.0);
                        const double a = w * z, b = w * z * z;
                        if (Keep) {
                            keep->push_back(Term{a, d1, b, d2});
                        } else {
                            gradient += a * d1;
                            hessian += b * d2;
                        }
                    }
                }
            }
        }
        if (!Keep) {
            *ogradient = gradient;
            *ohessian = hessian;
        }
    }

    // gradientTerms() of a parent-level column under the logit link: for entry q, g = sum_r w_r tau d1_r and h = sum_r
    // w_r tau^2 d2_r over the rows of its parent in one pass (each row's subject, interval and outcome from
    // PooledRows; a time slot: the rows where tau != 0), then the term (x, g, x^2, h). With R_r, subject weights, no
    // row weights and every E_i a normal number, parentTermsNormal()
    template <bool Keep>
    void parentTerms(int index, const Column& col, size_t q0, size_t q1, double* ogradient, double* ohessian,
                     std::vector<Term>* keep) const {
        const int s = slotOf[index];
        const double* rw = pooled.rowWeight.empty() ? nullptr : pooled.rowWeight.data();
        const double* re = rowExp.empty() ? nullptr : rowExp.data();
        const RealType* kw = hKWeight.size() == K ? hKWeight.data() : nullptr;
        if (re && !rw && kw && !productsMayNotBeNormal()) {
            if (s == 0) {
                parentTermsNormal<Keep, false>(s, col, q0, q1, re, kw, ogradient, ohessian, keep);
            } else {
                parentTermsNormal<Keep, true>(s, col, q0, q1, re, kw, ogradient, ohessian, keep);
            }
            return;
        }
        const int* subject = pooled.rowSubject.data();
        const int* interval = pooled.interval.data();
        const char* event = pooled.event.data();
        double gradient = 0.0, hessian = 0.0;
        for (size_t q = q0; q < q1; ++q) {
            const double x = col.value(q);
            const double Fp = parentExp[parentIndex(col.row(q))];
            double g = 0.0, h = 0.0;
            for (size_t r = pooled.rowStart[col.row(q)], r1 = pooled.rowStart[col.end(q)]; r < r1; ++r) {
                const size_t i = static_cast<size_t>(subject[r]);
                double ts = 1.0;
                if (s > 0) {
                    ts = basisValue(interval[r], s - 1);
                    if (ts == 0.0) continue;
                }
                const double w = (kw ? static_cast<double>(kw[i]) : 1.0) * (rw ? rw[r] : 1.0);
                if (w == 0.0) continue;
                const double Ei = Fp * pieceExp[i];
                double d1, d2;
                if (Ei > 0.0 && Ei < std::numeric_limits<double>::max()) { // rowDerivativesAt()'s, inline
                    const double e = re ? Ei * re[r] : Ei;
                    const double p = std::isinf(e) ? 1.0 : e / (1.0 + e); // R_r may overflow
                    d1 = p - static_cast<double>(event[r]);
                    d2 = p * (1.0 - p);
                } else {
                    rowDerivativesAt(Ei, i, r, interval[r], &d1, &d2);
                }
                g += w * ts * d1;
                h += w * ts * ts * d2;
            }
            if (Keep) {
                keep->push_back(Term{x, g, x * x, h});
            } else {
                gradient += x * g;
                hessian += x * x * h;
            }
        }
        if (!Keep) {
            *ogradient = gradient;
            *ohessian = hessian;
        }
    }

    // parentTerms() when every E_i = F_p G_i is a normal number (productsMayNotBeNormal() false: |a_p| and |b_i| are
    // within maxAbsStateSlot[0] at all times), so that its loop takes the inline branch on every row, with R_r and
    // subject weights and no row weights: the same terms from the same expressions, so the same bits, without that
    // loop's tests per row and, in slot 0 (TimeSlot false), its multiplications by tau = 1 (exact)
    template <bool Keep, bool TimeSlot>
    void parentTermsNormal(int s, const Column& col, size_t q0, size_t q1, const double* re, const RealType* kw,
                           double* ogradient, double* ohessian, std::vector<Term>* keep) const {
        const int* subject = pooled.rowSubject.data();
        const int* interval = pooled.interval.data();
        const char* event = pooled.event.data();
        double gradient = 0.0, hessian = 0.0;
        for (size_t q = q0; q < q1; ++q) {
            const double x = col.value(q);
            const double Fp = parentExp[parentIndex(col.row(q))];
            double g = 0.0, h = 0.0;
            for (size_t r = pooled.rowStart[col.row(q)], r1 = pooled.rowStart[col.end(q)]; r < r1; ++r) {
                const double ts = TimeSlot ? basisValue(interval[r], s - 1) : 1.0;
                if (TimeSlot && ts == 0.0) continue;
                const size_t i = static_cast<size_t>(subject[r]);
                const double w = static_cast<double>(kw[i]);
                if (w == 0.0) continue;
                const double e = (Fp * pieceExp[i]) * re[r];
                const double p = std::isinf(e) ? 1.0 : e / (1.0 + e); // R_r may overflow
                const double d1 = p - static_cast<double>(event[r]);
                const double d2 = p * (1.0 - p);
                if (TimeSlot) {
                    g += w * ts * d1;
                    h += w * ts * ts * d2;
                } else {
                    g += w * d1;
                    h += w * d2;
                }
            }
            if (Keep) {
                keep->push_back(Term{x, g, x * x, h});
            } else {
                gradient += x * g;
                hessian += x * x * h;
            }
        }
        if (!Keep) {
            *ogradient = gradient;
            *ohessian = hessian;
        }
    }

    // The terms on the threads, a contiguous range of entries per task (gradientTerms<true>()), then added here in
    // task order, so in the serial pass's order, with its products a d1 and b d2. Each sum gets the same terms in the
    // same order, so it is the same bit for bit, whatever the number of tasks (no sum is split between tasks). The
    // loop is kept scalar (PLR_SCALAR_LOOP), as the serial pass is: clang otherwise vectorizes the products and keeps
    // the adds in order, which is allowed but leaves them unfused where the serial pass fuses each product with its add
    // (a fused multiply-add): the sums then differ in the last bits (measured). The terms are kept for a window of
    // entries at a time, of at most termWindow rows (a term per row at most), and added before the next window's are
    // computed: the same sums in the same order, in bounded memory
    void parallelGradient(int index, const Column& col, size_t tasks, double* ogradient, double* ohessian) {
        if (termsOf.size() < tasks) termsOf.resize(tasks);
        const size_t window = logistic::termWindow;
        const size_t maxEntryRows = col.parents ? maxParentRows : maxSubjectRows; // the most rows of an entry
        double gradient = 0.0, hessian = 0.0;
        for (size_t w0 = 0, w1; w0 < col.n; w0 = w1) {
            if (pooled.rows() <= window || (col.n - w0) * maxEntryRows <= window) {
                w1 = col.n;
            } else if (window / maxEntryRows >= coordinateMinEntries) {
                w1 = w0 + window / maxEntryRows;
            } else { // long subjects: count the rows (at least one entry)
                size_t rows = 0;
                for (w1 = w0; w1 < col.n; ++w1) {
                    rows += pooled.rowStart[col.end(w1)] - pooled.rowStart[col.row(w1)];
                    if (rows > window && w1 > w0) break;
                }
            }
            const size_t n = w1 - w0;
            pool->run(tasks, [&](size_t task, int) {
                termsOf[task].clear();
                gradientTerms<true>(index, col, w0 + n * task / tasks, w0 + n * (task + 1) / tasks, nullptr, nullptr,
                                    &termsOf[task]);
            }, static_cast<int>(tasks));
            for (size_t task = 0; task < tasks; ++task) {
                const std::vector<Term>& terms = termsOf[task];
                PLR_SCALAR_LOOP
                for (size_t k = 0; k < terms.size(); ++k) {
                    gradient += terms[k].a * terms[k].d1;
                    hessian += terms[k].b * terms[k].d2;
                }
            }
        }
        *ogradient = gradient;
        *ohessian = hessian;
    }

    // For recordDrift(): column index's Hessian at this state. On the calling thread after a coordinate's gradient
    // (the threads of parallelGradient() do not write it); concurrent calls from computeGradientsAndHessians() write
    // distinct indices
    void noteHessian(int index, double hessian) {
        if (this->driftTracking) {
            hessianVersion[index] = colIndicator[index] ? this->expVersion : -1;
            hessianValue[index] = hessian;
        }
    }

    // Threads: the gradients of several coordinates at once (each only reads the state; computeGradientsAndHessians()),
    // a large coordinate's gradient and update (coordinateTasks()), and the second-order kernels; results are the
    // same on any number of threads. setSecondOrderThreads() (cross-validation folds and bootstrap replicates, which
    // already run in parallel) gives them to the second-order kernels and to several coordinates' gradients at once
    // (used only where the fit's coordinate descent has more than one thread: the bootstrap replicates on the fit
    // itself), not to a single coordinate's gradient and update
    void setThreads(int threads) {
        if (threads <= 1) {
            pool.reset();
        } else if (!pool || pool->size() != threads) {
            pool.reset(new WorkerPool(threads));
        }
        coordinateThreads = true;
    }

    void setSecondOrderThreads(int threads) {
        setThreads(threads);
        coordinateThreads = false; // measured: no faster, and more CPU, with a fold's spare threads in its CCD
    }

    bool supportsConcurrentGradients() const { return pool != nullptr; }

    bool computeGradientsAndHessians(const std::vector<int>& indices, std::vector<GradientHessian>& gh,
                                     bool useWeights) {
        if (!pool) return false;
        gh.resize(indices.size());
        pool->run(indices.size(), [&](size_t task, int) { // each coordinate on one thread
            const int index = indices[task];
            const Column col = column(index);
            gradientTerms<false>(index, col, 0, col.n, &gh[task].first, &gh[task].second, nullptr);
            noteHessian(index, gh[task].second);
        });
        return true;
    }

    void updateXBeta(double delta, int index, bool useWeights) {
        axpyXBeta(delta, index);
    }

    // An update of column j by beta: one pass over its entries, a large column's on the threads (coordinateTasks();
    // each entry is a distinct subject, whose state, E_i, R_r and A_i it alone writes, so the values do not depend on
    // the threads). The running maximum of |state| (zero certificates) is a maximum over the tasks' maxima, and while
    // tracking drift the count of E_i and R_r that are not normal numbers a sum of the tasks' integer counts: exact
    void axpyXBeta(const double beta, const int j) {
        if (beta == 0.0) return;
        const int s = slotOf[j];
        const Column col = column(j);
        const bool tracking = this->driftTracking;
        const long before = nonNormal;
        double largest = 0.0;
        long change = 0;
        const size_t tasks = coordinateTasks(entryWork(j, col));
        if (tasks > 1) {
            std::vector<double> largestOf(tasks, 0.0);
            std::vector<long> changeOf(tasks, 0);
            pool->run(tasks, [&](size_t task, int) {
                const size_t q0 = col.n * task / tasks, q1 = col.n * (task + 1) / tasks;
                largestOf[task] = tracking ? updateEntries<true>(col, q0, q1, beta, s, &changeOf[task]) :
                    updateEntries<false>(col, q0, q1, beta, s, nullptr);
            }, static_cast<int>(tasks));
            for (size_t task = 0; task < tasks; ++task) {
                largest = std::max(largest, largestOf[task]);
                change += changeOf[task];
            }
        } else {
            largest = tracking ? updateEntries<true>(col, 0, col.n, beta, s, &change) :
                updateEntries<false>(col, 0, col.n, beta, s, nullptr);
        }
        maxAbsStateSlot[s] = std::max(maxAbsStateSlot[s], largest);
        if (!tracking) return;
        nonNormal += change;
        if (before > 0 || nonNormal > 0 || productsMayNotBeNormal()) {
            this->restartDrift();
        } else {
            recordDrift(beta, j, s);
        }
        ++this->expVersion;
    }

    void zeroXBeta() {
        std::fill(state.begin(), state.end(), 0.0);
        std::fill(parentState.begin(), parentState.end(), 0.0);
        std::fill(pieceState.begin(), pieceState.end(), 0.0);
        refreshAll();
    }

    void computeXBeta(double* beta, bool useWeights) {
        std::fill(state.begin(), state.end(), 0.0);
        std::fill(parentState.begin(), parentState.end(), 0.0);
        std::fill(pieceState.begin(), pieceState.end(), 0.0);
        for (size_t j = 0; j < J; ++j) {
            if (beta[j] == 0.0) continue;
            const int s = slotOf[j];
            if (parents) { // a parent-level column's entries (column(): the intercept's at first subjects) into a_p
                const Column col = column(static_cast<int>(j));
                for (size_t q = 0; q < col.n; ++q) {
                    if (col.parents) {
                        parentState[parentIndex(col.row(q)) * S + s] += beta[j] * col.value(q);
                    } else {
                        pieceState[col.row(q)] += beta[j] * col.value(q);
                    }
                }
                continue;
            }
            for (GenericIterator<RealType> it(hX, static_cast<int>(j)); it; ++it) {
                state[it.index() * S + s] += beta[j] * static_cast<double>(it.value());
            }
        }
        refreshAll();
    }

    // The linear predictor of each person-interval row, subject by subject, with its offsets (lr's xBeta holds an offset
    // as a column with coefficient 1), for the convergence criterion that compares it between cycles (Zhang-Oles; the
    // caller weighs each row by its subject's weight)
    const std::vector<double> getXBeta() {
        std::vector<double> rows(pooled.rows(), 0.0);
        for (size_t i = 0; i < K; ++i) {
            for (size_t r = pooled.rowStart[i]; r < pooled.rowStart[i + 1]; ++r) {
                rows[r] = eta(i, r, pooled.intervalOf(i, r));
            }
        }
        return rows;
    }

    const std::vector<double> getXBetaSave() {
        if (savedSummary.size() != pooled.rows()) savedSummary.assign(pooled.rows(), 0.0);
        return savedSummary;
    }

    void saveXBeta() { savedSummary = getXBeta(); }

    void computeRemainingStatistics(bool useWeights) { } // nothing cached per row

    void computeFixedTermsInLogLikelihood(bool useCrossValidation) { }

    void computeFixedTermsInGradientAndHessian(bool useCrossValidation) { }

    void computeNumeratorForGradient(int index, bool useWeights) { }

    double getLogLikelihood(bool useCrossValidation) {
        return logLikelihood(nullptr, false, 0.0);
    }

    double getPredictiveLogLikelihood(double* weights) {
        if (this->legacy) { // the legacy score of "lr" on the rows: y log p, the event rows only
            double sum = 0.0;
            forEachRow(weights, [&](size_t i, size_t r, int interval, double w, bool y) {
                if (!y) return;
                double loss, d1, d2;
                rowTerms(eta(i, r, interval), y, &loss, &d1, &d2);
                sum -= w * loss;
            });
            return sum;
        }
        return logLikelihood(weights, false, 0.0);
    }

    double getGradientObjective(bool useCrossValidation) { // sum_r w_r y_r eta_r, as the logistic engine
        double criterion = 0.0;
        forEachRow(nullptr, [&](size_t i, size_t r, int t, double w, bool y) {
            if (y) criterion += w * eta(i, r, t);
        });
        return criterion;
    }

    // Observed information (the expected one under the logit link)
    void computeFisherInformation(int indexOne, int indexTwo, double* oinfo, bool useWeights) {
        const std::vector<double> two = denseColumn(indexTwo);
        const int s1 = slotOf[indexOne];
        const int s2 = slotOf[indexTwo];
        double info = 0.0;
        for (PieceIterator<RealType> it(hX, indexOne, parentRows(indexOne)); it; ++it) {
            const size_t i = it.index();
            const double sw = subjectWeight(i);
            if (sw == 0.0 || two[i] == 0.0) continue;
            const double x = static_cast<double>(it.value()) * two[i];
            for (size_t r = pooled.rowStart[i]; r < pooled.rowStart[i + 1]; ++r) {
                const int t = pooled.intervalOf(i, r);
                const double z = x * tau(t, s1) * tau(t, s2);
                if (z == 0.0) continue;
                double loss, d1, d2;
                rowTerms(eta(i, r, t), pooled.eventOf(i, r, hY[i]), &loss, &d1, &d2);
                info += sw * rowWeight(r) * z * d2;
            }
        }
        *oinfo = info;
    }

    // u_i = -sum over the rows of subject i of w_r z_r d loss_r / d eta: one score per subject
    bool scoreContributions(int index, std::vector<double>& u) {
        u.assign(K, 0.0);
        const int s = slotOf[index];
        for (PieceIterator<RealType> it(hX, index, parentRows(index)); it; ++it) {
            const size_t i = it.index();
            const double sw = subjectWeight(i);
            if (sw == 0.0) continue;
            const double x = static_cast<double>(it.value());
            for (size_t r = pooled.rowStart[i]; r < pooled.rowStart[i + 1]; ++r) {
                const int t = pooled.intervalOf(i, r);
                const double z = x * tau(t, s);
                if (z == 0.0) continue;
                double loss, d1, d2;
                rowTerms(eta(i, r, t), pooled.eventOf(i, r, hY[i]), &loss, &d1, &d2);
                u[i] -= sw * rowWeight(r) * z * d1;
            }
        }
        return true;
    }

    // Second-order API (AbstractModelSpecifics.h): logit link in double precision. The cloglog loss is not
    // generalized self-concordant (the premise of the "gap" certificates), so those fits stay on coordinate descent
    bool supportsSecondOrder() const {
        return std::is_same<RealType, double>::value && !pooled.cloglog;
    }

    // X_F by subject: positions in F and values. The layouts of the last two sets are kept: a Newton iteration
    // takes the gradient over F, then the Hessian block and the direction over its working set. With parents the
    // parent columns of F come first, so a parent's first subject holds its parent entries, then its own; its own
    // start at pieceStartF[i]
    bool secondOrderPrepare(const std::vector<int>& F) {
        if (!supportsSecondOrder()) return false;
        if (F == rowWiseF && rowStartF.size() == K + 1) return true;
        std::swap(rowWiseF, spareF);
        std::swap(rowStartF, spareRowStartF);
        std::swap(pieceStartF, sparePieceStartF);
        std::swap(entryPosition, spareEntryPosition);
        std::swap(entryValue, spareEntryValue);
        if (F == rowWiseF && rowStartF.size() == K + 1) return true;
        rowWiseF = F;
        std::vector<int> position(F.size()); // the columns of F in layout order
        for (size_t a = 0; a < F.size(); ++a) position[a] = static_cast<int>(a);
        if (parents) std::stable_partition(position.begin(), position.end(), [&](int a) { return parentLevel[F[a]]; });
        std::vector<Column> cols(F.size());
        for (size_t c = 0; c < F.size(); ++c) cols[c] = column(F[position[c]]);
        const SubjectParts parts = subjectParts(cols);
        countBySubject(cols, parts, rowStartF);
        // A layout with more entries than its buffers hold gets new ones (bufferCapacity()): resize() alone would double
        // the capacity and copy the old entries, which are rewritten below (measured at 10^5 persons: +0.55 GB in use)
        if (rowStartF[K] > entryPosition.capacity()) {
            std::vector<int>().swap(entryPosition);
            entryPosition.reserve(bufferCapacity(rowStartF[K]));
        }
        if (rowStartF[K] > entryValue.capacity()) {
            std::vector<double>().swap(entryValue);
            entryValue.reserve(bufferCapacity(rowStartF[K]));
        }
        entryPosition.resize(rowStartF[K]);
        entryValue.resize(rowStartF[K]);
        fillBySubject(cols, parts, rowStartF, [&](size_t e, size_t c, size_t q) {
            entryPosition[e] = position[c];
            entryValue[e] = cols[c].value(q);
        });
        pieceStartF.clear();
        if (parents) {
            pieceStartF.resize(K);
            runTasks((K + subjectBlock - 1) / subjectBlock, [&](size_t b, int) {
                for (size_t i = b * subjectBlock; i < std::min(K, (b + 1) * subjectBlock); ++i) {
                    size_t e = rowStartF[i];
                    while (e < rowStartF[i + 1] && parentLevel[F[entryPosition[e]]]) ++e;
                    pieceStartF[i] = e;
                }
            });
        }
        return true;
    }

    // g = the gradient of the negative log likelihood over F: each subject's slot sums m, then g_a += sw x m_s(a) over
    // the subjects in increasing order. With threads the slot sums of a chunk of subjects are computed on them, and
    // the chunk is then added here in the same order with the same products: the same sums bit for bit
    bool fullGradient(const std::vector<int>& F, std::vector<double>& g) {
        if (!secondOrderPrepare(F)) return false;
        g.assign(F.size(), 0.0);
        if (parents) {
            parentGradient(F, g);
            return true;
        }
        auto add = [&](size_t i, double sw, const double* m) {
            for (size_t e = rowStartF[i]; e < rowStartF[i + 1]; ++e) {
                const int a = entryPosition[e];
                g[a] += sw * entryValue[e] * m[slotOf[F[a]]];
            }
        };
        if (pool) {
            const size_t chunk = std::min<size_t>(K, 16384);
            subjectM.resize(chunk * S);
            for (size_t i0 = 0; i0 < K; i0 += chunk) {
                const size_t i1 = std::min(K, i0 + chunk);
                runTasks((i1 - i0 + 255) / 256, [&](size_t b, int) {
                    std::vector<double> m(S);
                    for (size_t i = i0 + b * 256; i < std::min(i1, i0 + (b + 1) * 256); ++i) {
                        if (subjectWeight(i) == 0.0 || rowStartF[i] == rowStartF[i + 1]) continue;
                        subjectSums(i, &m, nullptr);
                        std::copy(m.begin(), m.end(), subjectM.begin() + (i - i0) * S);
                    }
                });
                for (size_t i = i0; i < i1; ++i) {
                    const double sw = subjectWeight(i);
                    if (sw == 0.0 || rowStartF[i] == rowStartF[i + 1]) continue;
                    add(i, sw, &subjectM[(i - i0) * S]);
                }
            }
            return true;
        }
        std::vector<double> m(S);
        for (size_t i = 0; i < K; ++i) {
            const double sw = subjectWeight(i);
            if (sw == 0.0 || rowStartF[i] == rowStartF[i + 1]) continue;
            subjectSums(i, &m, nullptr);
            add(i, sw, m.data());
        }
        return true;
    }

    // fullGradient() with parents: per parent mbar_s = sum_i sw_i sum_r w_r d1_r tau_s over its subjects' rows
    // (forParentRows()), per subject m0 = sum_r w_r d1_r; then g_a += x mbar_s(a) for a parent entry and g_b += sw x m0
    // for a subject entry, parent by parent in increasing order, here. The sums of a chunk of parents are computed on
    // the threads (each parent writes its own), so the gradient is the same bit for bit on any number of threads
    void parentGradient(const std::vector<int>& F, std::vector<double>& g) {
        const size_t chunk = std::min<size_t>(P, 16384), block = 256;
        std::vector<double> mbar, m0;
        for (size_t p0 = 0; p0 < P; p0 += chunk) {
            const size_t p1 = std::min(P, p0 + chunk), first = pooled.parentStart[p0];
            mbar.assign((p1 - p0) * S, 0.0);
            m0.assign(pooled.parentStart[p1] - first, 0.0);
            runTasks((p1 - p0 + block - 1) / block, [&](size_t b, int) {
                for (size_t p = p0 + b * block; p < std::min(p1, p0 + (b + 1) * block); ++p) {
                    const size_t i0 = pooled.parentStart[p];
                    const bool parentEntries = rowStartF[i0] < pieceStartF[i0];
                    double* mp = &mbar[(p - p0) * S];
                    forParentRows(p, [&](size_t i, double sw, int t, double w, double d1, double d2) {
                        m0[i - first] += w * d1;
                        if (!parentEntries) return;
                        for (size_t k = slotBegin(t); k < slotEnd(t); ++k) {
                            mp[intervalSlot[k]] += sw * w * d1 * intervalTau[k];
                        }
                    });
                }
            });
            for (size_t p = p0; p < p1; ++p) {
                const size_t i0 = pooled.parentStart[p];
                for (size_t e = rowStartF[i0]; e < pieceStartF[i0]; ++e) {
                    const int a = entryPosition[e];
                    g[a] += entryValue[e] * mbar[(p - p0) * S + slotOf[F[a]]];
                }
                for (size_t i = i0; i < pooled.parentStart[p + 1]; ++i) {
                    const double sw = subjectWeight(i);
                    if (sw == 0.0) continue;
                    for (size_t e = pieceStartF[i]; e < rowStartF[i + 1]; ++e) {
                        g[entryPosition[e]] += sw * entryValue[e] * m0[i - first];
                    }
                }
            }
        }
    }

    bool hessianBlock(const std::vector<int>& F, std::vector<double>& H) {
        if (!secondOrderPrepare(F)) return false;
        const size_t n = F.size();
        H.assign(n * n, 0.0);
        if (n == 0) return true;
        // The accumulation order of the columns, as the logistic engine's (LogisticSecondOrder.hpp): by entries, most
        // first, so the pairs of the densest columns (most of the work) fall in a block of the permuted upper triangle
        // that stays in cache. Each subject's entries are laid out again in that order: ranks ascend within a subject.
        // With parents the parent columns come first (parentPairs())
        std::vector<size_t> count(n, 0);
        for (int a : entryPosition) ++count[a];
        std::vector<int> order(n);
        for (size_t a = 0; a < n; ++a) order[a] = static_cast<int>(a);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            if (parents && parentLevel[F[a]] != parentLevel[F[b]]) return parentLevel[F[a]] > parentLevel[F[b]];
            return count[a] > count[b];
        });
        const size_t entries = rowStartF[K];
        std::vector<int> rank, entrySlot; // (of bufferCapacity(): the size the last call freed)
        std::vector<double> value;
        rank.reserve(bufferCapacity(entries));
        entrySlot.reserve(bufferCapacity(entries));
        value.reserve(bufferCapacity(entries));
        rank.resize(entries);
        entrySlot.resize(entries);
        value.resize(entries);
        {
            std::vector<Column> cols(n);
            for (size_t k = 0; k < n; ++k) cols[k] = column(F[order[k]]);
            const SubjectParts parts = subjectParts(cols);
            fillBySubject(cols, parts, rowStartF, [&](size_t e, size_t k, size_t q) {
                rank[e] = static_cast<int>(k);
                entrySlot[e] = slotOf[F[order[k]]];
                value[e] = cols[k].value(q);
            });
        }
        // The permuted upper triangle, column c from the pairs (a <= c) of each subject. A task adds the pairs whose
        // later rank is in its range of ranks, about equal in work, so every entry is a sum over subjects in
        // increasing order, the same bit for bit on any number of threads. On one thread the ranges are cache tiles,
        // as the logistic engine's: one per 128 columns, at most 16
        const size_t tasks = pool ?
            std::max<size_t>(1, std::min<size_t>(8 * static_cast<size_t>(pool->size()), n / 32)) :
            std::max<size_t>(1, std::min<size_t>(16, n / 128));
        std::vector<size_t> rangeStart(tasks + 1, n);
        rangeStart[0] = 0;
        {
            // the pairs of column k with the earlier ones, per entry; with parents a parent column's are with the
            // earlier parent columns' entries per parent, a subject column's with all the parent columns' entries per
            // parent (nP) and the earlier subject columns' per subject
            std::vector<double> work(n);
            double before = 0.0, total = 0.0, beforeParent = 0.0, nP = 0.0;
            if (parents) {
                for (size_t k = 0; k < n; ++k) {
                    if (parentLevel[F[order[k]]]) nP += static_cast<double>(count[order[k]]) / static_cast<double>(P);
                }
            }
            for (size_t k = 0; k < n; ++k) {
                const double c = static_cast<double>(count[order[k]]);
                if (parents && parentLevel[F[order[k]]]) {
                    work[k] = c * (beforeParent + 1.0);
                    beforeParent += c / static_cast<double>(P);
                } else if (parents) {
                    work[k] = c * (1.0 + nP + before);
                    before += c / static_cast<double>(K);
                } else {
                    work[k] = c * (before + 1.0);
                    before += c / static_cast<double>(K);
                }
                total += work[k];
            }
            double run = 0.0;
            size_t task = 0;
            for (size_t k = 0; k < n && task + 1 < tasks; ++k) {
                run += work[k];
                while (task + 1 < tasks && run >= total * static_cast<double>(task + 1) / static_cast<double>(tasks)) {
                    rangeStart[++task] = k + 1;
                }
            }
        }
        std::vector<double> permuted(n * n, 0.0);
        if (parents) parentPairs(n, rank, entrySlot, value, rangeStart, permuted);
        // (without parents) subjects a chunk at a time: the slot sums M of the chunk's subjects (about 1 MB at most for
        // S up to 45), then the pairs
        const size_t chunk = std::max<size_t>(64, std::min<size_t>(4096, (static_cast<size_t>(1) << 17) / (S * S)));
        const size_t block = 256;
        std::vector<double> M(parents ? 0 : chunk * S * S);
        for (size_t i0 = 0; i0 < K && !parents; i0 += chunk) {
            const size_t i1 = std::min(K, i0 + chunk);
            runTasks((i1 - i0 + block - 1) / block, [&](size_t b, int) {
                std::vector<double> Mi(S * S);
                for (size_t i = i0 + b * block; i < std::min(i1, i0 + (b + 1) * block); ++i) {
                    if (subjectWeight(i) == 0.0 || rowStartF[i] == rowStartF[i + 1]) continue;
                    subjectSums(i, nullptr, &Mi);
                    std::copy(Mi.begin(), Mi.end(), M.begin() + (i - i0) * S * S);
                }
            });
            runTasks(tasks, [&](size_t task, int) {
                const int lo = static_cast<int>(rangeStart[task]), hi = static_cast<int>(rangeStart[task + 1]);
                if (lo >= hi) return;
                for (size_t i = i0; i < i1; ++i) {
                    const double sw = subjectWeight(i);
                    const size_t e0 = rowStartF[i], e1 = rowStartF[i + 1];
                    if (sw == 0.0 || e0 == e1) continue;
                    const double* Mi = &M[(i - i0) * S * S];
                    size_t f = std::lower_bound(rank.begin() + e0, rank.begin() + e1, lo) - rank.begin();
                    for (; f < e1 && rank[f] < hi; ++f) {
                        const double xc = sw * value[f];
                        const double* Mc = Mi + entrySlot[f] * S;
                        double* column = &permuted[static_cast<size_t>(rank[f]) * n];
                        for (size_t e = e0; e <= f; ++e) {
                            column[rank[e]] += xc * value[e] * Mc[entrySlot[e]];
                        }
                    }
                }
            });
        }
        // back to the order of F: entry (r, c), r <= c, of the permuted upper triangle is H(order[r], order[c])
        for (size_t c = 0; c < n; ++c) {
            const size_t b = static_cast<size_t>(order[c]);
            for (size_t r = 0; r <= c; ++r) {
                const size_t a = static_cast<size_t>(order[r]);
                H[a + n * b] = permuted[r + n * c];
                H[b + n * a] = permuted[r + n * c];
            }
        }
        return true;
    }

    // hessianBlock()'s pairs with parents, parents a chunk at a time (no parent straddles a chunk). First the slot sums
    // of the chunk on the threads (forParentRows(); each parent writes its own): Mbar_ss' = sum_i sw_i sum_r w_r d2_r
    // tau_s tau_s' for a parent with parent entries in F, and the column M_i[., 0] = sum_r w_r d2_r tau_. for a subject
    // with its own entries. Then the pairs: a parent's entries (at its first subject) among themselves with Mbar, and
    // each of its subjects' entries with the parent's and with its own earlier ones, with sw_i M_i[s, 0] (subject
    // columns are slot 0). The parent columns have the low ranks, so a mixed pair goes to the subject entry's column. A
    // task adds the pairs whose later rank is in its range, parent by parent in increasing order: the same bit for bit
    // on any number of threads
    void parentPairs(size_t n, const std::vector<int>& rank, const std::vector<int>& entrySlot,
                     const std::vector<double>& value, const std::vector<size_t>& rangeStart,
                     std::vector<double>& permuted) {
        const size_t tasks = rangeStart.size() - 1;
        const size_t chunk = std::max<size_t>(64, std::min<size_t>(4096, (static_cast<size_t>(1) << 17) / (S * S)));
        const size_t block = 256;
        std::vector<double> M, Mcol;
        for (size_t p0 = 0; p0 < P; p0 += chunk) {
            const size_t p1 = std::min(P, p0 + chunk), first = pooled.parentStart[p0];
            M.resize((p1 - p0) * S * S);
            Mcol.resize((pooled.parentStart[p1] - first) * S);
            runTasks((p1 - p0 + block - 1) / block, [&](size_t b, int) {
                for (size_t p = p0 + b * block; p < std::min(p1, p0 + (b + 1) * block); ++p) {
                    const size_t i0 = pooled.parentStart[p];
                    const bool parentEntries = rowStartF[i0] < pieceStartF[i0];
                    double* Mp = &M[(p - p0) * S * S];
                    if (parentEntries) std::fill(Mp, Mp + S * S, 0.0);
                    for (size_t i = i0; i < pooled.parentStart[p + 1]; ++i) {
                        if (pieceStartF[i] < rowStartF[i + 1]) std::fill_n(&Mcol[(i - first) * S], S, 0.0);
                    }
                    forParentRows(p, [&](size_t i, double sw, int t, double w, double d1, double d2) {
                        if (parentEntries) {
                            const double q = sw * w * d2;
                            for (size_t k = slotBegin(t); k < slotEnd(t); ++k) {
                                const double qs = q * intervalTau[k];
                                double* row = Mp + intervalSlot[k] * S;
                                for (size_t k2 = slotBegin(t); k2 < slotEnd(t); ++k2) {
                                    row[intervalSlot[k2]] += qs * intervalTau[k2];
                                }
                            }
                        }
                        if (pieceStartF[i] < rowStartF[i + 1]) {
                            double* Mi = &Mcol[(i - first) * S];
                            for (size_t k = slotBegin(t); k < slotEnd(t); ++k) {
                                Mi[intervalSlot[k]] += w * d2 * intervalTau[k];
                            }
                        }
                    });
                }
            });
            runTasks(tasks, [&](size_t task, int) {
                const int lo = static_cast<int>(rangeStart[task]), hi = static_cast<int>(rangeStart[task + 1]);
                if (lo >= hi) return;
                for (size_t p = p0; p < p1; ++p) {
                    const size_t i0 = pooled.parentStart[p], e0 = rowStartF[i0], eP = pieceStartF[i0];
                    const double* Mp = &M[(p - p0) * S * S];
                    size_t f = std::lower_bound(rank.begin() + e0, rank.begin() + eP, lo) - rank.begin();
                    for (; f < eP && rank[f] < hi; ++f) {
                        const double xc = value[f];
                        const double* Mc = Mp + entrySlot[f] * S;
                        double* column = &permuted[static_cast<size_t>(rank[f]) * n];
                        for (size_t e = e0; e <= f; ++e) column[rank[e]] += xc * value[e] * Mc[entrySlot[e]];
                    }
                    for (size_t i = i0; i < pooled.parentStart[p + 1]; ++i) {
                        const double sw = subjectWeight(i);
                        const size_t s0 = pieceStartF[i], s1 = rowStartF[i + 1];
                        if (sw == 0.0 || s0 == s1) continue;
                        const double* Mi = &Mcol[(i - first) * S];
                        f = std::lower_bound(rank.begin() + s0, rank.begin() + s1, lo) - rank.begin();
                        for (; f < s1 && rank[f] < hi; ++f) {
                            const double xc = sw * value[f];
                            double* column = &permuted[static_cast<size_t>(rank[f]) * n];
                            for (size_t e = e0; e < eP; ++e) column[rank[e]] += xc * value[e] * Mi[entrySlot[e]];
                            for (size_t e = s0; e <= f; ++e) column[rank[e]] += xc * value[e] * Mi[0];
                        }
                    }
                }
            });
        }
    }

    bool hessianVector(const std::vector<int>& F, const std::vector<double>& v, std::vector<double>& Hv) {
        if (!secondOrderPrepare(F) || v.size() != F.size()) return false;
        Hv.assign(F.size(), 0.0);
        if (parents) { // c_p by slot from the parent entries, c_i = c_p0 + the subject's; per row q = w d2 (c_i +
                       // sum_s>0 tau_s c_p[s]); Hv_a += x sum_i sw_i sum_r q tau_s(a), Hv_b += sw_i x sum_r q
            std::vector<double> c(S), m(S), ci(maxParentPieces), mi(maxParentPieces);
            for (size_t p = 0; p < P; ++p) {
                const size_t i0 = pooled.parentStart[p], i1 = pooled.parentStart[p + 1];
                std::fill(c.begin(), c.end(), 0.0);
                std::fill(m.begin(), m.end(), 0.0);
                for (size_t e = rowStartF[i0]; e < pieceStartF[i0]; ++e) {
                    const int a = entryPosition[e];
                    c[slotOf[F[a]]] += entryValue[e] * v[a];
                }
                for (size_t i = i0; i < i1; ++i) {
                    ci[i - i0] = c[0];
                    mi[i - i0] = 0.0;
                    for (size_t e = pieceStartF[i]; e < rowStartF[i + 1]; ++e) {
                        ci[i - i0] += entryValue[e] * v[entryPosition[e]];
                    }
                }
                forParentRows(p, [&](size_t i, double sw, int t, double w, double d1, double d2) {
                    const double q = w * d2 * linear2(t, ci[i - i0], c.data());
                    mi[i - i0] += q;
                    for (size_t k = slotBegin(t); k < slotEnd(t); ++k) m[intervalSlot[k]] += sw * q * intervalTau[k];
                });
                for (size_t e = rowStartF[i0]; e < pieceStartF[i0]; ++e) {
                    const int a = entryPosition[e];
                    Hv[a] += entryValue[e] * m[slotOf[F[a]]];
                }
                for (size_t i = i0; i < i1; ++i) {
                    const double sw = subjectWeight(i);
                    if (sw == 0.0) continue;
                    for (size_t e = pieceStartF[i]; e < rowStartF[i + 1]; ++e) {
                        Hv[entryPosition[e]] += sw * entryValue[e] * mi[i - i0];
                    }
                }
            }
            return true;
        }
        std::vector<double> c(S), m(S);
        for (size_t i = 0; i < K; ++i) {
            const double sw = subjectWeight(i);
            if (sw == 0.0 || rowStartF[i] == rowStartF[i + 1]) continue;
            std::fill(c.begin(), c.end(), 0.0);
            for (size_t e = rowStartF[i]; e < rowStartF[i + 1]; ++e) {
                const int a = entryPosition[e];
                c[slotOf[F[a]]] += entryValue[e] * v[a];
            }
            std::fill(m.begin(), m.end(), 0.0);
            for (size_t r = pooled.rowStart[i]; r < pooled.rowStart[i + 1]; ++r) {
                const int t = pooled.intervalOf(i, r);
                double d1, d2;
                rowDerivatives(i, r, t, &d1, &d2);
                const double q = rowWeight(r) * d2 * linear(t, c.data());
                m[0] += q;
                for (int b = 0; b < B; ++b) m[b + 1] += q * basisValue(t, b);
            }
            for (size_t e = rowStartF[i]; e < rowStartF[i + 1]; ++e) {
                const int a = entryPosition[e];
                Hv[a] += sw * entryValue[e] * m[slotOf[F[a]]];
            }
        }
        return true;
    }

    bool hessianDiagonal(const std::vector<int>& F, std::vector<double>& h) {
        if (!secondOrderPrepare(F)) return false;
        h.assign(F.size(), 0.0);
        if (parents) { // the diagonal of Mbar per parent (parentPairs()), M_i[0, 0] per subject
            std::vector<double> diagonal(S), mi(maxParentPieces);
            for (size_t p = 0; p < P; ++p) {
                const size_t i0 = pooled.parentStart[p], i1 = pooled.parentStart[p + 1];
                std::fill(diagonal.begin(), diagonal.end(), 0.0);
                std::fill(mi.begin(), mi.end(), 0.0);
                forParentRows(p, [&](size_t i, double sw, int t, double w, double d1, double d2) {
                    mi[i - i0] += w * d2;
                    for (size_t k = slotBegin(t); k < slotEnd(t); ++k) {
                        diagonal[intervalSlot[k]] += sw * w * d2 * intervalTau[k] * intervalTau[k];
                    }
                });
                for (size_t e = rowStartF[i0]; e < pieceStartF[i0]; ++e) {
                    const int a = entryPosition[e];
                    h[a] += entryValue[e] * entryValue[e] * diagonal[slotOf[F[a]]];
                }
                for (size_t i = i0; i < i1; ++i) {
                    const double sw = subjectWeight(i);
                    if (sw == 0.0) continue;
                    for (size_t e = pieceStartF[i]; e < rowStartF[i + 1]; ++e) {
                        h[entryPosition[e]] += sw * entryValue[e] * entryValue[e] * mi[i - i0];
                    }
                }
            }
            return true;
        }
        std::vector<double> M(S * S);
        for (size_t i = 0; i < K; ++i) {
            const double sw = subjectWeight(i);
            if (sw == 0.0 || rowStartF[i] == rowStartF[i + 1]) continue;
            subjectSums(i, nullptr, &M);
            for (size_t e = rowStartF[i]; e < rowStartF[i + 1]; ++e) {
                const int s = slotOf[F[entryPosition[e]]];
                h[entryPosition[e]] += sw * entryValue[e] * entryValue[e] * M[s * S + s];
            }
        }
        return true;
    }

    bool setDirection(const std::vector<int>& F, const std::vector<double>& d) {
        if (!secondOrderPrepare(F) || d.size() != F.size()) return false;
        if (parents) { // parent p writes its own slots and its subjects' (its parent entries are at its first subject)
            parentDirection.assign(P * S, 0.0);
            pieceDirection.assign(K, 0.0);
            runTasks((P + subjectBlock - 1) / subjectBlock, [&](size_t b, int) {
                for (size_t p = b * subjectBlock; p < std::min(P, (b + 1) * subjectBlock); ++p) {
                    for (size_t i = pooled.parentStart[p]; i < pooled.parentStart[p + 1]; ++i) {
                        for (size_t e = rowStartF[i]; e < rowStartF[i + 1]; ++e) {
                            const int a = entryPosition[e];
                            if (parentLevel[F[a]]) {
                                parentDirection[p * S + slotOf[F[a]]] += entryValue[e] * d[a];
                            } else {
                                pieceDirection[i] += entryValue[e] * d[a];
                            }
                        }
                    }
                }
            });
            hasDirection = true;
            return true;
        }
        direction.assign(K * S, 0.0);
        runTasks((K + subjectBlock - 1) / subjectBlock, [&](size_t b, int) { // subject i writes its own slots
            for (size_t i = b * subjectBlock; i < std::min(K, (b + 1) * subjectBlock); ++i) {
                for (size_t e = rowStartF[i]; e < rowStartF[i + 1]; ++e) {
                    const int a = entryPosition[e];
                    direction[i * S + slotOf[F[a]]] += entryValue[e] * d[a];
                }
            }
        });
        hasDirection = true;
        return true;
    }

    double trialLogLikelihood(double t) {
        if (!supportsSecondOrder() || !hasDirection) return std::numeric_limits<double>::quiet_NaN();
        return logLikelihood(nullptr, true, t);
    }

    bool commitStep(double t) {
        if (!supportsSecondOrder() || !hasDirection) return false;
        if (parents) {
            for (size_t k = 0; k < parentState.size(); ++k) parentState[k] += t * parentDirection[k];
            for (size_t i = 0; i < K; ++i) pieceState[i] += t * pieceDirection[i];
        } else {
            for (size_t k = 0; k < state.size(); ++k) state[k] += t * direction[k];
        }
        refreshAll();
        return true;
    }

    // max over the rows with weight of |z_r'd|
    double directionMaxAbs() const {
        if (!supportsSecondOrder() || !hasDirection) return std::numeric_limits<double>::quiet_NaN();
        double largest = 0.0;
        forEachRow(nullptr, [&](size_t i, size_t r, int t, double w, bool y) {
            largest = std::max(largest, std::abs(directionAt(i, t)));
        });
        return largest;
    }

    // The work of one dense Newton iteration (or of about 45 Hv under CG) over F in CCD cycles over F, with the
    // per-unit costs of the logistic engine (LogisticSecondOrder.hpp)
    double newtonCostRatio(const std::vector<int>& F) {
        return costRatio(F, false);
    }

    double newtonCgCostRatio(const std::vector<int>& F, bool preconditioned) {
        return costRatio(F, true);
    }

    void getPredictiveEstimates(double* y, double* weights) {
        throw std::logic_error("Predictions are not yet implemented for pooled logistic regression");
    }

    void computeThirdDerivative(int index, double* othird, bool useWeights) {
        throw std::logic_error("Third derivatives are not implemented for pooled logistic regression");
    }

    void computeMMGradientAndHessian(std::vector<GradientHessian>& gh, const std::vector<bool>& fixBeta,
                                     bool useWeights) {
        throw std::logic_error("MM updates are not implemented for pooled logistic regression");
    }

    void computeSchoenfeldResiduals(int indexOne, std::vector<double>* residuals, std::vector<double>* times,
                                    std::vector<int>* strata, double* covariate, double* score, bool useWeights) {
        throw std::logic_error("Schoenfeld residuals are not defined for pooled logistic regression");
    }

    // Optimizations of the logistic engine that read its per-row state: off
    bool setLazyIntercept(bool on) { return false; }
    void flushIntercept() { }
    void setHeldOutRowsUnused(bool unused) { }
    FoldPartitionPtr makeFoldPartition(const std::vector<int>& segmentOfRow, int folds) const { return nullptr; }
    void setFoldPartition(FoldPartitionPtr partition, int fold) { }

    // Zero certificates: the drift totals of the logistic engine (ModelSpecifics.h), kept by recordDrift() over the
    // person-interval rows; the logit link in double precision with 0/1 subject and row weights only
    AbstractModelSpecifics::GradientDrift getGradientDrift() const {
        AbstractModelSpecifics::GradientDrift drift = Base::getGradientDrift();
        drift.valid = driftSupported() && this->binaryWeights && rowWeightsBinary && this->driftTracking;
        drift.endReadEps = 8.0; // e = E_i R_r, then p = e / (1 + e): 4 eps per reading
        return drift;
    }

    void setDriftTracking(bool on) {
        on = on && driftSupported();
        if (on && !this->driftTracking) {
            buildDrift();
            nonNormal = countNonNormal();
        }
        Base::setDriftTracking(on); // a new epoch when switched on
    }

    // A column of 1s (slot 0, or a time-basis column of 0s and 1s): the rows of its subjects (where the basis is 1)
    double getCertifiableRows(int index) {
        if (!driftSupported()) return 0.0;
        buildDrift();
        return colIndicator[index] ? colRows[index] : 0.0;
    }

    // Separation over the person-interval rows, as the logistic rule on the expanded rows: d l / d beta_j =
    // sum_r w_r z_r (y_r - p_r), z_r = x_ij tau_s(j)(t_r), is one-signed when every row with z_r != 0 and weight is
    // an event exactly where z_r > 0 (+Inf), or a non-event exactly there (-Inf)
    bool separationDirections(const std::vector<int>& columns, std::vector<int>& direction) {
        direction.assign(columns.size(), 0);
        for (size_t c = 0; c < columns.size(); ++c) {
            const int s = slotOf[columns[c]];
            bool up = true, down = true, any = false;
            for (PieceIterator<RealType> it(hX, columns[c], parentRows(columns[c])); it && (up || down); ++it) {
                const size_t i = it.index();
                if (it.value() == 0 || subjectWeight(i) <= 0.0) continue;
                for (size_t r = pooled.rowStart[i]; r < pooled.rowStart[i + 1]; ++r) {
                    const double z = static_cast<double>(it.value()) * tau(pooled.intervalOf(i, r), s);
                    if (z == 0.0 || rowWeight(r) <= 0.0) continue;
                    any = true;
                    const bool event = pooled.eventOf(i, r, hY[i]);
                    up = up && ((z > 0.0) == event);
                    down = down && ((z > 0.0) != event);
                }
            }
            direction[c] = !any ? 0 : (up ? 1 : (down ? -1 : 0));
        }
        return true;
    }

    // The distinct values z_r of column j over the person-interval rows (with 0 when some row has 0), so that a
    // divergent coefficient stops at the limit of the expanded rows
    bool likelihoodColumnValues(int j, std::vector<double>& values) {
        values.clear();
        const int s = slotOf[j];
        size_t entries = 0, keep = 4096;
        for (PieceIterator<RealType> it(hX, j, parentRows(j)); it; ++it) {
            const size_t i = it.index();
            for (size_t r = pooled.rowStart[i]; r < pooled.rowStart[i + 1]; ++r) {
                const double z = static_cast<double>(it.value()) * tau(pooled.intervalOf(i, r), s);
                if (z == 0.0) continue;
                values.push_back(z);
                ++entries;
            }
            if (values.size() > keep) { // keep the distinct ones
                std::sort(values.begin(), values.end());
                values.erase(std::unique(values.begin(), values.end()), values.end());
                keep = 2 * values.size() + 4096;
            }
        }
        if (entries < pooled.rows()) values.push_back(0.0);
        return true;
    }

    // The duality-gap certificate of L1 logistic regression (LogisticSecondOrder.hpp) over the person-interval rows:
    // theta_r = s w_r (y_r - q_r), q_r = sigma(eta_r + c) + shift, and X_j'theta = sum_i x_ij sum_r theta_r tau_s(j)(t_r)
    bool dualObjective(const std::vector<int>& F, const std::vector<double>& lambda, const std::vector<double>& lowerBound,
                       const std::vector<double>& beta, int intercept, double* dual) {
        if (!supportsSecondOrder() || lambda.size() != F.size() || beta.size() != F.size() ||
            (!lowerBound.empty() && lowerBound.size() != F.size())) return false;
        double weightSum = 0.0, positive = 0.0;
        bool finite = true;
        forEachRow(nullptr, [&](size_t i, size_t r, int t, double w, bool y) {
            finite = finite && w > 0.0 && std::isfinite(eta(i, r, t));
            weightSum += w;
            positive += y ? w : 0.0;
        });
        if (!finite) return false;
        if (intercept >= 0) {
            if (!(positive > 0.0 && positive < weightSum) || slotOf[F[intercept]] != 0) return false;
            size_t entries = 0;
            for (GenericIterator<RealType> it(hX, F[intercept]); it; ++it) {
                if (static_cast<double>(it.value()) != 1.0) return false;
                ++entries;
            }
            if (entries != K) return false;
        }
        auto sigma = [](double t) {
            if (t >= 0.0) return 1.0 / (1.0 + std::exp(-t));
            const double e = std::exp(t);
            return e / (1.0 + e);
        };
        auto residual = [&](double c, double* curvature) { // sum_r w_r (y_r - sigma(eta_r + c)), compensated
            double sum = 0.0, compensation = 0.0, slope = 0.0;
            forEachRow(nullptr, [&](size_t i, size_t r, int t, double w, bool y) {
                const double q = sigma(eta(i, r, t) + c);
                const double term = w * ((y ? 1.0 : 0.0) - q);
                const double next = sum + term;
                compensation += (std::abs(sum) >= std::abs(term)) ? (sum - next) + term : (term - next) + sum;
                sum = next;
                slope += w * q * (1.0 - q);
            });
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
        if (!std::isfinite(shift)) return false;
        auto addCompensated = [](double& sum, double& comp, double term) {
            const double next = sum + term;
            comp += (std::abs(sum) >= std::abs(term)) ? (sum - next) + term : (term - next) + sum;
            sum = next;
        };
        // a_r = w_r (y_r - q_r), summed by subject and slot (with parents by parent and slot, mP, and slot 0 by
        // subject, m0: a parent entry stands for its parent's subjects); theta'eta
        std::vector<double> m(parents ? 0 : K * S, 0.0), mP(P * S, 0.0), m0(parents ? K : 0, 0.0);
        double thetaEta = 0.0, thetaEtaComp = 0.0;
        bool feasible = true;
        forEachRow(nullptr, [&](size_t i, size_t r, int t, double w, bool y) {
            const double e = eta(i, r, t);
            const double q = sigma(e + c) + shift;
            feasible = feasible && q >= 0.0 && q <= 1.0;
            const double a = w * ((y ? 1.0 : 0.0) - q);
            addCompensated(thetaEta, thetaEtaComp, a * e);
            if (parents) {
                m0[i] += a;
                double* mp = &mP[parentIndex(i) * S];
                for (size_t k = slotBegin(t); k < slotEnd(t); ++k) mp[intervalSlot[k]] += a * intervalTau[k];
                return;
            }
            for (int s = 0; s < S; ++s) m[i * S + s] += a * tau(t, s);
        });
        if (!feasible) return false;
        thetaEta += thetaEtaComp;
        double sActive = 1.0, sInactive = 1.0;
        auto boundOf = [&](size_t p) {
            return lowerBound.empty() ? -std::numeric_limits<double>::infinity() : lowerBound[p];
        };
        std::vector<double> dots(F.size());
        for (size_t p = 0; p < F.size(); ++p) {
            const int s = slotOf[F[p]];
            double dot = 0.0, dotComp = 0.0;
            for (GenericIterator<RealType> it(hX, F[p]); it; ++it) { // stored entries (at a parent's first subject)
                const size_t i = it.index();
                const double sum = !parents ? m[i * S + s] : (isParent[F[p]] ? mP[parentIndex(i) * S + s] : m0[i]);
                addCompensated(dot, dotComp, static_cast<double>(it.value()) * sum);
            }
            dot += dotComp;
            if (!std::isfinite(dot)) return false;
            dots[p] = dot;
            const double lb = boundOf(p);
            sActive = Base::dualScaleLimit(sActive, dot, lambda[p], lb);
            sInactive = Base::dualScaleLimit(sInactive, dot, lambda[p],
                (std::isfinite(lb) && beta[p] > lb) ? -std::numeric_limits<double>::infinity() : lb);
        }
        auto evaluateAt = [&](double scale, double* out) {
            double value = 0.0, compensation = 0.0;
            bool okRows = true;
            forEachRow(nullptr, [&](size_t i, size_t r, int t, double w, bool y) {
                const double yr = y ? 1.0 : 0.0;
                const double q = sigma(eta(i, r, t) + c) + shift;
                const double u = yr - scale * (yr - q);
                okRows = okRows && u >= 0.0 && u <= 1.0;
                const double term = -w * ((u > 0.0 ? u * std::log(u) : 0.0) + (u < 1.0 ? (1.0 - u) * std::log(1.0 - u) : 0.0));
                addCompensated(value, compensation, term);
            });
            if (!okRows) return false;
            addCompensated(value, compensation, -scale * thetaEta);
            for (size_t p = 0; p < F.size(); ++p) {
                addCompensated(value, compensation,
                    Base::dualCoordinateTerm(beta[p], scale * dots[p], lambda[p], boundOf(p)));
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

private:
    using Base::hX;
    using Base::hY;
    using Base::hKWeight;
    using Base::K;
    using Base::J;

    double subjectWeight(size_t i) const {
        return hKWeight.size() == K ? static_cast<double>(hKWeight[i]) : 1.0;
    }

    double rowWeight(size_t r) const {
        return pooled.rowWeight.empty() ? 1.0 : pooled.rowWeight[r];
    }

    double subjectOffset(size_t i) const {
        return pooled.subjectOffset.empty() ? 0.0 : pooled.subjectOffset[i];
    }

    double basisValue(int t, int b) const {
        return pooled.basis[static_cast<size_t>(t) * B + b];
    }

    double tau(int t, int s) const {
        return s == 0 ? 1.0 : basisValue(t, s - 1);
    }

    // sum_s tau_s(t) v_s, with v_0 given apart
    double linear2(int t, double v0, const double* v) const {
        double value = v0;
        for (int b = 0; b < B; ++b) value += basisValue(t, b) * v[b + 1];
        return value;
    }

    // sum_s tau_s(t) v_s
    double linear(int t, const double* v) const {
        return linear2(t, v[0], v);
    }

    size_t parentIndex(size_t i) const {
        return static_cast<size_t>(pooled.parentOf[i]);
    }

    // E_i = exp(state_i0 + offset_i): stored, or with parents F_p G_i (each its own exp, rounded once in the product)
    double expOf(size_t i) const {
        return parents ? parentExp[parentIndex(i)] * pieceExp[i] : subjectExp[i];
    }

    // The state of subject i: slot 0, and the slots (whose slot 0 is not read with parents)
    double slot0(size_t i) const {
        return parents ? parentState[parentIndex(i) * S] + pieceState[i] : state[i * S];
    }

    const double* slots(size_t i) const {
        return parents ? &parentState[parentIndex(i) * S] : &state[i * S];
    }

    // eta of row r (interval t) of subject i
    double eta(size_t i, size_t r, int t) const {
        double value = linear2(t, slot0(i), slots(i)) + subjectOffset(i);
        if (!pooled.rowOffset.empty()) value += pooled.rowOffset[r];
        return value;
    }

    // the direction's change of eta in a row of subject i at interval t (setDirection())
    double directionAt(size_t i, int t) const {
        if (!parents) return linear(t, &direction[i * S]);
        const double* d = &parentDirection[parentIndex(i) * S];
        return linear2(t, d[0] + pieceDirection[i], d);
    }

    // the subjects an entry of column j stands for (PieceIterator): its parent's for a parent column
    const PooledRows* parentRows(int j) const {
        return isParent[j] ? &pooled : nullptr;
    }

    // the work of a coordinate's gradient and update: its entries, with parents the subjects they stand for
    size_t entryWork(int j, const Column& col) const {
        return parents ? colPieces[j] : col.n;
    }

    // with parents: the slots s with tau_s(t) != 0 at interval t (slot 0 first), [slotBegin(t), slotEnd(t)) of
    // intervalSlot and intervalTau
    size_t slotBegin(int t) const { return intervalSlotStart[B > 0 ? t : 0]; }
    size_t slotEnd(int t) const { return intervalSlotStart[(B > 0 ? t : 0) + 1]; }

    // f(i, sw, t, w, d1, d2) for the rows with weight of the subjects of parent p (their loss's derivatives in eta)
    // that have entries in the layout of F (secondOrderPrepare()), or of all of them when the parent has (at its
    // first subject)
    template <typename Row>
    void forParentRows(size_t p, Row f) const {
        const size_t i0 = pooled.parentStart[p];
        const bool all = rowStartF[i0] < pieceStartF[i0];
        for (size_t i = i0; i < pooled.parentStart[p + 1]; ++i) {
            const double sw = subjectWeight(i);
            if (sw == 0.0 || !(all || pieceStartF[i] < rowStartF[i + 1])) continue;
            for (size_t r = pooled.rowStart[i]; r < pooled.rowStart[i + 1]; ++r) {
                const double w = rowWeight(r);
                if (w == 0.0) continue;
                const int t = pooled.intervalOf(i, r);
                double d1, d2;
                rowDerivatives(i, r, t, &d1, &d2);
                f(i, sw, t, w, d1, d2);
            }
        }
    }

    // An event row under the cloglog link, mu = e^eta: the loss -log(1 - e^-mu) and its derivatives in eta,
    // -mu / (e^mu - 1) and mu e^-mu (e^-mu + mu - 1) / (1 - e^-mu)^2
    static void cloglogEvent(double eta, double* loss, double* d1, double* d2) {
        const double mu = std::exp(eta);
        const double em = std::exp(-mu);
        const double q = -std::expm1(-mu); // 1 - e^-mu
        *loss = (mu > 0.693) ? -std::log1p(-em) : -std::log(q);
        *d1 = -mu * em / q;
        const double c = (mu < 1e-3) ? mu * mu * (0.5 - mu / 6.0 + mu * mu / 24.0) : em + mu - 1.0; // series where it cancels
        *d2 = mu * em * c / (q * q);
    }

    // The loss (negative log likelihood) of a row and its first and second derivatives in eta
    void rowTerms(double eta, bool y, double* loss, double* d1, double* d2) const {
        if (pooled.cloglog) {
            if (y) {
                cloglogEvent(eta, loss, d1, d2);
            } else {
                const double mu = std::exp(eta);
                *loss = mu;
                *d1 = mu;
                *d2 = mu;
            }
        } else {
            const double p = 1.0 / (1.0 + std::exp(-eta));
            *loss = std::max(eta, 0.0) + std::log1p(std::exp(-std::abs(eta))) - (y ? eta : 0.0);
            *d1 = p - (y ? 1.0 : 0.0);
            *d2 = p * (1.0 - p);
        }
    }

    // Subject i: m_s = sum_r w_r d1_r tau_s(t_r) and M_ss' = sum_r w_r d2_r tau_s tau_s' (row weights only)
    void subjectSums(size_t i, std::vector<double>* m, std::vector<double>* M) const {
        if (m) std::fill(m->begin(), m->end(), 0.0);
        if (M) std::fill(M->begin(), M->end(), 0.0);
        for (size_t r = pooled.rowStart[i]; r < pooled.rowStart[i + 1]; ++r) {
            const double w = rowWeight(r);
            if (w == 0.0) continue;
            const int t = pooled.intervalOf(i, r);
            double d1, d2;
            rowDerivatives(i, r, t, &d1, &d2);
            for (int s = 0; s < S; ++s) {
                const double ts = tau(t, s);
                if (ts == 0.0) continue; // adds nothing to row s (and column s) of M
                if (m) (*m)[s] += w * d1 * ts;
                if (M) {
                    for (int s2 = 0; s2 < S; ++s2) (*M)[s * S + s2] += w * d2 * ts * tau(t, s2);
                }
            }
        }
    }

    // The first and second derivatives in eta of the loss of row r (interval t) of subject i, from the cached
    // exp(eta_r) = E_i R_r under the logit link
    void rowDerivatives(size_t i, size_t r, int t, double* d1, double* d2) const {
        rowDerivativesAt(expOf(i), i, r, t, d1, d2);
    }

    void rowDerivativesAt(double Ei, size_t i, size_t r, int t, double* d1, double* d2) const {
        if (!pooled.cloglog && Ei > 0.0 && Ei < std::numeric_limits<double>::max()) {
            const double e = rowExp.empty() ? Ei : Ei * rowExp[r];
            const double p = std::isinf(e) ? 1.0 : e / (1.0 + e); // R_r may overflow
            *d1 = p - (pooled.eventOf(i, r, hY[i]) ? 1.0 : 0.0);
            *d2 = p * (1.0 - p);
            return;
        }
        double loss;
        rowTerms(eta(i, r, t), pooled.eventOf(i, r, hY[i]), &loss, d1, d2);
    }

    // R_r of the rows of subject i where tau_s is not 0 (all rows: s < 0), and A_i under cloglog; Count: adds the
    // change in the count of R_r that are not normal numbers to *nonNormalChange
    template <bool Count = false>
    void refreshRows(size_t i, int s, long* nonNormalChange = nullptr) {
        const double* st = slots(i);
        if (!rowExp.empty()) {
            for (size_t r = pooled.rowStart[i]; r < pooled.rowStart[i + 1]; ++r) {
                const int t = pooled.intervalOf(i, r);
                if (s > 0 && tau(t, s) == 0.0) continue;
                double value = parents ? linear2(t, 0.0, st) : linear(t, st) - st[0]; // the time slots
                if (!pooled.rowOffset.empty()) value += pooled.rowOffset[r];
                if (Count) {
                    const double old = rowExp[r];
                    rowExp[r] = std::exp(value);
                    *nonNormalChange += notNormal(rowExp[r]) - notNormal(old);
                } else {
                    rowExp[r] = std::exp(value);
                }
            }
        }
        if (pooled.cloglog) { // A_i
            double sum = 0.0;
            size_t e = eventStart[i];
            for (size_t r = pooled.rowStart[i]; r < pooled.rowStart[i + 1]; ++r) {
                if (e < eventStart[i + 1] && eventRow[e] == r) {
                    ++e;
                    continue;
                }
                sum += rowWeight(r) * (rowExp.empty() ? 1.0 : rowExp[r]);
            }
            nonEvent[i] = sum;
        }
    }

    // refreshRows() of the rows of parent p where tau_s != 0 (s > 0, logit: no A_i), in one pass over them
    template <bool Count>
    void refreshParentRows(size_t p, int s, long* nonNormalChange) {
        const double* st = &parentState[p * S];
        const size_t r1 = pooled.rowStart[pooled.parentStart[p + 1]];
        for (size_t r = pooled.rowStart[pooled.parentStart[p]]; r < r1; ++r) {
            const int t = pooled.interval[r];
            if (tau(t, s) == 0.0) continue;
            double value = linear2(t, 0.0, st); // the time slots
            if (!pooled.rowOffset.empty()) value += pooled.rowOffset[r];
            if (Count) {
                const double old = rowExp[r];
                rowExp[r] = std::exp(value);
                *nonNormalChange += notNormal(rowExp[r]) - notNormal(old);
            } else {
                rowExp[r] = std::exp(value);
            }
        }
    }

    void refreshAll() {
        if (parents) { // parent p writes its own F_p and its subjects' G_i, R_r, A_i
            runTasks((P + subjectBlock - 1) / subjectBlock, [&](size_t b, int) {
                for (size_t p = b * subjectBlock; p < std::min(P, (b + 1) * subjectBlock); ++p) {
                    parentExp[p] = std::exp(parentState[p * S]);
                    for (size_t i = pooled.parentStart[p]; i < pooled.parentStart[p + 1]; ++i) {
                        pieceExp[i] = std::exp(pieceState[i] + subjectOffset(i));
                        refreshRows(i, -1);
                    }
                }
            });
        } else { // subject i writes its own E_i, R_r, A_i
            runTasks((K + subjectBlock - 1) / subjectBlock, [&](size_t b, int) {
                for (size_t i = b * subjectBlock; i < std::min(K, (b + 1) * subjectBlock); ++i) {
                    subjectExp[i] = std::exp(state[i * S] + subjectOffset(i));
                    refreshRows(i, -1);
                }
            });
        }
        scanState(); // every E_i and R_r from this state
        if (this->driftTracking) { // a new epoch
            nonNormal = countNonNormal();
            this->restartDrift();
        }
    }

    // ---- Zero certificates: drift bounds (see CyclicCoordinateDescent::certifiedZero()) ----
    //
    // The logistic engine keeps e = exp(eta) per row and multiplies it by exp(delta x) in an update. Here
    // e_r = E_i R_r, and an update recomputes E_i = exp(state_i0 + offset_i) (slot 0) or R_r = exp(eta_r - state_i0
    // - offset_i) (slot s > 0, the rows where tau_s != 0) from the state. The log of the ratio of the computed new
    // and old values is then delta x tau within kappa, the rounding of the two arguments and of the two exps
    // (recordDrift()). The arguments' rounding grows with |state|, so kappa uses the largest |state_is| seen since
    // the last refreshAll() (every stored E_i and R_r was computed from a state since then; a slot-0 update does
    // not recompute R_r, whose rounding is that of the state_i0 when it was last computed). The bound needs E_i and
    // R_r to be normal numbers (a relative error): while any is not, every update starts a new epoch. The running
    // maximum is kept whether tracking or not (a scan of the state in refreshAll(), a comparison per entry in an
    // update), so that it covers every state since the last refreshAll() when tracking is switched on.
    //
    // With parents, E_i = F_p G_i: an update of a slot-0 parent-level column recomputes F_p = exp(a_p), one of a
    // subject column G_i = exp(b_i + offset_i); E_i is their product, computed where it is read (expOf()). The log of
    // the ratio of the computed new and old F_p (or G_i) is delta x within the bound above, with |state| the largest
    // of |a_p| and |b_i| (maxAbsStateSlot[0]); the old and the new E_i are each the product of the stored factors
    // rounded once, within eps / 2 of it, which adds eps to the log of their ratio (4 eps in recordDrift(), doubled
    // for margin as the rest). Time slots and R_r are as above (R_r from the time slots alone, fewer terms than the
    // bound counts). F_p and G_i must be normal numbers too, and so must their products (productsMayNotBeNormal()).

    static long notNormal(double v) {
        return (v >= std::numeric_limits<double>::min() && v <= std::numeric_limits<double>::max()) ? 0 : 1;
    }

    bool driftSupported() const {
        return std::is_same<RealType, double>::value && !this->legacy && !pooled.cloglog;
    }

    long countNonNormal() const {
        long count = productsMayNotBeNormal();
        for (double v : subjectExp) count += notNormal(v); // empty with parents
        for (double v : rowExp) count += notNormal(v);
        for (double v : parentExp) count += notNormal(v); // empty without parents
        for (double v : pieceExp) count += notNormal(v);
        return count;
    }

    // With parents E_i = F_p G_i is computed where it is read: a normal number when |a_p| + |b_i + offset_i| < 700
    // (exp(-708) and exp(709) bound the normal numbers), which this checks by the running maximum of |state| slot 0
    long productsMayNotBeNormal() const {
        return (parents && !(2.0 * maxAbsStateSlot[0] + maxSubjectOffset < 700.0)) ? 1 : 0;
    }

    void scanState() {
        std::fill(maxAbsStateSlot.begin(), maxAbsStateSlot.end(), 0.0);
        if (parents) { // slot 0: a_p and b_i
            for (size_t p = 0; p < P; ++p) {
                for (int s = 0; s < S; ++s) {
                    maxAbsStateSlot[s] = std::max(maxAbsStateSlot[s], std::abs(parentState[p * S + s]));
                }
            }
            for (size_t i = 0; i < K; ++i) maxAbsStateSlot[0] = std::max(maxAbsStateSlot[0], std::abs(pieceState[i]));
            return;
        }
        for (size_t i = 0; i < K; ++i) {
            for (int s = 0; s < S; ++s) {
                maxAbsStateSlot[s] = std::max(maxAbsStateSlot[s], std::abs(state[i * S + s]));
            }
        }
    }

    // Once per model (the data do not change), on the first use: not paid by fits without certificates
    void buildDrift() {
        if (driftBuilt) return;
        rowWeightsBinary = true;
        for (double w : pooled.rowWeight) rowWeightsBinary = rowWeightsBinary && (w == 0.0 || w == 1.0);
        maxRowOffset = 0.0;
        for (double o : pooled.rowOffset) maxRowOffset = std::max(maxRowOffset, std::abs(o));
        maxTauSlot.assign(S, 0.0);
        maxTauSlot[0] = 1.0;
        std::vector<char> basis01(S, 1); // tau_s in {0, 1}
        const size_t T = (B > 0) ? pooled.basis.size() / B : 0;
        for (size_t t = 0; t < T; ++t) {
            for (int b = 0; b < B; ++b) {
                const double v = basisValue(static_cast<int>(t), b);
                maxTauSlot[b + 1] = std::max(maxTauSlot[b + 1], std::abs(v));
                if (v != 0.0 && v != 1.0) basis01[b + 1] = 0;
            }
        }
        // colRows: the rows whose e an update recomputes, which are also the rows its gradient reads: every row of
        // the subjects with x != 0 (slot 0; x = 0 leaves E_i as it is), or the rows where tau_s != 0 of every
        // subject in the column (slot s; R_r is recomputed from the current state_i0 even where x = 0)
        colRows.assign(J, 0.0);
        colMaxAbsX.assign(J, 0.0);
        colIndicator.assign(J, 0);
        for (size_t j = 0; j < J; ++j) {
            const int s = slotOf[j];
            bool ones = true;
            for (PieceIterator<RealType> it(hX, static_cast<int>(j), parentRows(static_cast<int>(j))); it; ++it) {
                const size_t i = it.index();
                const double x = static_cast<double>(it.value());
                ones = ones && x == 1.0;
                colMaxAbsX[j] = std::max(colMaxAbsX[j], std::abs(x));
                if (s == 0 && x == 0.0) continue;
                for (size_t r = pooled.rowStart[i]; r < pooled.rowStart[i + 1]; ++r) {
                    if (s == 0 || tau(pooled.intervalOf(i, r), s) != 0.0) colRows[j] += 1.0;
                }
            }
            colIndicator[j] = (ones && basis01[s]) ? 1 : 0;
        }
        hessianVersion.assign(J, -1);
        hessianValue.assign(J, 0.0);
        driftBuilt = true;
    }

    // Entries [q0, q1) of column col (slot s) moved by beta: the state, then E_i (slot 0) or R_r (and A_i). Returns
    // the largest |state| written; Count (while tracking drift): adds the change in the count of E_i and R_r that are
    // not normal numbers to *nonNormalChange
    template <bool Count>
    double updateEntries(const Column& col, size_t q0, size_t q1, double beta, int s, long* nonNormalChange) {
        if (parents) return updateParentEntries<Count>(col, q0, q1, beta, s, nonNormalChange);
        double largest = 0.0;
        for (size_t q = q0; q < q1; ++q) {
            const size_t i = col.row(q);
            double& v = state[i * S + s];
            v += beta * col.value(q);
            largest = std::max(largest, std::abs(v));
            if (s == 0) {
                const double old = subjectExp[i];
                subjectExp[i] = std::exp(v + subjectOffset(i));
                if (Count) *nonNormalChange += notNormal(subjectExp[i]) - notNormal(old);
            } else {
                refreshRows<Count>(i, s, nonNormalChange);
            }
        }
        return largest;
    }

    // updateEntries() with parents: a parent-level column moves a_p (slot 0: F_p) or a time slot (R_r of its parent's
    // rows); a subject column (slot 0) moves b_i and G_i. E_i = F_p G_i is not stored (expOf()). The subjects of the
    // entries are disjoint, so the tasks of a coordinate stay elementwise. One loop per kind of column (the tests once
    // per call, not per entry)
    template <bool Count>
    double updateParentEntries(const Column& col, size_t q0, size_t q1, double beta, int s, long* nonNormalChange) {
        double largest = 0.0;
        if (col.parents && s == 0) {
            for (size_t q = q0; q < q1; ++q) {
                const size_t p = parentIndex(col.row(q));
                double& v = parentState[p * S];
                v += beta * col.value(q);
                largest = std::max(largest, std::abs(v));
                const double old = parentExp[p];
                parentExp[p] = std::exp(v);
                if (Count) *nonNormalChange += notNormal(parentExp[p]) - notNormal(old);
            }
        } else if (col.parents) {
            for (size_t q = q0; q < q1; ++q) {
                const size_t i0 = col.row(q);
                const size_t p = parentIndex(i0);
                double& v = parentState[p * S + s];
                v += beta * col.value(q);
                largest = std::max(largest, std::abs(v));
                if (pooled.cloglog) {
                    for (size_t i = i0; i < col.end(q); ++i) refreshRows<Count>(i, s, nonNormalChange);
                } else {
                    refreshParentRows<Count>(p, s, nonNormalChange);
                }
            }
        } else {
            for (size_t q = q0; q < q1; ++q) {
                const size_t i0 = col.row(q);
                double& v = pieceState[i0];
                v += beta * col.value(q);
                largest = std::max(largest, std::abs(v));
                const double old = pieceExp[i0];
                pieceExp[i0] = std::exp(v + subjectOffset(i0));
                if (Count) *nonNormalChange += notNormal(pieceExp[i0]) - notNormal(old);
            }
        }
        return largest;
    }

    // The drift of p = e / (1 + e) in an update of column j (slot s) by delta, as the logistic engine bounds it
    // (ModelSpecifics.hpp, updateXBetaImpl()), with the log of every row's factor within |delta x tau| + kappa:
    // - kappa: the arguments of exp are sums of at most B + 3 terms, each at most max|tau_q| max|state_q| or an
    //   offset, so each rounds within (B + 3) eps / 2 of their absolute sum, and an exp within eps (doubled
    //   throughout for margin);
    // - a column of 1s (colIndicator) moves every row the way of delta, by at most tanh((|delta| + kappa) / 4) and
    //   by at most p (1 - p) G, G = exp(|delta| + kappa) - 1, and against it by at most kappa / 4; right after the
    //   column's gradient (hessianVersion), the rows' sum of p (1 - p) is that gradient's Hessian (0/1 weights);
    //   0.25 bounds the largest p (1 - p) (no work per row in the gradient)
    // - another column moves every row by at most tanh((|delta| max|x| max|tau_s| + kappa) / 4), either way.
    void recordDrift(double delta, int j, int s) {
        const double eps = std::numeric_limits<double>::epsilon();
        double kappa;
        if (s == 0) {
            const double m = maxAbsStateSlot[0];
            kappa = eps * (2.0 * m + 2.0 * (m + maxSubjectOffset)) + 4.0 * eps;
            if (parents) kappa += 4.0 * eps; // the products E_i = F_p G_i
        } else {
            double sum = maxRowOffset;
            for (int q = 0; q < S; ++q) sum += maxTauSlot[q] * maxAbsStateSlot[q];
            kappa = 2.0 * (B + 4) * eps * sum + 4.0 * eps;
        }
        kappa *= 1.0 + 1E-12;
        const double terms = colRows[j];
        const double ad = std::abs(delta) * (1.0 + 4.0 * eps);
        double up = 0.0, down = 0.0, maxUp = 0.0, maxDown = 0.0;
        if (colIndicator[j]) {
            const bool rises = delta > 0.0;
            const double growth = std::expm1(ad + kappa) * (1.0 + 4.0 * eps) + 4.0 * eps;
            const double largestMove = std::min(1.0, std::tanh(0.25 * (ad + kappa)) * (1.0 + 1E-12) + 10.0 * eps);
            const double wrong = std::min(1.0, 0.25 * kappa * (1.0 + 1E-12) + 10.0 * eps); // against the step
            double sum = terms * largestMove, largest = largestMove;
            const double h = hessianValue[j];
            const bool fromHessian = hessianVersion[j] == this->expVersion && h >= 0.0 &&
                h <= std::numeric_limits<double>::max();
            if (fromHessian) {
                sum = std::min(growth * (h * (1.0 + (terms + 8.0) * eps) + 4.0 * eps * terms) * (1.0 + 1E-12) +
                               10.0 * eps * terms, sum);
                largest = std::min(largestMove, 0.25 * growth * (1.0 + 1E-12) + 10.0 * eps);
            }
            const double wrongSum = terms * wrong;
            if (rises) {
                up = sum; maxUp = largest; down = wrongSum; maxDown = wrong;
            } else {
                down = sum; maxDown = largest; up = wrongSum; maxUp = wrong;
            }
            if (fromHessian) { // the step's way by the column's Hessian bucket; against it for every column
                this->recordSidedDrift(AbstractModelSpecifics::GradientDrift::bucketOf(h), rises ? sum : 0.0,
                                       rises ? 0.0 : sum, rises ? growth : 0.0, rises ? 0.0 : growth);
                this->recordSidedDrift(0, rises ? 0.0 : wrongSum, rises ? wrongSum : 0.0, 0.0, 0.0);
            } else {
                this->recordSidedDrift(0, up, down, 0.0, 0.0);
            }
        } else {
            const double scale = colMaxAbsX[j] * maxTauSlot[s];
            const double largestMove = std::min(1.0,
                std::tanh(0.25 * (ad * scale * (1.0 + 4.0 * eps) + kappa)) * (1.0 + 1E-12) + 10.0 * eps);
            up = down = terms * largestMove;
            maxUp = maxDown = largestMove;
            this->recordSidedDrift(0, up, down, 0.0, 0.0);
        }
        this->accumulate(this->driftUp, up);
        this->accumulate(this->driftDown, down);
        this->accumulate(this->driftMaxUp, maxUp);
        this->accumulate(this->driftMaxDown, maxDown);
        ++this->driftUpdates;
        if (!std::isfinite(this->driftUp + this->driftDown + this->driftMaxUp + this->driftMaxDown)) {
            this->restartDrift();
        }
    }

    // f(i, r, t, w, y) over the rows with positive weight; weights (one per subject) replace the case weights
    template <typename F>
    void forEachRow(const double* weights, F f) const {
        for (size_t i = 0; i < K; ++i) {
            const double sw = weights ? weights[i] : subjectWeight(i);
            if (sw == 0.0) continue;
            for (size_t r = pooled.rowStart[i]; r < pooled.rowStart[i + 1]; ++r) {
                const double w = sw * rowWeight(r);
                if (w != 0.0) f(i, r, pooled.intervalOf(i, r), w, pooled.eventOf(i, r, hY[i]));
            }
        }
    }

    // -sum_r w_r loss_r at the state plus t times the direction, if withDirection (a compensated sum). With threads the
    // terms are computed on them, by subject, and then added here in row order with the same compensated sum: the same
    // bit for bit. They are kept for a window of subjects at a time, of at most termWindow rows (or one subject), in
    // bounded memory
    double logLikelihood(const double* weights, bool withDirection, double t) const {
        auto term = [&](size_t i, size_t r, int interval, double w, bool y) {
            double e = eta(i, r, interval);
            if (withDirection) e += t * directionAt(i, interval);
            double loss, d1, d2;
            rowTerms(e, y, &loss, &d1, &d2);
            return -w * loss;
        };
        double sum = 0.0, compensation = 0.0;
        auto add = [&](double term) {
            const double next = sum + term;
            compensation += (std::abs(sum) >= std::abs(term)) ? (sum - next) + term : (term - next) + sum;
            sum = next;
        };
        if (pool) {
            const size_t window = logistic::termWindow;
            for (size_t i0 = 0, i1; i0 < K; i0 = i1) {
                const size_t first = pooled.rowStart[i0];
                i1 = std::max(i0 + 1, static_cast<size_t>(std::upper_bound(pooled.rowStart.begin() + i0,
                    pooled.rowStart.begin() + K + 1, first + window) - pooled.rowStart.begin()) - 1);
                const size_t rows = pooled.rowStart[i1] - first;
                if (llTerm.size() < rows) {
                    llTerm.resize(rows);
                    llUse.resize(rows);
                }
                runTasks((i1 - i0 + subjectBlock - 1) / subjectBlock, [&](size_t b, int) { // the rows forEachRow() visits
                    for (size_t i = i0 + b * subjectBlock; i < std::min(i1, i0 + (b + 1) * subjectBlock); ++i) {
                        const double sw = weights ? weights[i] : subjectWeight(i);
                        for (size_t r = pooled.rowStart[i]; r < pooled.rowStart[i + 1]; ++r) {
                            const double w = sw * rowWeight(r);
                            llUse[r - first] = sw != 0.0 && w != 0.0;
                            if (llUse[r - first]) {
                                llTerm[r - first] = term(i, r, pooled.intervalOf(i, r), w, pooled.eventOf(i, r, hY[i]));
                            }
                        }
                    }
                });
                for (size_t r = 0; r < rows; ++r) {
                    if (llUse[r]) add(llTerm[r]);
                }
            }
            return sum + compensation;
        }
        forEachRow(weights, [&](size_t i, size_t r, int interval, double w, bool y) {
            add(term(i, r, interval, w, y));
        });
        return sum + compensation;
    }

    void setLrCostModel(bool on) { lrCostModel = on; }

    double costRatio(const std::vector<int>& F, bool conjugateGradient) const {
        if (!supportsSecondOrder()) return std::numeric_limits<double>::quiet_NaN();
        return lrCostModel ? lrCostRatio(F, conjugateGradient) : ownCostRatio(F, conjugateGradient);
    }

    // The work of plr itself (the default): a CCD visit of an entry covers its subject's rows in every slot (a parent
    // entry its parent's subjects' rows). The pairs of the Hessian block: by subject; with parents a parent's entries
    // among themselves once, and each subject's with its parent's and its own (parentPairs())
    double ownCostRatio(const std::vector<int>& F, bool conjugateGradient) const {
        const double aCycle = 4.0, aRows = 0.75, aCholesky = 0.035, aLinear = 1.0, aRow = 2.0, aAll = 40.0;
        std::vector<int> count(K, 0); // entries of F by subject (with parents: of its subject columns)
        std::vector<int> parentCount(P, 0); // with parents: entries of the parent columns of F by parent
        double cycle = 0.0, entries = 0.0;
        for (int j : F) {
            if (parents) {
                const Column col = column(j);
                for (size_t q = 0; q < col.n; ++q) {
                    const size_t i = col.row(q);
                    if (col.parents) {
                        ++parentCount[parentIndex(i)];
                    } else {
                        ++count[i];
                    }
                    entries += 1.0;
                    cycle += static_cast<double>(pooled.rowStart[col.end(q)] - pooled.rowStart[i]) * S;
                }
                continue;
            }
            for (GenericIterator<RealType> it(hX, j); it; ++it) {
                const size_t i = it.index();
                ++count[i];
                entries += 1.0;
                cycle += static_cast<double>(pooled.rowStart[i + 1] - pooled.rowStart[i]) * S;
            }
        }
        double pairs = 0.0;
        if (parents) {
            for (size_t p = 0; p < P; ++p) {
                const double nP = static_cast<double>(parentCount[p]);
                pairs += 0.5 * nP * nP;
                for (size_t i = pooled.parentStart[p]; i < pooled.parentStart[p + 1]; ++i) {
                    pairs += nP * count[i] + 0.5 * static_cast<double>(count[i]) * count[i];
                }
            }
        } else {
            for (size_t i = 0; i < K; ++i) pairs += 0.5 * static_cast<double>(count[i]) * count[i];
        }
        const double rows = static_cast<double>(pooled.rows());
        const double f = static_cast<double>(F.size());
        const double fixed = 2.0 * aLinear * entries + aAll * rows * S;
        const double newton = conjugateGradient ?
            45.0 * (2.0 * aLinear * entries + 2.0 * aRow * rows * S) + fixed :
            aRows * (pairs + rows * S * S) + aCholesky * f * f * f / 3.0 + fixed;
        return (cycle > 0.0) ? newton / (aCycle * cycle) : std::numeric_limits<double>::quiet_NaN();
    }

    // lr's cost model (lrNewtonCostRatio) on the expanded person-interval rows, counted without expanding them
    // (createControl(plrCostModel = "lr")). A row holds a subject's entries of time-independent columns (all its rows, as
    // lr stores them) and those of time-basis and interaction columns whose basis value is not 0 in its interval
    double lrCostRatio(const std::vector<int>& F, bool conjugateGradient) const {
        const double aCycle = 4.0, aRows = 0.75, aCholesky = 0.035, aLinear = 1.0, aRow = 2.0, aAll = 40.0;
        std::vector<double> count(K * S, 0.0); // entries of F by subject and slot (slot > 0: nonzero values)
        for (int j : F) {
            const int s = slotOf[j];
            for (PieceIterator<RealType> it(hX, j, parentRows(j)); it; ++it) {
                if (s == 0 || it.value() != static_cast<RealType>(0)) count[it.index() * S + s] += 1.0;
            }
        }
        double entries = 0.0, rowsSquared = 0.0; // exact: integers below 2^53
        for (size_t i = 0; i < K; ++i) {
            for (size_t r = pooled.rowStart[i]; r < pooled.rowStart[i + 1]; ++r) {
                const int t = pooled.intervalOf(i, r);
                double c = count[i * S];
                for (int s = 1; s < S; ++s) {
                    if (tau(t, s) != 0.0) c += count[i * S + s];
                }
                entries += c;
                rowsSquared += 0.5 * c * c;
            }
        }
        const double rows = static_cast<double>(pooled.rows());
        const double f = static_cast<double>(F.size());
        const double fixed = 2.0 * aLinear * entries + aAll * rows;
        const double newton = conjugateGradient ?
            45.0 * (2.0 * aLinear * entries + 2.0 * aRow * rows) + fixed :
            aRows * rowsSquared + aCholesky * f * f * f / 3.0 + fixed;
        return (entries > 0.0) ? newton / (aCycle * entries) : std::numeric_limits<double>::quiet_NaN();
    }

    std::vector<double> denseColumn(int index) const {
        std::vector<double> x(K, 0.0);
        for (PieceIterator<RealType> it(hX, index, parentRows(index)); it; ++it) {
            x[it.index()] = static_cast<double>(it.value());
        }
        return x;
    }

    const PooledRows& pooled;
    int B = 0;                      // time-basis columns
    int S = 1;                      // state per subject: B + 1
    std::vector<int> slotOf;        // slot of each column: its time-basis column + 1, 0 for none
    std::vector<double> state;      // K x S, by subject (empty with parents)
    bool parents = false;           // pooled.hasParents()
    size_t P = 0;                   // parents
    std::vector<char> isParent;     // per column: a parent column (stored once per parent)
    std::vector<char> parentLevel;  // per column: its x beta is held per parent (parent columns, and the intercept)
    std::vector<int> parentFirst;   // with parents: each parent's first subject
    std::vector<double> parentState; // with parents: P x S, by parent (slot 0: a_p)
    std::vector<double> pieceState; // with parents: b_i, K
    std::vector<size_t> colPieces;  // with parents: per column, the subjects its entries stand for
    size_t maxParentRows = 1;       // the most rows of a parent (of a subject without parents)
    size_t maxParentPieces = 1;     // the most subjects of a parent
    std::vector<size_t> intervalSlotStart; // with parents: the slots with tau != 0 by interval (slotBegin())
    std::vector<int> intervalSlot;
    std::vector<double> intervalTau;
    std::vector<double> savedSummary;
    bool lrCostModel = false; // createControl(plrCostModel = "lr")

    std::vector<size_t> eventStart; // K + 1: the event rows of subject i are eventRow[eventStart[i] ...]
    std::vector<size_t> eventRow;
    std::vector<double> nonEvent;   // A_i
    std::vector<double> eventWeight; // sum of w_r over the event rows of each subject
    std::vector<double> subjectExp; // E_i = exp(state_i0 + offset_i) (empty with parents: expOf())
    std::vector<double> parentExp;  // with parents: F_p = exp(a_p), P
    std::vector<double> pieceExp;   // with parents: G_i = exp(b_i + offset_i), K
    std::vector<double> rowExp;     // R_r = exp(eta_r - state_i0 - offset_i); empty when 1 (no basis, no row offsets)

    // second order: X_F by subject, and the state of the direction
    std::vector<int> rowWiseF;
    std::vector<size_t> rowStartF;
    std::vector<size_t> pieceStartF; // with parents, K: where each subject's own entries start (after its parent's)
    std::vector<int> entryPosition;
    std::vector<double> entryValue;
    std::vector<int> spareF; // the layout before (secondOrderPrepare())
    std::vector<size_t> spareRowStartF;
    std::vector<size_t> sparePieceStartF;
    std::vector<int> spareEntryPosition;
    std::vector<double> spareEntryValue;
    std::vector<double> direction;
    std::vector<double> parentDirection; // with parents: P x S and K, as parentState and pieceState
    std::vector<double> pieceDirection;
    bool hasDirection = false;

    std::unique_ptr<WorkerPool> pool; // only with more than one thread

    // zero certificates (buildDrift(), axpyXBeta())
    bool driftBuilt = false;
    bool rowWeightsBinary = true;
    std::vector<double> colRows;      // the rows whose e an update of each column recomputes
    std::vector<double> colMaxAbsX;   // max |x| per column
    std::vector<char> colIndicator;   // a column of 1s whose slot's basis is 0 or 1 (certifiable)
    std::vector<double> maxTauSlot;   // max |tau_s|
    double maxRowOffset = 0.0;
    double maxSubjectOffset = 0.0;    // max |offset_i| (initialize())
    std::vector<double> maxAbsStateSlot; // max |state_is| since the last refreshAll()
    long nonNormal = 0;               // E_i and R_r that are not normal numbers (while tracking)
    std::vector<long> hessianVersion; // per column: expVersion of its last gradient (-1: not certifiable)
    std::vector<double> hessianValue; // and its Hessian

    // ---- Threads within one fit ----
    //
    // Results are the same bit for bit on any number of threads, and the same as on one. Some partitions of the work
    // depend on the threads (the parts of subjectParts(), the tasks of coordinateTasks() and of the Hessian block's
    // pairs); identity holds because every output gets the same terms, added in the same order, whatever the
    // partition. Every loop on the threads is one of:
    // - elementwise: each output (a subject's state, E_i, R_r and A_i, its slots of the direction, a place of a
    //   layout, a row's log-likelihood term) is written by one task, from inputs no task writes, with the
    //   expressions of the serial loop. A layout by subject is filled, within each subject, in column order, as one
    //   pass over the columns fills it;
    // - an ordered reduction: the tasks keep the terms, and the calling thread adds them in the serial order, with
    //   the serial expressions; no sum is split between tasks (parallelGradient(), logLikelihood(), fullGradient());
    // - exact: maxima and integer counts (axpyXBeta()).
    // The serial and threaded paths share each term's expressions (gradientTerms(), logLikelihood()'s term). Whether a
    // compiler fuses a product with the add that follows into one multiply-add can still differ between them:
    // clang vectorized the threaded gradient's sum of products, leaving its adds unfused where the serial pass fuses
    // them, so that loop is kept scalar (PLR_SCALAR_LOOP). GCC's default -ffp-contract=fast also fuses across
    // statements on targets with FMA (arm64, or x86-64 with -march=native); baseline x86-64 has no FMA. The tests
    // (test-threadsOneFit.R) compare 1 with 3 threads.

    // The tasks of one coordinate's gradient or update (threads of the pool, one task each): 1 (this thread) for a
    // column under coordinateMinEntries entries, or without coordinate threads; else one per
    // coordinateEntriesPerThread entries, at most coordinateMaxThreads. A run wakes only those threads
    // (WorkerPool::run()'s maxThreads). Measured on a CCW model (25,000 subjects): more than 4 threads per coordinate
    // made coordinate descent on 8 threads slower than on 4
    static constexpr size_t coordinateMinEntries = 4096;
    static constexpr size_t coordinateEntriesPerThread = 2048;
    static constexpr size_t coordinateMaxThreads = 4;

    size_t coordinateTasks(size_t n) const {
        if (!pool || !coordinateThreads || n < coordinateMinEntries) return 1;
        return std::min<size_t>(std::min<size_t>(static_cast<size_t>(pool->size()), coordinateMaxThreads),
                                (n + coordinateEntriesPerThread - 1) / coordinateEntriesPerThread);
    }

    Column column(int j) const {
        if (parents && parentLevel[j] && !isParent[j]) { // the intercept: one entry per parent, at its first subject
            Column c;
            c.rows = parentFirst.data();
            c.values = nullptr;
            c.n = P;
            c.parents = &pooled;
            return c;
        }
        const FormatType format = hX.getFormatType(j);
        const bool dense = format == DENSE || format == INTERCEPT;
        Column c;
        c.rows = dense ? nullptr : hX.getCompressedColumnVector(j);
        c.values = (format == SPARSE || format == DENSE) ? hX.getDataVector(j) : nullptr;
        c.n = dense ? static_cast<size_t>(hX.getNumberOfRows()) : static_cast<size_t>(hX.getNumberOfEntries(j));
        c.parents = parentRows(j);
        return c;
    }

    // Columns laid out by subject, as a pass over the columns in their order puts them: within a subject, its entries
    // in the order of the columns. With threads the subjects are cut into parts; a part passes over every column's
    // entries of its subjects (found by bisection: a column's subjects ascend) and writes only its subjects' counts
    // and places, so every place gets the same entry on any number of threads
    struct SubjectParts {
        size_t parts;
        std::vector<size_t> bound; // column c's first entry in part p: [c * (parts + 1) + p]
    };

    SubjectParts subjectParts(const std::vector<Column>& cols) const {
        SubjectParts sp;
        sp.parts = pool ? std::min<size_t>(2 * static_cast<size_t>(pool->size()), std::max<size_t>(1, K / 1024)) : 1;
        const size_t stride = sp.parts + 1;
        sp.bound.resize(cols.size() * stride);
        runTasks((cols.size() + 63) / 64, [&](size_t b, int) {
            for (size_t c = b * 64; c < std::min(cols.size(), (b + 1) * 64); ++c) {
                for (size_t p = 0; p <= sp.parts; ++p) {
                    const size_t i = K * p / sp.parts;
                    sp.bound[c * stride + p] = cols[c].rows ? static_cast<size_t>(std::lower_bound(cols[c].rows,
                        cols[c].rows + cols[c].n, static_cast<int>(i)) - cols[c].rows) : std::min(i, cols[c].n);
                }
            }
        });
        return sp;
    }

    void countBySubject(const std::vector<Column>& cols, const SubjectParts& sp, std::vector<size_t>& start) const {
        const size_t stride = sp.parts + 1;
        start.assign(K + 1, 0);
        runTasks(sp.parts, [&](size_t p, int) {
            for (size_t c = 0; c < cols.size(); ++c) {
                for (size_t q = sp.bound[c * stride + p]; q < sp.bound[c * stride + p + 1]; ++q) ++start[cols[c].row(q) + 1];
            }
        });
        for (size_t i = 0; i < K; ++i) start[i + 1] += start[i];
    }

    // put(e, c, q): entry q of column c at place e
    template <class Put>
    void fillBySubject(const std::vector<Column>& cols, const SubjectParts& sp, const std::vector<size_t>& start,
                       Put put) const {
        const size_t stride = sp.parts + 1;
        std::vector<size_t> next(start.begin(), start.end() - 1);
        runTasks(sp.parts, [&](size_t p, int) {
            for (size_t c = 0; c < cols.size(); ++c) {
                for (size_t q = sp.bound[c * stride + p]; q < sp.bound[c * stride + p + 1]; ++q) {
                    put(next[cols[c].row(q)]++, c, q);
                }
            }
        });
    }

    bool coordinateThreads = true; // setThreads() (not only setSecondOrderThreads())
    static constexpr size_t subjectBlock = 2048; // subjects per task of the elementwise loops

    // The capacity of a second-order buffer of n entries (a layout, hessianBlock()'s): n rounded up to a multiple of
    // 2^20, so that the working sets of later Newton iterations, a few entries larger or smaller, fit the layout and ask
    // hessianBlock() for the size the last call freed. Buffers of exactly n entries took new memory at each slightly
    // larger working set and left the freed ones resident (measured on macOS at 10^5 persons: up to +1.5 GB RSS).
    // Below 2^20 entries, n itself: a small fit keeps small buffers
    static size_t bufferCapacity(size_t n) {
        const size_t granule = static_cast<size_t>(1) << 20;
        return n < granule ? n : (n + granule - 1) / granule * granule;
    }
    std::vector<std::vector<Term>> termsOf; // parallelGradient(): the terms of each task (of a window)
    size_t maxSubjectRows = 1;        // the most rows of a subject
    std::vector<double> subjectM;     // fullGradient(): slot sums of a chunk of subjects
    mutable std::vector<double> llTerm; // logLikelihood(): terms by row of a window
    mutable std::vector<uint8_t> llUse;

    template <typename Task>
    void runTasks(size_t count, Task task) const {
        if (pool) {
            pool->run(count, task);
        } else {
            for (size_t t = 0; t < count; ++t) task(t, 0);
        }
    }
};

} // namespace bsccs

#endif /* POOLEDLOGISTICMODELSPECIFICS_HPP_ */
