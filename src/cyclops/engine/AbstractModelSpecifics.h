/*
 * AbstractModelSpecifics.h
 *
 *  Created on: Jul 13, 2012
 *      Author: msuchard
 */

#ifndef ABSTRACTMODELSPECIFICS_H_
#define ABSTRACTMODELSPECIFICS_H_

#include <vector>
#include <limits>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <map>
#include <cstddef>
#include <memory>

#include "Types.h"
#include "ModelData.h"
#include "../CcdInterface.h"

namespace bsccs {

typedef std::pair<double, double> GradientHessian;

//class AbstractModelData; // forward declaration
enum class ModelType; // forward declaration

// #ifdef DOUBLE_PRECISION
// 	typedef double real;
// #else
// 	typedef float real;
// #endif

// #define DEBUG_COX // Uncomment to get output for Cox model
// #define DEBUG_COX_MIN
// #define DEBUG_POISSON

// The entries of every column grouped by cross-validation fold; see ModelSpecifics::LogisticFoldPartition
struct AbstractFoldPartition {
	virtual ~AbstractFoldPartition() {}
	size_t bytes = 0;
};
typedef std::shared_ptr<const AbstractFoldPartition> FoldPartitionPtr;

class AbstractModelSpecifics {
public:
//	AbstractModelSpecifics(
//			const std::vector<real>& y,
//			const std::vector<real>& z);

	AbstractModelSpecifics(const AbstractModelData& intput);

	virtual ~AbstractModelSpecifics();

	virtual void initialize(
			int iN,
			int iK,
			int iJ,
			const void* iXi,
			// const CompressedDataMatrix<double>* iXI, // TODO Change to const&
			double* iNumerPid,
			double* iNumerPid2,
			double* iDenomPid,
			double* iXjY,
			std::vector<std::vector<int>* >* iSparseIndices,
			const int* iPid,
			double* iOffsExpXBeta,
			double* iXBeta,
			double* iOffs,
			double* iBeta,
			const double* iY) = 0; // pure virtual

	//virtual void setWeights(double* inWeights, bool useCrossValidation) = 0; // pure virtual
	virtual void setWeights(double* inWeights, double* cenWeights, bool useCrossValidation) = 0; // pure virtual

	virtual void computeGradientAndHessian(int index, double *ogradient,
			double *ohessian, bool useWeights) = 0; // pure virtual

	virtual void computeThirdDerivative(int index, double *othird, bool useWeights) = 0; // pure virtual

	virtual void computeMMGradientAndHessian(std::vector<GradientHessian>& gh, const std::vector<bool>& fixBeta, bool useWeights) = 0; // pure virtual

	virtual void computeNumeratorForGradient(int index, bool useWeights) = 0; // pure virtual

	virtual void computeFisherInformation(int indexOne, int indexTwo,
			double *oinfo, bool useWeights) = 0; // pure virtual

	virtual void computeSchoenfeldResiduals(int indexOne,
                                         std::vector<double>* residuals,
                                         std::vector<double>* times,
                                         std::vector<int>* strata,
                                         double* covariate,
                                         double* score,
                                            // double* residuals,
                                            // double* numerators,
                                            // double* denominators,
                                            bool useWeights) = 0; // pure virtual

	// Per-row contributions u (length K, row order of the data) to the derivative of the log likelihood
	// in the coefficient of column `index` at the current state, with the current case weights, so that
	// they sum to the gradient: for the robust (sandwich) variance. Models without them return false.
	virtual bool scoreContributions(int index, std::vector<double>& u) {
		return false;
	}

	virtual void updateXBeta(double realDelta, int index, bool useWeights) = 0; // pure virtual

	virtual void computeXBeta(double* beta, bool useWeights) = 0; // pure virtual

	virtual void computeRemainingStatistics(bool useWeights) = 0; // pure virtual

	virtual void computeFixedTermsInLogLikelihood(bool useCrossValidation) = 0; // pure virtual

	virtual void computeFixedTermsInGradientAndHessian(bool useCrossValidation) = 0; // pure virtual

	virtual double getLogLikelihood(bool useCrossValidation) = 0; // pure virtual

	virtual double getPredictiveLogLikelihood(double* weights) = 0; // pure virtual

    virtual void getPredictiveEstimates(double* y, double* weights) = 0; // pure virtual

    virtual double getGradientObjective(bool useCrossValidation) = 0; // pure virtual

    virtual void makeDirty();

    virtual void printTiming() = 0; // pure virtual

//	virtual void sortPid(bool useCrossValidation) = 0; // pure virtual

//	static bsccs::shared_ptr<AbstractModelSpecifics> factory(const ModelType modelType, const ModelData& modelData);

	virtual AbstractModelSpecifics* clone(ComputeDeviceArguments computeDevice) const = 0; // pure virtual

// 	static bsccs::shared_ptr<AbstractModelSpecifics> factory(const ModelType modelType,
//                                                            const ModelData& modelData,
//                                                            const DeviceType deviceType);

	static AbstractModelSpecifics* factory(const ModelType modelType,
                                           const AbstractModelData& modelData,
                                           const DeviceType deviceType,
                                           const std::string& deviceName,
                                           const bool legacy = false);

	// createControl(fitter = "legacy"): logistic regression and the grouped models run their Cyclops 3.7
	// kernels, so a fit reproduces earlier results; clone() copies it
	void setLegacy(bool value) { legacy = value; }

	virtual const std::vector<double> getXBeta() = 0;

	virtual const std::vector<double> getXBetaSave() = 0;

	virtual void saveXBeta() = 0;

	virtual void zeroXBeta() = 0;

	virtual void axpyXBeta(const double beta, const int j) = 0;

// GPU code
    virtual bool isGPU() = 0;

    virtual bool isCUDA() = 0;

	virtual void resetBeta() {};

	virtual void setThreads(int threads) {};

	// The dual objective at a feasible dual point of L1 logistic regression, for the duality-gap certificate (see
	// LogisticSecondOrder.hpp): F the free columns, lambda their L1 rates, lowerBound their lower bounds (<= 0, -Inf for
	// none; empty: none), beta their coefficients, intercept the position in F of the one free unpenalized column (-1:
	// none). False when the engine has no such dual or the point cannot be formed
	virtual bool dualObjective(const std::vector<int>& F, const std::vector<double>& lambda,
	                           const std::vector<double>& lowerBound, const std::vector<double>& beta, int intercept,
	                           double* dual) {
		return false;
	}

	// Parts of that dual for a column with u = X_j' theta, theta = s a: the largest scale s within the column's
	// constraint given the dot X_j' a (|u| <= lambda, or u <= lambda at a lower bound), and the combined term
	// beta * u - psi*(u), where psi*(u) = -lowerBound (-u - lambda) when lambda > 0, lowerBound finite and u < -lambda:
	// written as (beta - lowerBound) * (u + lambda) - beta * lambda so active lowerBound * u terms cancel identically
	static double dualScaleLimit(double scale, double dot, double lambda, double lowerBound) {
		const double size = std::isfinite(lowerBound) ? dot : std::abs(dot);
		return (lambda > 0.0 && size > 0.0) ? std::min(scale, lambda / size) : scale;
	}

	static double dualCoordinateTerm(double beta, double u, double lambda, double lowerBound) {
		if (lambda > 0.0 && std::isfinite(lowerBound) && u < -lambda) {
			return (beta - lowerBound) * (u + lambda) - beta * lambda;
		}
		return beta * u;
	}

	// threads for the second-order kernels alone (the logistic Hessian block), in cross-validation folds whose
	// coordinate descent keeps one thread; engines without such a kernel ignore it
	virtual void setSecondOrderThreads(int threads) {};

	// Gradients and Hessians of several coordinates at the current state, for coordinates that do
	// not change in between; returns false when the engine computes them one at a time
	virtual bool computeGradientsAndHessians(const std::vector<int>& indices,
	                                         std::vector<GradientHessian>& gh, bool useWeights) {
		return false;
	}

	// True when computeGradientsAndHessians() can compute several coordinates at once with the
	// current threads; otherwise a cycle with threads is the serial cycle
	virtual bool supportsConcurrentGradients() const {
		return false;
	}

	// Second-order API over a set F of columns (engine indices), for multi-coordinate (Newton)
	// moves and the Fisher information. Derivatives are of the negative log likelihood at the
	// current state with the current case weights; prior terms are the caller's. Engines without
	// the API return false from supportsSecondOrder() and from every call below.
	virtual bool supportsSecondOrder() const {
		return false;
	}

	// Prepares the kernels for columns F; the calls below rebuild it when given another F
	virtual bool secondOrderPrepare(const std::vector<int>& F) {
		return false;
	}

	// g = X_F'(u o dC) - c_F
	virtual bool fullGradient(const std::vector<int>& F, std::vector<double>& g) {
		return false;
	}

	// H = X_F' diag(u o dC) X_F - A_F'A_F: |F| x |F|, column-major, both triangles
	virtual bool hessianBlock(const std::vector<int>& F, std::vector<double>& H) {
		return false;
	}

	// Hv = H v without forming H
	virtual bool hessianVector(const std::vector<int>& F, const std::vector<double>& v,
	                           std::vector<double>& Hv) {
		return false;
	}

	// Caches z = X_F d for trialLogLikelihood() and commitStep()
	virtual bool setDirection(const std::vector<int>& F, const std::vector<double>& d) {
		return false;
	}

	// Log likelihood at beta + t d (d from setDirection()); the state does not change
	virtual double trialLogLikelihood(double t) {
		return std::numeric_limits<double>::quiet_NaN();
	}

	// Moves the state to beta + t d; the caller updates beta itself
	virtual bool commitStep(double t) {
		return false;
	}

	// max_k |x_k'd| of the direction cached by setDirection(): the eta trust region (Newton plan 2.6)
	virtual double directionMaxAbs() const {
		return std::numeric_limits<double>::quiet_NaN();
	}

	// Monotone likelihood in single coordinates (Newton plan 2.7): direction[i] = -1 (+1) when the likelihood
	// does not increase (decrease) in columns[i] whatever the other coefficients, so an unpenalized coefficient
	// diverges to -Inf (+Inf); 0 otherwise. False when the engine cannot tell.
	virtual bool separationDirections(const std::vector<int>& columns, std::vector<int>& direction) {
		return false;
	}

	// The values of column j in the likelihood's rows, where they are not those of X (plr: x times the time basis),
	// for the limit of a divergent coefficient: the distinct values, with 0 when some row has 0. False otherwise
	virtual bool likelihoodColumnValues(int j, std::vector<double>& values) {
		return false;
	}

	// diag(H) over F (likelihood part), one pass per column; for Jacobi preconditioning and kkt under Newton-CG
	virtual bool hessianDiagonal(const std::vector<int>& F, std::vector<double>& h) {
		return false;
	}

	// For the Woodbury preconditioner of Newton-CG (Phase 4): S2 = X_F' diag(u o dC) X_F (|F| x |F|, column-major,
	// both triangles) and B = U'A, the rows of A summed over `rank` bins of contiguous event-time groups with about
	// equal event weight, each scaled by 1 / sqrt(its number of groups) (rank x |F|, column-major); then
	// S2 - B'B >= S2 - A'A
	virtual bool woodburyParts(const std::vector<int>& F, int rank, std::vector<double>& S2, std::vector<double>& B) {
		return false;
	}

	// The work of one Newton-CG iteration (about 45 Hv, plan 2.5) in CCD cycles over F; NaN without the API
	virtual double newtonCgCostRatio(const std::vector<int>& F, bool preconditioned) {
		return std::numeric_limits<double>::quiet_NaN();
	}

	// r_B of the Newton plan (2.4): the work of one dense Newton iteration over F in units of one CCD cycle
	// over F, from compile-time per-term constants; NaN without the second-order API
	virtual double newtonCostRatio(const std::vector<int>& F) {
		return std::numeric_limits<double>::quiet_NaN();
	}

	// createControl(plrCostModel = "lr"): pooled logistic regression prices the work of lr on its expanded rows, so that
	// "auto" switches between coordinate descent and Newton where lr does (other engines: their own work, unchanged)
	virtual void setLrCostModel(bool on) {}

	virtual void turnOnSyncCV(int foldToCompute) = 0;

	virtual void turnOffSyncCV() = 0;

	virtual void turnOnStreamCV(int foldToCompute) = 0;

	bool syncCV = false;
	int syncCVFolds;

	virtual void setBounds(double initialBound) {};

	virtual void setPriorTypes(std::vector<int>& typeList) {};

	virtual void setPriorParams(std::vector<double>& paramList) {};

	virtual void updateDoneFolds(std::vector<bool>& donePool) {};

	virtual void runCCD(bool useCrossValidation, bool doItAll) {};

	virtual void updateBetaAndDelta(int index, bool useWeights) {};

	virtual void setFold(int fold) {};

	virtual void setHXBeta() {};

	// Cross-validation fold fits: rows with weight 0 are held out, and nothing reads their xBeta or
	// exp(xBeta) before getNewPredictiveLogLikelihood() recomputes both from beta, so a model may
	// leave them stale. Takes effect at the next setWeights().
	virtual void setHeldOutRowsUnused(bool unused) {};

	// Cross-validation: segmentOfRow[k] = s < folds if row k is held out in fold s only, folds if it is
	// in every training set and folds + 1 if in none. Returns the entries of every column grouped by
	// segment, to be shared read-only by the fold fits of one repetition, or nullptr if not supported.
	virtual FoldPartitionPtr makeFoldPartition(const std::vector<int>& segmentOfRow, int folds) const {
		return nullptr;
	}

	// After setWeights() with setHeldOutRowsUnused(true): fit fold `fold` over the training segments of
	// `partition` if they are exactly the weight-1 rows; nullptr stops using it
	virtual void setFoldPartition(FoldPartitionPtr partition, int fold) {};

	// Lazy intercept moves (see ModelSpecifics): switch on or off, and apply the pending move to every row
	virtual bool setLazyIntercept(bool on) { return false; }
	virtual void flushIntercept() {}

	// Bounds on how far the gradient of any Laplace indicator column can have moved since an earlier call
	// with the same epoch (see CyclicCoordinateDescent::certifiedZero()). Every total is an upper bound
	// that only grows within an epoch, rounded outward at each addition, so that a difference of two
	// readings bounds the drift between them (up to the rounding of the subtraction). valid is false when
	// the model keeps no such bounds.
	struct GradientDrift {
		// the increases and the decreases of p (as positive numbers) summed over all updates, and the sums
		// over updates of the largest increase and decrease of one row
		double up = 0.0;
		double down = 0.0;
		double maxUp = 0.0;
		double maxDown = 0.0;
		long updates = 0; // updates added in this epoch
		long epoch = 0;
		// Column-side bounds (see ModelSpecifics::recordSidedDrift()): updates are classed by the Hessian h
		// of the moving column in buckets b = bucketOf(h) (0 when unknown). For a certified column with
		// split bucket s, lowUp[s] and lowDown[s] sum the drift of the updates in buckets <= s by direction,
		// and highUp[s] and highDown[s] the growth G = exp|delta| - 1 of the updates above, by the direction
		// of the move; nullptr when not kept
		static const int buckets = 32;
		const double* lowUp = nullptr;
		const double* lowDown = nullptr;
		const double* highUp = nullptr;
		const double* highDown = nullptr;
		bool valid = false;
		// the rounding of p as a gradient reads it, per row, in eps, summed over the two readings that a
		// certificate compares: 3 each for lr (p read as (B e) / (1 + B e)), 4 each for plr (e = E_i R_r first)
		double endReadEps = 6.0;
		// The bucket of a Hessian: its binary exponent e (h = m 2^e, m in [0.5, 1)) plus 12, clamped to
		// [0, buckets); 0 for h below 2^-12, not positive or not finite. From the exponent bits: no libm.
		static int bucketOf(double h) {
			if (!(h >= 0x1p-12) || !(h <= std::numeric_limits<double>::max())) {
				return 0;
			}
			std::uint64_t bits;
			std::memcpy(&bits, &h, sizeof(bits));
			const int e = static_cast<int>((bits >> 52) & 0x7FF) - 1022;
			return std::max(0, std::min(buckets - 1, e + 12));
		}
	};
	virtual GradientDrift getGradientDrift() const { return GradientDrift(); }

	// Whether the model keeps the drift totals of getGradientDrift() (switching on starts a new epoch)
	virtual void setDriftTracking(bool on) {}

	// The rows whose p the gradient of column `index` sums, each with factor 1 (an indicator column), when
	// getGradientDrift() covers the column, so that a zero certificate can skip it; 0 otherwise
	virtual double getCertifiableRows(int index) { return 0.0; }

	virtual std::vector<double> getBeta() {
		std::vector<double> blah;
		blah.push_back(0);
		return(blah);
	};

	virtual double getPredictiveLogLikelihood(double* weights, int cvIndex) = 0; // pure virtual

	virtual void setWeights(double* inWeights, bool useCrossValidation, int index) = 0; // pure virtual

    virtual std::vector<double> getGradientObjectives() = 0; // pure virtual

protected:

//     template <class Engine>
//     static AbstractModelSpecifics* modelFactory(const ModelType modelType,
//                                            const ModelData& modelData);

    template <class Model, typename RealType>
    static AbstractModelSpecifics* deviceFactory(const ModelData<RealType>& modelData,
                                                 const DeviceType deviceType,
                                                 const std::string& deviceName);

    virtual void deviceInitialization() = 0;

	int getAlignedLength(int N);

	virtual void setPidForAccumulation(const double *weights) = 0;

	template <typename RealType>
	void setPidForAccumulationImpl(const RealType *weights);

	void setupSparseIndices(const int max);

	virtual bool allocateXjY(void) = 0; // pure virtual

	virtual bool allocateXjX(void) = 0; // pure virtual

	virtual bool initializeAccumulationVectors(void) = 0; // pure virtual

	virtual bool hasResetableAccumulators(void) = 0; // pure virtual

	template <class T>
	void fillVector(T* vector, const int length, const T& value) {
		for (int i = 0; i < length; i++) {
			vector[i] = value;
		}
	}

	template <class T>
	void zeroVector(T* vector, const int length) {
		fillVector(vector, length, T());
	}

protected:
	bool legacy = false;

//	const AbstractModelData& modelData;

// 	const std::vector<real>& oY;
// 	const std::vector<real>& oZ;
// 	const std::vector<int>& oPid;

	// TODO Change to const& (is never nullptr)
// 	const CompressedDataMatrix* hXI; // K-by-J-indicator matrix

	// RealVector accDenomPid;
	// RealVector accNumerPid;
	// RealVector accNumerPid2;

	std::vector<int> accReset;

// 	const std::vector<real>& hY;
// 	const std::vector<real>& hOffs;
// // 	const std::vector<int>& hPid;

	const std::vector<int>& hPidOriginal;
	int* hPid;
	size_t hPidSize;
	std::vector<int> hPidInternal;

	// RealVector hXBeta; // TODO Delegate to ModelSpecifics
	// RealVector hXBetaSave; // Delegate


	size_t N; // Number of patients
	size_t K; // Number of exposure levels
	size_t J; // Number of drugs

	// RealVector offsExpXBeta;
	// RealVector denomPid;
	// RealVector numerPid;
	// RealVector numerPid2;
	//
	// RealVector hXjY;
	// RealVector hXjX;
	// RealType logLikelihoodFixedTerm;

	typedef std::vector<int> IndexVector;
	typedef bsccs::shared_ptr<IndexVector> IndexVectorPtr;

	std::vector<IndexVectorPtr> sparseIndices; // TODO in c++11, are pointers necessary?

	typedef std::map<int, std::vector<double> > HessianMap;
	HessianMap hessianCrossTerms;

    // typedef bsccs::shared_ptr<CompressedDataColumn> CDCPtr;
	// typedef std::map<int, CDCPtr> HessianSparseMap;
	// HessianSparseMap hessianSparseCrossTerms;

	typedef std::vector<int> TimeTie;
	std::vector<TimeTie> ties;

	std::vector<int> beginTies;
	std::vector<int> endTies;

	// typedef bsccs::shared_ptr<CompressedDataMatrix> CdmPtr;

	// CdmPtr hXt;
	const MmBoundType boundType;
	std::vector<double> curvature;
};

typedef bsccs::shared_ptr<AbstractModelSpecifics> ModelSpecificsPtr;

} // namespace

#endif /* ABSTRACTMODELSPECIFICS_H_ */
