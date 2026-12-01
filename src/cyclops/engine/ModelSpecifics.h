/*
 * ModelSpecifics.h
 *
 *  Created on: Jul 13, 2012
 *      Author: msuchard
 */

#ifndef MODELSPECIFICS_H_
#define MODELSPECIFICS_H_

#include <cstdlib>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <complex>
#include <cstdint>

//#define CYCLOPS_DEBUG_TIMING
//#define CYCLOPS_DEBUG_TIMING_GPU_COX
//#define CYCLOPS_DEBUG_TIMING_LOW

#ifdef CYCLOPS_DEBUG_TIMING
    #include "Timing.h"
#endif

#include <type_traits>
#include <iterator>
#include <algorithm>
//#include <boost/tuple/tuple.hpp>
//#include <boost/iterator/zip_iterator.hpp>
//#include <boost/range/iterator_range.hpp>

//#include <boost/iterator/permutation_iterator.hpp>
//#include <boost/iterator/transform_iterator.hpp>
//#include <boost/iterator/zip_iterator.hpp>
//#include <boost/iterator/counting_iterator.hpp>

#include "AbstractModelSpecifics.h"
#include "WorkerPool.h"
#include <memory>
#include "Iterators.h"
#include "ParallelLoops.h"

#define Fraction std::complex


namespace bsccs {

namespace logistic {
// task(i, thread) for i < count, on the pool when there is one (else on this thread, in order). The logistic
// second-order kernels use it only for loops whose results do not depend on the threads: elementwise loops (each
// output written by one task) and the terms of a sum that the calling thread then adds in the serial order
template <typename Task>
inline void runTasks(WorkerPool* pool, size_t count, Task task) {
	if (pool) {
		pool->run(count, task);
	} else {
		for (size_t i = 0; i < count; ++i) task(i, 0);
	}
}
constexpr size_t rowBlock = 8192;   // rows per task
constexpr size_t columnBlock = 16;  // columns per task
constexpr size_t termWindow = size_t(1) << 19; // an ordered reduction keeps at most this many rows' terms at once
} // namespace logistic


template <typename RealType>
class Storage {
public:
    typedef typename CompressedDataMatrix<RealType>::RealVector RealVector;

    Storage(const RealVector& y, const RealVector& offs) : hY(y), hOffs(offs) { }

    // Independent rows whose denominator is 1 + exp(xBeta) (logistic regression); only
    // LogisticRegression sets this, so the specialized kernels leave all other models untouched
    const static bool hasLogisticRows = false;

    // Least squares: offsExpXBeta holds the weighted residual instead, so that a gradient reads one array
    const static bool storesResidual = false;

protected:
    const RealVector& hY;
    const RealVector& hOffs;

    RealVector hXBeta;
    RealVector offsExpXBeta;
    RealVector denomPid;
    RealVector denomPid2;
    RealVector numerPid;
    RealVector numerPid2;
    RealVector numerPid3;
    RealVector numerPid4;

    RealVector hNWeight;
    RealVector hKWeight;
    RealVector hYWeight; // ESK: Added
};

namespace grouped {
// Rows of a grouped model with an entry in the columns F, by stratum, with those entries (GroupedSecondOrder.hpp)
struct Layout {
	bool prepared = false;
	std::vector<int> F;
	std::vector<int> rows;              // ordered by stratum, then row
	std::vector<size_t> rowStart;       // entries of rows[i]: [rowStart[i], rowStart[i + 1])
	std::vector<int> position;          // index into F
	std::vector<double> value;
	std::vector<int> segmentStratum;    // stratum of each run of rows
	std::vector<int> segmentStart;      // rows[segmentStart[g] .. segmentStart[g + 1])
};
} // namespace grouped

template <typename RealType> struct SelfControlledCaseSeries;
template <typename RealType> struct ConditionalPoissonRegression;
template <typename RealType> struct ConditionalLogisticRegression;
template <typename RealType> struct LogisticRegression;

template <class BaseModel, typename RealType>
class ModelSpecifics : public AbstractModelSpecifics, BaseModel {
public:

    typedef typename CompressedDataMatrix<RealType>::RealVector RealVector;

	ModelSpecifics(const ModelData<RealType>& input);

	virtual ~ModelSpecifics();

	void setThreads(int threads); // the logistic Hessian block's threads (LogisticSecondOrder.hpp)
	void setSecondOrderThreads(int threads) { ModelSpecifics::setThreads(threads); }

	void computeGradientAndHessian(int index, double *ogradient,
			double *ohessian,  bool useWeights);

	void computeThirdDerivative(int index, double *othird, bool useWeights);

	virtual void computeMMGradientAndHessian(
			std::vector<GradientHessian>& gh,
			const std::vector<bool>& fixBeta,
			bool useWeights);

	AbstractModelSpecifics* clone(ComputeDeviceArguments computeDevice) const;

	virtual const std::vector<double> getXBeta();

	virtual const std::vector<double> getXBetaSave();

	virtual void saveXBeta();

	virtual void zeroXBeta();

	virtual void axpyXBeta(const double beta, const int j);

	virtual void computeXBeta(double* beta, bool useWeights);

	// GPU

	virtual void turnOnSyncCV(int foldToCompute) {};

	virtual void turnOffSyncCV(void) {};

	virtual void turnOnStreamCV(int foldToCompute) {};

	virtual bool isGPU() {return false;};

	virtual bool isCUDA() {return false;};

	virtual double getPredictiveLogLikelihood(double* weights, int cvIndex) {return 0;};

	//virtual double getGradientObjective();

	virtual void setPidForAccumulation(const double* weights);

	virtual void getOriginalPid();

	virtual void deviceInitialization();

	void initialize(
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
	        const double* iY);
protected:

    const ModelData<RealType>& modelData;
    const CompressedDataMatrix<RealType>& hX;

    typedef bsccs::shared_ptr<CompressedDataMatrix<RealType>> CdmPtr;
    CdmPtr hXt;

    // Moved from AMS
    RealVector accDenomPid;
    RealVector accNumerPid;
    RealVector accNumerPid2;
    RealVector decNumerPid; // ESK: Needed for competing risks
    RealVector decNumerPid2; // ESK: Needed for competing risks


    // const RealVector& hY;
    // const RealVector& hOffs;
    // 	const std::vector<int>& hPid;
    using BaseModel::hY;
    using BaseModel::hOffs;
    using BaseModel::hXBeta;

 //   RealVector hXBeta; // TODO Delegate to ModelSpecifics
    RealVector hXBetaSave; // Delegate

    using BaseModel::offsExpXBeta;
    using BaseModel::denomPid;
    using BaseModel::denomPid2;
    using BaseModel::numerPid;
    using BaseModel::numerPid2;
    using BaseModel::numerPid3;
    using BaseModel::numerPid4;

    // RealVector offsExpXBeta;
    // RealVector denomPid;
    // RealVector numerPid;
    // RealVector numerPid2;

    RealVector hXjY;
    RealVector hXjX;
    RealType logLikelihoodFixedTerm;

    typedef bsccs::shared_ptr<CompressedDataColumn<RealType>> CDCPtr;
    typedef std::map<int, CDCPtr> HessianSparseMap;
    HessianSparseMap hessianSparseCrossTerms;

    // End of AMS move

	template <typename IteratorType>
	void axpy(RealType* y, const RealType alpha, const int index);

	void computeNumeratorForGradient(int index, bool useWeights);

	void computeFisherInformation(int indexOne, int indexTwo, double *oinfo, bool useWeights);

	void makeDirty();

	void computeSchoenfeldResiduals(int indexOne,
                                 std::vector<double>* residuals, std::vector<double>* times,
                                 std::vector<int>* strata,
                                 double* covariate, double* score,
                                 // double* residuals, double* numerators, double* denominators,
                                 bool useWeights);

	bool scoreContributions(int index, std::vector<double>& u);

	void updateXBeta(double delta, int index, bool useWeights);

	void computeRemainingStatistics(bool useWeights);

	void resumStratumDenominators();
	double denomMove = 0.0;                 // log-scale movement since the last exact summation
	std::vector<double> columnMaxAbsX;      // max |x| per column

	// hasLogisticRows: the gradient needs only offsExpXBeta, so updateXBeta() does not store
	// denomPid = 1 + offsExpXBeta; every reader of denomPid calls ensureDenominators() first
	bool denominatorsStale = false;

	// storesResidual: offsExpXBeta[k] = w_k (xBeta[k] - y[k]) in weighted fits, set by computeRemainingStatistics()
	// and kept by updateXBeta(); residualSum is its sum over rows (w_k = 1 without weights), kept the same way.
	// Both leave out a pending intercept shift (see flushIntercept()); hXjW[j] = sum_k w_k x_kj
	bool residualKnown = false;
	bool residualWeighted = false;
	double residualSum = 0.0;
	bool residualSumKnown = false;
	bool residualSumWeighted = false;
	RealVector hXjW;

	void ensureDenominators() {
		if (BaseModel::hasLogisticRows && denominatorsStale) {
			for (size_t k = 0; k < K; ++k) {
				denomPid[k] = static_cast<RealType>(1) + offsExpXBeta[k];
			}
			denominatorsStale = false;
		}
	}

	// p as the lr gradient reads it from e = offsExpXBeta (1 for e = inf or NaN)
	static double readP(RealType e) {
		return (e <= std::numeric_limits<RealType>::max()) ?
			static_cast<double>(e / (static_cast<RealType>(1) + e)) : 1.0;
	}
	// hasLogisticRows, while driftTracking: bounds on the moves of p = e / (1 + e), as the gradient reads
	// it, since the epoch began, for getGradientDrift(): the increases and the decreases of p summed over
	// all updates, and the sums over updates of the largest increase and decrease of one row. A gradient
	// sums p over the column's training rows, so it cannot have moved by more. A new epoch begins whenever
	// e, the weights or the rows that the gradient sums change otherwise. Every total is rounded outward at
	// each addition (accumulate()).
	bool driftTracking = false;
	double driftUp = 0.0;
	double driftDown = 0.0;
	double driftMaxUp = 0.0;
	double driftMaxDown = 0.0;
	long driftUpdates = 0; // updates added in this epoch
	long driftEpoch = 0;
	bool binaryWeights = true; // every weight is 0 or 1
	// total + increment, rounded outward: the sum rounds to nearest (within eps / 2), and the factor then
	// exceeds that; a total that is an upper bound stays one, without a libm call
	static void accumulate(double& total, double increment) {
		total = (total + increment) * (1.0 + 2.0 * std::numeric_limits<double>::epsilon());
	}
	// Column-side bounds: per bucket s, the drift (by direction) of the updates of columns in buckets <= s,
	// and the growth (by the direction of the move) of the updates of columns in buckets above s, which a
	// certified column in bucket s charges from its own side (see CyclicCoordinateDescent::certifiedZero())
	double sidedLowUp[GradientDrift::buckets] = {};
	double sidedLowDown[GradientDrift::buckets] = {};
	double sidedHighUp[GradientDrift::buckets] = {};
	double sidedHighDown[GradientDrift::buckets] = {};
	// an update of a column in bucket `bucket` (0: unknown) with drift up / down and growth G in the
	// direction of its move
	void recordSidedDrift(int bucket, double up, double down, double growthUp, double growthDown) {
		for (int b = 0; b < GradientDrift::buckets; ++b) {
			if (b >= bucket) {
				accumulate(sidedLowUp[b], up);
				accumulate(sidedLowDown[b], down);
			} else {
				accumulate(sidedHighUp[b], growthUp);
				accumulate(sidedHighDown[b], growthDown);
			}
		}
	}
	void restartDrift() {
		std::fill(std::begin(sidedLowUp), std::end(sidedLowUp), 0.0);
		std::fill(std::begin(sidedLowDown), std::end(sidedLowDown), 0.0);
		std::fill(std::begin(sidedHighUp), std::end(sidedHighUp), 0.0);
		std::fill(std::begin(sidedHighDown), std::end(sidedHighDown), 0.0);
		driftUp = driftDown = driftMaxUp = driftMaxDown = 0.0;
		driftUpdates = 0;
		++driftEpoch;
		++expVersion;
	}
	// The Hessian sum p (1 - p), and the largest p (1 - p), over the rows that the gradient of column
	// lastHessianIndex read, while e is unchanged since (expVersion): they bound the drift of an update of
	// that column without work per row (see updateXBetaImpl())
	long expVersion = 0;
	long lastHessianVersion = -1;
	int lastHessianIndex = -1;
	double lastHessian = 0.0;
	double lastLargestW = 0.25;
	double lastHessianEntries = 0.0;
public:
	GradientDrift getGradientDrift() const {
		GradientDrift drift;
		drift.up = driftUp;
		drift.down = driftDown;
		drift.maxUp = driftMaxUp;
		drift.maxDown = driftMaxDown;
		drift.updates = driftUpdates;
		drift.epoch = driftEpoch;
		drift.lowUp = sidedLowUp;
		drift.lowDown = sidedLowDown;
		drift.highUp = sidedHighUp;
		drift.highDown = sidedHighDown;
		drift.valid = BaseModel::hasLogisticRows && !legacy && std::is_same<RealType, double>::value &&
			binaryWeights && driftTracking;
		return drift;
	}
	// e before and after, of the rows of an update whose e is recomputed from xBeta (measured after it)
	std::vector<std::pair<RealType, RealType>> recomputedE;
	// max |x| of a column with values, for the drift bound of its updates; computed once
	std::vector<double> maxAbsValue;
	double columnMaxAbsValue(int index) {
		if (maxAbsValue.size() != J) {
			maxAbsValue.assign(J, -1.0);
		}
		if (maxAbsValue[index] < 0.0) {
			double m = 0.0;
			const RealType* x = hX.getDataVector(index);
			const size_t n = hX.getNumberOfNonZeroEntries(index);
			for (size_t q = 0; q < n; ++q) {
				m = std::max(m, std::abs(static_cast<double>(x[q])));
			}
			maxAbsValue[index] = m;
		}
		return maxAbsValue[index];
	}
	void setDriftTracking(bool on) {
		if (on && !driftTracking) {
			restartDrift();
		}
		driftTracking = on;
	}
	double getCertifiableRows(int index) { // an indicator column: its entries
		return (hX.getFormatType(index) == INDICATOR) ? static_cast<double>(hX.getNumberOfEntries(index)) : 0.0;
	}
protected:

	// hasLogisticRows cross-validation fold fits whose weights are all 0 or 1: the gradient sums the
	// weight-1 rows without reading weights
	void setHeldOutRowsUnused(bool unused) { heldOutRowsUnused = unused; }
	bool heldOutRowsUnused = false;   // requested by the cross-validation driver
	bool trainingRowsOnly = false;    // set by setWeights(): skip the rows with trainingRow[k] == 0
	std::vector<uint8_t> trainingRow; // 1 for weight-1 rows, 0 for weight-0 rows

	// Cross-validation repetition: the rows of every column stable-partitioned by segment (see
	// makeFoldPartition()), so that a fold fit reads its training entries as two contiguous ranges
	struct LogisticFoldPartition : public AbstractFoldPartition {
		const void* data = nullptr;      // the CompressedDataMatrix it indexes
		int folds = 0;
		std::vector<int> segmentOfRow;   // K
		std::vector<int> rowOrder;       // K rows by (segment, row): the entries of DENSE and INTERCEPT columns
		std::vector<int> rowSegments;    // folds + 3 offsets into rowOrder
		std::vector<int> segments;       // J * (folds + 3) offsets of the segments within each column
		std::vector<size_t> rowsStart;   // J: first entry of an INDICATOR or SPARSE column in rows
		std::vector<int> rows;           // rows of INDICATOR and SPARSE entries, by column, then segment, then row
		std::vector<size_t> valuesStart; // J: first entry of a SPARSE column in values
		RealVector values;               // values of SPARSE entries, in the order of rows
		std::vector<size_t> codesStart;  // J: first entry of a SPARSE column with value codes in codes
		std::vector<uint16_t> codes;     // their value codes, in the order of rows
	};
	std::shared_ptr<const LogisticFoldPartition> activePartition; // in use by this fold fit
	int partitionFold = -1;

	FoldPartitionPtr makeFoldPartition(const std::vector<int>& segmentOfRow, int folds) const;

	void setFoldPartition(FoldPartitionPtr partition, int fold);

	// Training entries of column index in the active partition: [range[0], range[1]) and
	// [range[2], range[3]) of rows; values and codes by entry for sparse, by row for dense columns
	struct TrainingEntries {
		const int* rows;
		const RealType* values;
		const uint16_t* codes;
		int range[4];
	};

	template <class IteratorType>
	TrainingEntries getTrainingEntries(int index) const;

	template <class IteratorType>
	RealType computeXjYOverTrainingEntries(int index) const;

	void computeAccumlatedNumerator(bool useWeights);

	void computeAccumlatedDenominator(bool useWeights);

	template <class IteratorType>
    void computeBackwardAccumlatedNumerator(IteratorType it, bool useWeights); //ESK: For competing risks data (not in use)

    void computeBackwardAccumlatedDenominator(bool useWeights); // ESK: For competing risks data (not in use; merged into computeAccumlatedDenominator)

    void computeFixedTermsInLogLikelihood(bool useCrossValidation);

	void computeFixedTermsInGradientAndHessian(bool useCrossValidation);

	double getLogLikelihood(bool useCrossValidation);

	double getPredictiveLogLikelihood(double* weights);

	double getGradientObjective(bool useCrossValidation);

	void getPredictiveEstimates(double* y, double* weights);

	bool allocateXjY(void);

	bool allocateXjX(void);

	bool allocateNtoKIndices(void);

	bool sortPid(void);

	//void setWeights(double* inWeights, bool useCrossValidation);
	void setWeights(double* inWeights, double *cenWeights, bool useCrossValidation);

	void setWeights(double* inWeights, bool useCrossValidation, int index) {};

	void doSortPid(bool useCrossValidation);

	template <typename AnyRealType>
	void setPidForAccumulationImpl(const AnyRealType* weights);

	void setupSparseIndices(const int max);

	// Entries of a sparse or indicator column split into runs that fall in one stratum
	struct StratumSegments {
		std::vector<int> offsets; // first entry of each run, then the number of entries
		std::vector<int> strata;  // stratum of each run
	};
	std::vector<StratumSegments> stratumSegments; // by column, for grouped models

	void setupStratumSegments();

	// Sparse columns with few distinct values: the value of each entry as an index into a table
	struct ValueCodes {
		RealVector values;            // distinct values
		std::vector<uint16_t> codes;  // index of the value of each entry; empty if not worthwhile
	};
	std::vector<ValueCodes> valueCodes; // by column, for grouped models and logistic regression
	RealVector expFactors; // exp(delta * value) for each distinct value of the updated column
	RealVector expBuffer;  // logistic regression: xBeta, then exp(xBeta), of the updated sparse column
	// Lazy intercept (logistic regression, fitter = "super"): exp(xBeta) of every row is pendingFactor times
	// offsExpXBeta, and xBeta is hXBeta plus pendingShift, until flushIntercept(). Gradients read
	// p = (B e) / (1 + B e); flushIntercept() stores e * B, the same product, so the p that gradients read
	// is unchanged by it except in rows whose e is not a normal number (recomputed: a new drift epoch)
	bool lazyIntercept = false;
	RealType pendingFactor = static_cast<RealType>(1);
	RealType pendingShift = static_cast<RealType>(0);
public:
	bool setLazyIntercept(bool on) {
		flushIntercept();
		lazyIntercept = on && (BaseModel::hasLogisticRows || BaseModel::storesResidual) && !legacy;
		return lazyIntercept;
	}
	void flushIntercept() {
		if (pendingFactor == static_cast<RealType>(1) && pendingShift == static_cast<RealType>(0)) {
			return;
		}
		if (BaseModel::storesResidual) { // least squares: every residual moves by the shift
			double sum = 0.0;
			for (size_t k = 0; k < K; ++k) {
				hXBeta[k] += pendingShift;
				const RealType w = residualSumWeighted ? hNWeight[k] : static_cast<RealType>(1);
				if (residualKnown) {
					offsExpXBeta[k] += w * pendingShift;
				}
				sum += w * (hXBeta[k] - hY[k]);
			}
			residualSum = sum;
			pendingShift = static_cast<RealType>(0);
			return;
		}
		const RealType minEntry = std::numeric_limits<RealType>::min();
		const RealType maxEntry = std::numeric_limits<RealType>::max();
		bool recomputed = false;
		for (size_t k = 0; k < K; ++k) {
			hXBeta[k] += pendingShift;
			const RealType oldEntry = offsExpXBeta[k];
			if (oldEntry >= minEntry && oldEntry <= maxEntry) {
				offsExpXBeta[k] = oldEntry * pendingFactor;
			} else {
				const size_t row = flushRow(k);
				offsExpXBeta[k] = BaseModel::getOffsExpXBeta(hOffs.data(), hXBeta[k], hY[row], row);
				recomputed = true;
			}
		}
		pendingFactor = static_cast<RealType>(1);
		pendingShift = static_cast<RealType>(0);
		denominatorsStale = true;
		if (recomputed) {
			restartDrift();
		}
	}
protected:
	size_t flushRow(size_t k) const { return k; } // the row at position k of the per-row state

	void setupValueCodes();

	bool initializeAccumulationVectors(void);

	bool hasResetableAccumulators(void);

	void printTiming(void);

	using Storage<RealType>::hNWeight;
	using Storage<RealType>::hKWeight;
	using Storage<RealType>::hYWeight; // ESK: Added
	std::vector<double> hYWeightDouble;
	std::vector<int> hNtoK;

	RealVector norm;

//	 std::vector<RealType> hNWeight;
//	 std::vector<RealType> hKWeight;

	void computeXjY(bool useCrossValidation);

	void computeXjX(bool useCrossValidation);

	void computeNtoKIndices(bool useCrossValidation);

	template <class OutType, class InType>
	void incrementByGroup(OutType* values, int* groups, int k, InType inc) {
		values[BaseModel::getGroup(groups, k)] += inc; // TODO delegate to BaseModel (different in tied-models)
	}

	RealType observationCount(RealType yi) {
		return BaseModel::observationCount(yi);
	}


	std::vector<double> getGradientObjectives(void) {
		std::vector<double> result;
		return result;
	}


#ifdef CYCLOPS_DEBUG_TIMING
	//	std::vector<double> duration;
	std::map<std::string,long long> duration;
#endif

private:

    template <class Weights>
    void computeRemainingStatisticsImpl();

	template <class IteratorType>
	void computeXBetaImpl(double *beta);

	template <class IteratorType, class Weights>
	void computeGradientAndHessianImpl(
			int index,
			double *gradient,
			double *hessian, Weights w);

	template <class IteratorType, class Weights>
	void computeThirdDerivativeImpl(
	        int index,
	        double *third, Weights w);

	template <class IteratorType, class Weights>
	void computeMMGradientAndHessianImpl(
			int index, double *ogradient,
            double *ohessian, Weights w);

	template <class IteratorType, class Weights>
	void incrementNumeratorForGradientImpl(int index);

	template <class IteratorType, class Weights>
	void updateXBetaImpl(RealType delta, int index);

	template <typename IteratorTypeOne, class Weights>
	void dispatchFisherInformation(int indexOne, int indexTwo, double *oinfo, Weights w);

	template <class IteratorTypeOne, class IteratorTypeTwo, class Weights>
	void computeFisherInformationImpl(int indexOne, int indexTwo, double *oinfo, Weights w);

	void computeRiskSetFisherInformation(int indexOne, int indexTwo, double *oinfo);

	template <class IteratorType, class Weights>
	void getSchoenfeldResidualsImpl(int index,
                                 std::vector<double>* residuals,
                                 std::vector<double>* times,
                                 std::vector<int>* strata,
                                 double* covariate,
                                 double* score,
                                 Weights w);

	template<class IteratorType>
	SparseIterator<RealType> getSubjectSpecificHessianIterator(int index);

	void initializeMmXt();

	void initializeMM(
	    MmBoundType boundType,
		const std::vector<bool>& fixBeta
	);

	void computeNorms(void);

	template <class InteratorType>
	void incrementNormsImpl(int index);

	struct WeightedOperation {
		const static bool isWeighted = true;
	} weighted;

	struct UnweightedOperation {
		const static bool isWeighted = false;
	} unweighted;

	ParallelInfo info;

public:
	// Second-order API for the grouped models cpr, sccs and clr in double precision (GroupedSecondOrder.hpp)
	bool supportsSecondOrder() const { return groupedSecondOrder || logisticSecondOrder; }
	bool secondOrderPrepare(const std::vector<int>& F);
	bool fullGradient(const std::vector<int>& F, std::vector<double>& g);
	bool hessianBlock(const std::vector<int>& F, std::vector<double>& H);
	bool hessianVector(const std::vector<int>& F, const std::vector<double>& v, std::vector<double>& Hv);
	bool setDirection(const std::vector<int>& F, const std::vector<double>& d);
	double trialLogLikelihood(double t);
	bool commitStep(double t);
	double directionMaxAbs() const;
	double newtonCostRatio(const std::vector<int>& F);
	bool hessianDiagonal(const std::vector<int>& F, std::vector<double>& h);
	bool separationDirections(const std::vector<int>& columns, std::vector<int>& direction);
	double newtonCgCostRatio(const std::vector<int>& F, bool preconditioned);

private:
	static constexpr bool groupedSecondOrder = std::is_same<RealType, double>::value &&
		(std::is_same<BaseModel, SelfControlledCaseSeries<RealType>>::value ||
		 std::is_same<BaseModel, ConditionalPoissonRegression<RealType>>::value ||
		 std::is_same<BaseModel, ConditionalLogisticRegression<RealType>>::value);
	// and for logistic regression (LogisticSecondOrder.hpp)
	static constexpr bool logisticSecondOrder = std::is_same<RealType, double>::value &&
		std::is_same<BaseModel, LogisticRegression<RealType>>::value;
	bool lrReady() const;
	bool lrFullGradient(const std::vector<int>& F, std::vector<double>& g);
	bool lrHessianBlock(const std::vector<int>& F, std::vector<double>& H);
	bool dualObjective(const std::vector<int>& F, const std::vector<double>& lambda, const std::vector<double>& lowerBound,
	                   const std::vector<double>& beta, int intercept, double* dual);
	// threads of the logistic Hessian block (setThreads(); cross-validation folds get the threads beyond their number);
	// see lrHessianBlock()
	std::unique_ptr<WorkerPool> lrPool;
	bool lrHessianVector(const std::vector<int>& F, const std::vector<double>& v, std::vector<double>& Hv);
	bool lrHessianDiagonal(const std::vector<int>& F, std::vector<double>& h);
	bool lrSetDirection(const std::vector<int>& F, const std::vector<double>& d);
	double lrTrialLogLikelihood(double t);
	bool lrCommitStep(double t);
	double lrDirectionMaxAbs() const;
	double lrNewtonCostRatio(const std::vector<int>& F, bool conjugateGradient, bool preconditioned);
	std::vector<double> lrDirection;   // X_F d by row
	std::vector<double> lrTerm;        // trial log-likelihood terms of a window of rows (with threads)
	std::vector<uint8_t> lrUse;
	double lrColumnDot(int j, const std::vector<double>& a, bool squared) const;
	void lrColumnAxpy(int j, double a, std::vector<double>& y) const;
	void lrRowWeights(bool curvature, std::vector<double>& a) const;
	bool groupedReady() const;
	void prepareGroupedStrata();
	double stratumHazard(size_t s) const;
	void groupedProductXv(const std::vector<double>& v, std::vector<double>& z) const;
	grouped::Layout gsLayout[2];       // the current F first, the previous one second
	std::vector<int> gsColumns;        // the columns F of the kernels: a view of gsLayout[0]
	std::vector<int> gsMap;            // gsLayout[0]'s positions -> positions in gsColumns (-1 when absent)
	std::vector<int> gsColumnIndex;    // scratch: column -> position (-1 otherwise)
	std::vector<int> gsRowIndex;       // scratch: row -> index into a layout's rows (-1 otherwise)
	std::vector<char> gsMoving;        // scratch: rows a direction moves
	std::vector<int> gsStratumSize;    // rows of each stratum
	bool gsSortedStrata = true;        // rows are stored by stratum
	std::vector<double> gsDirection;   // X_F d over the current layout's rows
	bool gsHasDirection = false;
	std::vector<double> gsRest;        // per stratum: u summed over the rows the direction does not move
	double gsNumerator = 0.0;          // sum_k w_k y_k eta_k
	double gsSlope = 0.0;              // sum_k w_k y_k z_k
	double gsConstant = 0.0;           // sum of n_s log D_s over strata the direction does not reach
	std::vector<double> gsTrialExp;    // exp(t z) of the moving rows at the last trial
	double gsTrialT = std::numeric_limits<double>::quiet_NaN();
};

template <typename RealType>
class CompareSurvivalTuples {
	bool useCrossValidation;
	std::vector<RealType>& weight;
	const std::vector<RealType>& z;
public:
	CompareSurvivalTuples(bool _ucv,
			std::vector<RealType>& _weight,
			const std::vector<RealType>& _z)
		: useCrossValidation(_ucv), weight(_weight), z(_z) {
		// Do nothing
	}
	bool operator()(size_t i, size_t j) { // return true if element[i] is before element[j]
		if (useCrossValidation) {
			if (weight[i] > weight[j]) { 			// weight[i] = 1, weight[j] = 0
				return true; // weighted first
			} else if (weight[i] < weight[j]) {		// weight[i] = 0, weight[j] = 1
				return false;
			}
		}
		return z[i] > z[j]; // TODO Throw error if non-unique y
	}
};

struct GroupedData {
public:
	const static bool hasStrataCrossTerms = true;

	// Stratum contributes n_s * log(denominator), so Fisher information scales with n_s
	const static bool fisherInformationScalesWithEvents = true;

	const static bool hasNtoKIndices = true;

	const static bool exactTies = false;

	int getGroup(const int* groups, int k) {
		return groups[k];
	}

	const static bool hasIndependentRows = false;
};

struct GroupedWithTiesData : GroupedData {
public:
	const static bool exactTies = true;

	const static bool fisherInformationScalesWithEvents = false;
};

struct OrderedData {
public:
	const static bool hasStrataCrossTerms = true;

	const static bool fisherInformationScalesWithEvents = false;

	const static bool hasNtoKIndices = false;

	const static bool exactTies = false;

	int getGroup(const int* groups, int k) {
		return groups[k];
	}

	const static bool hasResetableAccumulators = true;

	const static bool hasIndependentRows = false;
};

struct OrderedWithTiesData {
public:
	const static bool hasStrataCrossTerms = true;

	const static bool fisherInformationScalesWithEvents = false;

	const static bool hasNtoKIndices = false;

	const static bool exactTies = false;

	int getGroup(const int* groups, int k) {
		return groups[k];
	}

	const static bool hasResetableAccumulators = false;

	const static bool hasIndependentRows = false;
};

struct IndependentData {
public:
	const static bool hasStrataCrossTerms = false;

	const static bool fisherInformationScalesWithEvents = false;

	const static bool hasNtoKIndices = false;

	const static bool exactTies = false;

	int getGroup(const int* groups, int k) {
		return k;
	}

	const static bool hasIndependentRows = true;
};

struct FixedPid {
	const static bool sortPid = false;

	const static bool cumulativeGradientAndHessian = false;

	const static bool hasResetableAccumulators = false;
};

struct SortedPid {
	const static bool sortPid = true;

	const static bool cumulativeGradientAndHessian = true;
};

struct NoFixedLikelihoodTerms {
	const static bool likelihoodHasFixedTerms = false;

    template <typename RealType>
	RealType logLikeFixedTermsContrib(RealType yi, RealType offseti, RealType logoffseti) {
   	throw std::logic_error("Not model-specific");
		return static_cast<RealType>(0);
	}
};

struct GLMProjection {
public:
	const static bool precomputeGradient = true; // XjY

	const static bool likelihoodHasDenominator = true;

	const static bool hasTwoNumeratorTerms = true;

	const static bool efron = false;

	const static bool exactCLR = false;

    const static bool isTwoWayScan = false; // ESK: Added

	const static bool isSurvivalModel = false; //ESK: Added

	const static bool isScanByKey = false;

    template <class XType, typename RealType>
	RealType gradientNumeratorContrib(XType x, RealType predictor, RealType xBeta, RealType y) { // TODO Make static again?
//		using namespace indicator_sugar;
		return predictor * x;
	}

	template <typename RealType>
	RealType logLikeNumeratorContrib(int yi, RealType xBetai) {
        return yi * xBetai;
	}

	template <class XType, typename RealType>
	static RealType gradientNumerator2Contrib(XType x, RealType predictor) {
		return predictor * x * x;
	}

};

//ESK: Create new structure for survival data (added isSurvivalModel & new logLikeNumeratorContrib)
struct SurvivalProjection {
public:
    const static bool precomputeGradient = true; // XjY

    const static bool likelihoodHasDenominator = true;

    const static bool hasTwoNumeratorTerms = true;

    const static bool exactCLR = false;

    const static bool isSurvivalModel = true; // ESK: Added

    template <class XType, typename RealType>
    RealType gradientNumeratorContrib(XType x, RealType predictor, RealType xBeta, RealType y) {
//		using namespace indicator_sugar;
        return predictor * x;
    }

    template <typename RealType>
    RealType logLikeNumeratorContrib(int yi, RealType xBetai) {
        return yi != 1 ? 0 : xBetai;
    }

    template <class XType, typename RealType>
    RealType gradientNumerator2Contrib(XType x, RealType predictor) {
        return predictor * x * x;
    }
};


template <typename RealType>
struct Survival {
public:
	template <class IteratorType, class Weights>
	void incrementFisherInformation(
			const IteratorType& it,
			Weights false_signature,
			RealType* information,
			RealType predictor,
			RealType numer, RealType numer2, RealType denom,
			RealType weight,
			RealType x, RealType xBeta, RealType y) {
		*information += weight * predictor / denom * it.value();
    }

	template <class IteratorType, class Weights>
	inline void incrementMMGradientAndHessian(
	        RealType& gradient, RealType& hessian,
	        RealType expXBeta, RealType denominator,
	        RealType weight, RealType x, RealType xBeta,
	        RealType y, RealType norm) {

	    if (IteratorType::isIndicator) {
	        gradient += weight * expXBeta / denominator;
	        hessian += weight * expXBeta / denominator;
	        //hessian += weight * expXBeta / denominator * norm;
	    } else {
	        gradient += weight * expXBeta * x / denominator;
	        hessian += weight * expXBeta * x * x / denominator;
	        //hessian += weight * expXBeta * x * x / denominator * norm;
	    }

	    // throw new std::logic_error("Not model-specific");
	}

	template <class IteratorType, class Weights>
	inline void incrementThirdDerivative(
	        const IteratorType& it,
	        Weights false_signature,
	        RealType* third,
	        RealType numer, RealType numer2, RealType denom,
	        RealType nEvents,
	        RealType x, RealType xBeta, RealType y) {

	    throw std::logic_error("3rd derivatives are not yet implemented");
	}
};

template <typename RealType>
struct Logistic {
public:
	template <class IteratorType, class Weights>
	void incrementFisherInformation(
			const IteratorType& it,
			Weights false_signature,
			RealType* information,
			RealType predictor,
			RealType numer, RealType numer2, RealType denom,
			RealType weight,
			RealType x, RealType xBeta, RealType y) {
		const RealType g = predictor / denom;
		*information += weight *
				 (predictor / denom - g * g)
//
//				predictor / (denom * denom)
				 * it.value();
	}

	template <class IteratorType, class Weights> // TODO Code duplication with LR
	static void incrementGradientAndHessian(
			const IteratorType& it,
			Weights w,
			RealType* gradient, RealType* hessian,
			RealType numer, RealType numer2, RealType denom,
			RealType weight,
			RealType x, RealType xBeta, RealType y) {

	    const RealType g = numer / denom;
	    if (Weights::isWeighted) {
	        *gradient += weight * g;
	    } else {
	        *gradient += g;
	    }
	    if (IteratorType::isIndicator) {
	        if (Weights::isWeighted) {
	            *hessian += weight * g * (static_cast<RealType>(1.0) - g);
	        } else {
	            *hessian += g * (static_cast<RealType>(1.0) - g);
	        }
	    } else {
	        if (Weights::isWeighted) {
	            *hessian += weight * (numer2 / denom - g * g); // Bounded by x_j^2
	        } else {
	            *hessian += (numer2 / denom - g * g); // Bounded by x_j^2
	        }
	    }
	}

	template <class IteratorType, class Weights>
	inline void incrementMMGradientAndHessian(
	        RealType& gradient, RealType& hessian,
	        RealType expXBeta, RealType denominator,
	        RealType weight, RealType x, RealType xBeta,
	        RealType y, RealType norm) {

	    if (IteratorType::isIndicator) {
	        gradient += weight * expXBeta / denominator;
	        hessian += weight * expXBeta / denominator; // * norm;
	    } else {
	        gradient += weight * expXBeta * x / denominator;
	        hessian += weight * expXBeta * x * x / denominator; // * norm;
	    }
	}

	template <class IteratorType, class Weights>
	inline void incrementThirdDerivative(
	        const IteratorType& it,
	        Weights false_signature,
	        RealType* third,
	        RealType numer, RealType numer2, RealType denom,
	        RealType nEvents,
	        RealType x, RealType xBeta, RealType y) {

	    throw std::logic_error("3rd derivatives are not yet implemented");
	}

	template <class IteratorType, class WeightOperationType>
	static inline Fraction<RealType> incrementGradientAndHessian(const Fraction<RealType>& lhs,
	    RealType numerator, RealType numerator2, RealType denominator, RealType weight,
	    RealType xBeta, RealType y) {

    	const RealType g = numerator / denominator;

        const RealType gradient =
            (WeightOperationType::isWeighted) ? weight * g : g;

        const RealType hessian =
            (IteratorType::isIndicator) ?
                (WeightOperationType::isWeighted) ?
                    weight * g * (static_cast<RealType>(1.0) - g) :
                    g * (static_cast<RealType>(1.0) - g)
                :
                (WeightOperationType::isWeighted) ?
                    weight * (numerator2 / denominator - g * g) :
                    (numerator2 / denominator - g * g);

        return { lhs.real() + gradient, lhs.imag() + hessian };
    }
};

template <typename RealType>
struct SelfControlledCaseSeries : public Storage<RealType>, GroupedData, GLMProjection, FixedPid, Survival<RealType> {
public:
    typedef typename Storage<RealType>::RealVector RealVector;
    SelfControlledCaseSeries(const RealVector& y, const RealVector& offs)
        : Storage<RealType>(y, offs) { }

	const static bool precomputeHessian = false; // XjX

	const static bool likelihoodHasFixedTerms = true;

	RealType logLikeFixedTermsContrib(RealType yi, RealType offseti, RealType logoffseti) {
		return yi * std::log(offseti);
	}

	static RealType getDenomNullValue () { return static_cast<RealType>(0); }

	RealType observationCount(RealType yi) {
		return static_cast<RealType>(yi);
	}

	template <class IteratorType, class Weights>
	static void incrementGradientAndHessian(
			const IteratorType& it,
			Weights false_signature,
			RealType* gradient, RealType* hessian,
			RealType numer, RealType numer2, RealType denom,
			RealType nEvents,
			RealType x, RealType xBeta, RealType y) {

		const RealType t = numer / denom;
		const RealType g = nEvents * t; // Always use weights (number of events)
		*gradient += g;
		if (IteratorType::isIndicator) {
			*hessian += g * (static_cast<RealType>(1.0) - t);
		} else {
			*hessian += nEvents * (numer2 / denom - t * t); // Bounded by x_j^2
		}
	}

	template <class IteratorType, class Weights>
	inline void incrementMMGradientAndHessian(
	        RealType& gradient, RealType& hessian,
	        RealType expXBeta, RealType denominator,
	        RealType weight, RealType x, RealType xBeta,
	        RealType y, RealType norm) {

		if (IteratorType::isIndicator) {
			gradient += weight * expXBeta / denominator;
			hessian += weight * expXBeta / denominator; // * norm;
		} else {
			gradient += weight * expXBeta * x / denominator;
			hessian += weight * expXBeta * x * x / denominator; // * norm;
		}
	}

	template <class IteratorType, class WeightOperationType>
	static inline Fraction<RealType> incrementGradientAndHessian(const Fraction<RealType>& lhs,
	    RealType numerator, RealType numerator2, RealType denominator, RealType weight,
	    RealType xBeta, RealType y) {

        // Same as CLR and CPR, TODO Remove code-duplication

    	const RealType g = numerator / denominator;
    	const RealType gradient = weight * g; // Always use weights (number of events)

        const RealType hessian =
            (IteratorType::isIndicator) ?
                gradient * (static_cast<RealType>(1.0) - g) :
                weight * (numerator2 / denominator - g * g);

        return { lhs.real() + gradient, lhs.imag() + hessian };
    }

	RealType getOffsExpXBeta(const RealType offs, const RealType xBeta) {
        return offs * std::exp(xBeta);
    }

	RealType getOffsExpXBeta(const RealType* offs, RealType xBeta, RealType y, int k) {
		return offs[k] * std::exp(xBeta);
	}

	RealType logLikeDenominatorContrib(RealType ni, RealType denom) {
		return ni * std::log(denom);
	}

	RealType logPredLikeContrib(RealType y, RealType weight, RealType xBeta, RealType denominator) {
	    return y * weight * (xBeta - std::log(denominator));
	}

	RealType logPredLikeContrib(RealType ji, RealType weighti, RealType xBetai, const RealType* denoms,
			const int* groups, int i) {
		return ji * weighti * (xBetai - std::log(denoms[getGroup(groups, i)]));
	}

	RealType predictEstimate(RealType xBeta){
		return xBeta;
	}

};

template <typename RealType>
struct ConditionalPoissonRegression : public Storage<RealType>, GroupedData, GLMProjection, FixedPid, Survival<RealType> {
public:
    typedef typename Storage<RealType>::RealVector RealVector;
    ConditionalPoissonRegression(const RealVector& y, const RealVector& offs)
        : Storage<RealType>(y, offs) { }

	const static bool precomputeHessian = false; // XjX

	const static bool likelihoodHasFixedTerms = true;

    RealType logLikeFixedTermsContrib(RealType yi, RealType offseti, RealType logoffseti) {
	    RealType logLikeFixedTerm = static_cast<RealType>(0);
		for(int i = 2; i <= (int)yi; i++)
			logLikeFixedTerm -= std::log(static_cast<RealType>(i));
		return logLikeFixedTerm;
	}

	static RealType getDenomNullValue () { return static_cast<RealType>(0); }

	RealType observationCount(RealType yi) {
		return static_cast<RealType>(yi);
	}

	template <class IteratorType, class Weights>
	static void incrementGradientAndHessian(
			const IteratorType& it,
			Weights false_signature,
			RealType* gradient, RealType* hessian,
			RealType numer, RealType numer2, RealType denom,
			RealType nEvents,
			RealType x, RealType xBeta, RealType y) { // TODO hacking x to provide numerPid

		const RealType t = numer / denom;
		const RealType g = nEvents * t; // Always use weights (number of events)
		*gradient += g;
		if (IteratorType::isIndicator) {
			*hessian += g * (static_cast<RealType>(1.0) - t);
		} else {
			*hessian += nEvents * (numer2 / denom - t * t); // Bounded by x_j^2
		}
	}

	template <class IteratorType, class Weights>
	inline void incrementThirdDerivative(
	        const IteratorType& it,
	        Weights false_signature,
	        RealType* third,
	        RealType numer, RealType numer2, RealType denom,
	        RealType nEvents,
	        RealType x, RealType xBeta, RealType y) {

	    throw std::logic_error("3rd derivatives are not yet implemented");
	}

	template <class IteratorType, class WeightOperationType>
	static inline Fraction<RealType> incrementGradientAndHessian(const Fraction<RealType>& lhs,
	    RealType numerator, RealType numerator2, RealType denominator, RealType weight,
	    RealType xBeta, RealType y) {

        // Same as CLR, TODO Remove code-duplication

    	const RealType t = numerator / denominator;
    	const RealType gradient = weight * t; // Always use weights (number of events)

        const RealType hessian =
            (IteratorType::isIndicator) ?
                gradient * (static_cast<RealType>(1.0) - t) :
                weight * (numerator2 / denominator - t * t);

        return { lhs.real() + gradient, lhs.imag() + hessian };
    }

	RealType getOffsExpXBeta(const RealType offs, const RealType xBeta) {
        return std::exp(xBeta);
    }

	RealType getOffsExpXBeta(const RealType* offs, RealType xBeta, RealType y, int k) {
		return std::exp(xBeta);
	}

	RealType logLikeDenominatorContrib(RealType ni, RealType denom) {
		return ni * std::log(denom);
	}

	RealType logPredLikeContrib(RealType y, RealType weight, RealType xBeta, RealType denominator) {
	    return y * weight * (xBeta - std::log(denominator));
	}

	RealType logPredLikeContrib(RealType ji, RealType weighti, RealType xBetai, const RealType* denoms,
			const int* groups, int i) {
		return ji * weighti * (xBetai - std::log(denoms[getGroup(groups, i)]));
	}

	RealType predictEstimate(RealType xBeta){
		return xBeta;
	}

};

template <typename RealType>
struct ConditionalLogisticRegression : public Storage<RealType>, GroupedData, GLMProjection, FixedPid, Survival<RealType> {
public:
    typedef typename Storage<RealType>::RealVector RealVector;
    ConditionalLogisticRegression(const RealVector& y, const RealVector& offs)
        : Storage<RealType>(y, offs) { }

	const static bool precomputeHessian = false; // XjX
	const static bool likelihoodHasFixedTerms = false;

	RealType logLikeFixedTermsContrib(RealType yi, RealType offseti, RealType logoffseti) {
        throw std::logic_error("Not model-specific");
		return static_cast<RealType>(0);
	}

	static RealType getDenomNullValue () { return static_cast<RealType>(0); }

	RealType observationCount(RealType yi) {
		return static_cast<RealType>(yi);
	}

	template <class IteratorType, class Weights>
	static void incrementGradientAndHessian(
			const IteratorType& it,
			Weights false_signature,
			RealType* gradient, RealType* hessian,
			RealType numer, RealType numer2, RealType denom,
			RealType nEvents,
			RealType x, RealType xBeta, RealType y) {

		const RealType t = numer / denom;
		const RealType g = nEvents * t; // Always use weights (number of events)
		*gradient += g;
		if (IteratorType::isIndicator) {
			*hessian += g * (static_cast<RealType>(1.0) - t);
		} else {
			*hessian += nEvents * (numer2 / denom - t * t); // Bounded by x_j^2
		}
	}

	template <class IteratorType, class WeightOerationType>
	static inline Fraction<RealType> incrementGradientAndHessian(const Fraction<RealType>& lhs,
	    RealType numerator, RealType numerator2, RealType denominator, RealType weight,
	    RealType xBeta, RealType y) {

    	const RealType g = numerator / denominator;
    	const RealType gradient = weight * g; // Always use weights (number of events)

        const RealType hessian =
            (IteratorType::isIndicator) ?
                gradient * (static_cast<RealType>(1.0) - g) :
                weight * (numerator2 / denominator - g * g);

        return { lhs.real() + gradient, lhs.imag() + hessian };
    }

	RealType getOffsExpXBeta(const RealType offs, const RealType xBeta) {
        return std::exp(xBeta);
	}

	RealType getOffsExpXBeta(const RealType* offs, RealType xBeta, RealType y, int k) {
		return std::exp(xBeta);
	}

	RealType logLikeDenominatorContrib(RealType ni, RealType denom) {
		return ni * std::log(denom);
	}

	RealType logPredLikeContrib(RealType y, RealType weight, RealType xBeta, RealType denominator) {
	    return y * weight * (xBeta - std::log(denominator));
	}

	RealType logPredLikeContrib(RealType ji, RealType weighti, RealType xBetai, const RealType* denoms,
			const int* groups, int i) {
		return ji * weighti * (xBetai - std::log(denoms[getGroup(groups, i)]));
	}

	RealType predictEstimate(RealType xBeta){
		return xBeta;
	}

};

template <typename RealType>
struct EfronConditionalLogisticRegression : public Storage<RealType>, GroupedData, GLMProjection, FixedPid, Survival<RealType> {
public:

	const static bool efron = true;

	const static bool fisherInformationScalesWithEvents = false;

    typedef typename Storage<RealType>::RealVector RealVector;
    EfronConditionalLogisticRegression(const RealVector& y, const RealVector& offs)
        : Storage<RealType>(y, offs) { }

	const static bool precomputeHessian = false; // XjX
	const static bool likelihoodHasFixedTerms = false;

	RealType logLikeFixedTermsContrib(RealType yi, RealType offseti, RealType logoffseti) {
        throw std::logic_error("Not model-specific");
		return static_cast<RealType>(0);
	}

	static RealType getDenomNullValue () { return static_cast<RealType>(0); }

	RealType observationCount(RealType yi) {
		return static_cast<RealType>(yi);
	}

	template <class IteratorType, class Weights>
	void incrementGradientAndHessian(
			const IteratorType& it,
			Weights false_signature,
			RealType* gradient, RealType* hessian,
			RealType numer, RealType numer2, RealType denom,
			RealType nEvents,
			RealType x, RealType xBeta, RealType y) { // TODO hacking x, xBeta, y

		const RealType numer3 = x;
		const RealType numer4 = xBeta;
		const RealType denom2 = y;

		for (int j = 0; j < nEvents; j++) {
			RealType n = numer - j / nEvents * numer3;
			RealType d = denom - j / nEvents * denom2;
			RealType t = n / d;
			*gradient += t;
			if (IteratorType::isIndicator) {
				*hessian += t * (static_cast<RealType>(1.0) - t);
			} else {
				*hessian += (numer2 - j / nEvents * numer4) / d - t * t;
			}
		}
	}

	template <class IteratorType, class WeightOerationType>
	inline Fraction<RealType> incrementGradientAndHessian(const Fraction<RealType>& lhs,
	    RealType numerator, RealType numerator2, RealType denominator, RealType weight,
	    RealType xBeta, RealType y) {

    	const RealType g = numerator / denominator;
    	const RealType gradient = weight * g; // Always use weights (number of events)

        const RealType hessian =
            (IteratorType::isIndicator) ?
                gradient * (static_cast<RealType>(1.0) - g) :
                weight * (numerator2 / denominator - g * g);

        return { lhs.real() + gradient, lhs.imag() + hessian };
    }

	RealType getOffsExpXBeta(const RealType offs, const RealType xBeta) {
        return std::exp(xBeta);
	}

	RealType getOffsExpXBeta(const RealType* offs, RealType xBeta, RealType y, int k) {
		return std::exp(xBeta);
	}

	RealType logLikeDenominatorContrib(RealType ni, RealType denom) {
		return ni * std::log(denom);
	}

	RealType logPredLikeContrib(RealType y, RealType weight, RealType xBeta, RealType denominator) {
	    return y * weight * (xBeta - std::log(denominator));
	}

	RealType logPredLikeContrib(RealType ji, RealType weighti, RealType xBetai, const RealType* denoms,
			const int* groups, int i) {
		return ji * weighti * (xBetai - std::log(denoms[getGroup(groups, i)]));
	}

	RealType predictEstimate(RealType xBeta){
		return xBeta;
	}

};

template <typename RealType>
struct TiedConditionalLogisticRegression : public Storage<RealType>, GroupedWithTiesData, GLMProjection, FixedPid, Survival<RealType> {
public:
    typedef typename Storage<RealType>::RealVector RealVector;
    TiedConditionalLogisticRegression(const RealVector& y, const RealVector& offs)
        : Storage<RealType>(y, offs) { }

	const static bool precomputeGradient = true; // XjY   // TODO Until tied calculations are only used for ties
	const static bool precomputeHessian = false; // XjX
	const static bool likelihoodHasFixedTerms = false;
	const static bool exactCLR = true;

	RealType logLikeFixedTermsContrib(RealType yi, RealType offseti, RealType logoffseti) {
        throw std::logic_error("Not model-specific");
		return static_cast<RealType>(0);
	}

	static RealType getDenomNullValue () { return static_cast<RealType>(0); }

	RealType observationCount(RealType yi) {
		return static_cast<RealType>(yi);
	}

	template <class IteratorType, class Weights>
	static void incrementGradientAndHessian(
			const IteratorType& it,
			Weights false_signature,
			RealType* gradient, RealType* hessian,
			RealType numer, RealType numer2, RealType denom,
			RealType nEvents,
			RealType x, RealType xBeta, RealType y) {

		const RealType t = numer / denom;
		const RealType g = nEvents * t; // Always use weights (number of events)
		*gradient += g;
		if (IteratorType::isIndicator) {
			*hessian += g * (static_cast<RealType>(1.0) - t);
		} else {
			*hessian += nEvents * (numer2 / denom - t * t); // Bounded by x_j^2
		}
	}

	template <class IteratorType, class WeightOperationType>
	static inline Fraction<RealType> incrementGradientAndHessian(const Fraction<RealType>& lhs,
	    RealType numerator, RealType numerator2, RealType denominator, RealType weight,
	    RealType xBeta, RealType y) {

//         throw new std::logic_error("tied clr model not yet support");

    	const RealType g = numerator / denominator;

        const RealType gradient = weight * g;

        const RealType hessian =
            (IteratorType::isIndicator) ?
            	gradient * (static_cast<RealType>(1.0) - g) :
                weight * (numerator2 / denominator - g * g);

        return { lhs.real() + gradient, lhs.imag() + hessian };
    }

	RealType getOffsExpXBeta(const RealType offs, const RealType xBeta) {
        return std::exp(xBeta);
    }

	RealType getOffsExpXBeta(const RealType* offs, RealType xBeta, RealType y, int k) {
		return std::exp(xBeta);
	}

	RealType logLikeDenominatorContrib(RealType ni, RealType denom) {
		return ni * std::log(denom);
	}

	RealType logPredLikeContrib(RealType y, RealType weight, RealType xBeta, RealType denominator) {
	    return y * weight * (xBeta - std::log(denominator));
	}

	RealType logPredLikeContrib(RealType ji, RealType weighti, RealType xBetai, const RealType* denoms,
			const int* groups, int i) {
		return ji * weighti * (xBetai - std::log(denoms[getGroup(groups, i)]));
	}

	RealType predictEstimate(RealType xBeta){
		return xBeta;
	}

};

template <typename RealType>
struct LogisticRegression : public Storage<RealType>, IndependentData, GLMProjection, Logistic<RealType>, FixedPid,
	NoFixedLikelihoodTerms {
public:
    typedef typename Storage<RealType>::RealVector RealVector;
    LogisticRegression(const RealVector& y, const RealVector& offs)
        : Storage<RealType>(y, offs) { }

	const static bool precomputeHessian = false;

	const static bool hasLogisticRows = true; // denomPid[k] == 1 + offsExpXBeta[k]

	static RealType getDenomNullValue () { return static_cast<RealType>(1); }

	RealType observationCount(RealType yi) {
		return static_cast<RealType>(1);
	}

	RealType setIndependentDenominator(RealType expXBeta) {
	    return static_cast<RealType>(1) + expXBeta;
	}

	RealType getOffsExpXBeta(const RealType offs, const RealType xBeta) {
        return std::exp(xBeta);
    }

	RealType getOffsExpXBeta(const RealType* offs, RealType xBeta, RealType y, int k) {
		return std::exp(xBeta);
	}

	RealType logLikeDenominatorContrib(RealType ni, RealType denom) {
	    return ni * std::log(denom);
	}

	RealType logPredLikeContrib(RealType y, RealType weight, RealType xBeta, RealType denominator) {
	    return y * weight * (xBeta - std::log(denominator));
	}

	RealType logPredLikeContrib(RealType ji, RealType weighti, RealType xBetai, const RealType* denoms,
			const int* groups, int i) {
		return ji * weighti * (xBetai - std::log(denoms[getGroup(groups, i)]));
	}

	RealType predictEstimate(RealType xBeta){
	    RealType t = std::exp(xBeta);
		return t / (t + static_cast<RealType>(1));
	}

	using Storage<RealType>::offsExpXBeta;
	using Storage<RealType>::denomPid;
	using Storage<RealType>::hKWeight;

	template <class IteratorType, class Weights, typename Index>
	static void incrementGradientAndHessian2(
	        RealType& gradient, RealType& hessian,
	        const IteratorType& it,
	        const Index index) {

	    const auto i = it.index();

	    const auto numerator1 = it.multiple(offsExpXBeta[i], index); // expXBeta * x
	    const auto denominator = denomPid[i];

	    const auto g = numerator1 / denominator;
	    if (Weights::isWeighted) {
	        gradient += hKWeight[i] * g;
	    } else {
	        gradient += g;
	    }

	    if (IteratorType::isIndicator) {
	        const auto h = g * (RealType(1) - g);
	        if (Weights::isWeighted) {
	            hessian += hKWeight[i] * h;
	        } else {
	            hessian += h;
	        }
	    } else {
	        const auto numerator2 = it.multiple(numerator1, index); // expXBeta * x * x

	        const auto h = (numerator2 / denominator - g * g);
	        if (Weights::isWeighted) {
	            hessian += hKWeight[i] * h;
	        } else {
	            hessian += h;
	        }
	    }
	}
};

template <typename RealType>
struct CoxProportionalHazards : public Storage<RealType>, OrderedData, SurvivalProjection, SortedPid, NoFixedLikelihoodTerms, Survival<RealType> {
public:
    typedef typename Storage<RealType>::RealVector RealVector;
    CoxProportionalHazards(const RealVector& y, const RealVector& offs)
        : Storage<RealType>(y, offs) { }

	const static bool precomputeHessian = false;

    const static bool isTwoWayScan = false; // ESK: Added

    const static bool isScanByKey = false;

	static RealType getDenomNullValue () { return static_cast<RealType>(0); }

	RealType setIndependentDenominator(RealType expXBeta) {
        return expXBeta;
    }

    bool resetAccumulators(int* pid, int k, int currentPid) { return false; } // No stratification

	RealType observationCount(RealType yi) {
		return static_cast<RealType>(yi);
	}

    template <class IteratorType, class Weights>
    inline void incrementGradientAndHessian( // TODO Make static again?
            const IteratorType& it,
            Weights false_signature,
            RealType* gradient, RealType* hessian,
            RealType numer, RealType numer2, RealType denom,
            RealType nEvents,
            RealType x, RealType xBeta, RealType y) {

        const RealType t = numer / denom;
        const RealType g = nEvents * t; // Always use weights (not censured indicator)
        *gradient += g;
        if (IteratorType::isIndicator) {
            *hessian += g * (static_cast<RealType>(1.0) - t);
        } else {
            *hessian += nEvents * (numer2 / denom - t * t); // Bounded by x_j^2
        }
    }

	template <class IteratorType, class WeightOperationType>
	static inline Fraction<RealType> incrementGradientAndHessian(const Fraction<RealType>& lhs,
	    RealType numerator, RealType numerator2, RealType denominator, RealType weight,
	    RealType xBeta, RealType y) {

        throw std::logic_error("cox model not yet support");

    	const RealType g = numerator / denominator;

        const RealType gradient =
            (WeightOperationType::isWeighted) ? weight * g : g;

        const RealType hessian =
            (IteratorType::isIndicator) ?
                (WeightOperationType::isWeighted) ?
                    weight * g * (static_cast<RealType>(1.0) - g) :
                    g * (static_cast<RealType>(1.0) - g)
                :
                (WeightOperationType::isWeighted) ?
                    weight * (numerator2 / denominator - g * g) :
                    (numerator2 / denominator - g * g);

        return { lhs.real() + gradient, lhs.imag() + hessian };
    }

	RealType getOffsExpXBeta(const RealType offs, const RealType xBeta) {
        return std::exp(xBeta);
    }

	RealType getOffsExpXBeta(const RealType* offs, RealType xBeta, RealType y, int k) {
		return std::exp(xBeta);
	}

    RealType logLikeDenominatorContrib(RealType ni, RealType accDenom) {
        return ni*std::log(accDenom);
    }

	RealType logPredLikeContrib(RealType y, RealType weight, RealType xBeta, RealType denominator) {
	    return weight == static_cast<RealType>(0) ? static_cast<RealType>(0) :
	        y * weight * (xBeta - std::log(denominator));
	}

	RealType logPredLikeContrib(RealType ji, RealType weighti, RealType xBetai, const RealType* denoms,
			const int* groups, int i) {
        return weighti == static_cast<RealType>(0) ? static_cast<RealType>(0) :
               ji * weighti * (xBetai - std::log(denoms[getGroup(groups, i)]));

	}

	RealType predictEstimate(RealType xBeta){
		return xBeta;
	}
};

template <typename RealType>
struct StratifiedCoxProportionalHazards : public CoxProportionalHazards<RealType> {
public:
    bool resetAccumulators(int* pid, int k, int currentPid) {
        return pid[k] != currentPid;
    }
};

template <typename RealType>
struct BreslowTiedCoxProportionalHazards : public Storage<RealType>, OrderedWithTiesData, SurvivalProjection, SortedPid, NoFixedLikelihoodTerms, Survival<RealType> {
public:
    typedef typename Storage<RealType>::RealVector RealVector;
    BreslowTiedCoxProportionalHazards(const RealVector& y, const RealVector& offs)
        : Storage<RealType>(y, offs) { }

	const static bool precomputeHessian = false;

    const static bool isTwoWayScan = false; // ESK: Added (change this once FINE_GRAY works)

    const static bool isScanByKey = false;

    static RealType getDenomNullValue () { return static_cast<RealType>(0); }

    bool resetAccumulators(int* pid, int k, int currentPid) {
        return pid[k] != currentPid;
    }

	RealType observationCount(RealType yi) {
        // ESK: Change this back once FINE_GRAY works
		return static_cast<RealType>(yi);
        //return static_cast<RealType>(yi) != static_cast<RealType>(1) ? static_cast<RealType>(0) : static_cast<RealType>(1);
	}

	template <class IteratorType, class Weights>
	static void incrementGradientAndHessian(
			const IteratorType& it,
			Weights false_signature,
			RealType* gradient, RealType* hessian,
			RealType numer, RealType numer2, RealType denom,
			RealType nEvents,
			RealType x, RealType xBeta, RealType y) {

		const RealType t = numer / denom;
		const RealType g = nEvents * t; // Always use weights (not censured indicator)
		*gradient += g;
		if (IteratorType::isIndicator) {
			*hessian += g * (static_cast<RealType>(1.0) - t);
		} else {
			*hessian += nEvents * (numer2 / denom - t * t); // Bounded by x_j^2
		}
	}

	template <class IteratorType, class Weights>
	inline void incrementThirdDerivative(
	        const IteratorType& it,
	        Weights false_signature,
	        RealType* third,
	        RealType numer, RealType numer2, RealType denom,
	        RealType nEvents,
	        RealType x, RealType xBeta, RealType y) {

	    const RealType t = numer / denom;
	    const RealType g = nEvents * t; // Always use weights (not censured indicator)
	    // if (IteratorType::isIndicator) {
	        *third += g * (static_cast<RealType>(1) - static_cast<RealType>(2) * t) * (static_cast<RealType>(1.0) - t);
// 	    } else {
//  	        throw new std::logic_error("Dense-covariate 3rd derivatives are not yet implemented");
// 	    }
	}

	template <class IteratorType, class WeightOperationType>
	static inline Fraction<RealType> incrementGradientAndHessian(const Fraction<RealType>& lhs,
	    RealType numerator, RealType numerator2, RealType denominator, RealType weight,
	    RealType xBeta, RealType y) {

// 	    std::cout << "TODO" << std::endl;

        throw std::logic_error("breslow cox model not yet support");

    	const RealType g = numerator / denominator;

        const RealType gradient =
            (WeightOperationType::isWeighted) ? weight * g : g;

        const RealType hessian =
            (IteratorType::isIndicator) ?
                (WeightOperationType::isWeighted) ?
                    weight * g * (static_cast<RealType>(1.0) - g) :
                    g * (static_cast<RealType>(1.0) - g)
                :
                (WeightOperationType::isWeighted) ?
                    weight * (numerator2 / denominator - g * g) :
                    (numerator2 / denominator - g * g);

        return { lhs.real() + gradient, lhs.imag() + hessian };
    }

	RealType getOffsExpXBeta(const RealType offs, const RealType xBeta) {
        return std::exp(xBeta);
    }

	RealType getOffsExpXBeta(const RealType* offs, RealType xBeta, RealType y, int k) {
		return std::exp(xBeta);
	}

	RealType logLikeDenominatorContrib(RealType ni, RealType accDenom) {
		return ni * std::log(accDenom);
	}

	RealType logPredLikeContrib(RealType y, RealType weight, RealType xBeta, RealType denominator) {
	    return weight == static_cast<RealType>(0) ? static_cast<RealType>(0) :
	        y * weight * (xBeta - std::log(denominator));
	}

	RealType logPredLikeContrib(RealType ji, RealType weighti, RealType xBetai, const RealType* denoms,
			const int* groups, int i) {
		return weighti == 0.0 ? 0.0 :
		    ji * weighti * (xBetai - std::log(denoms[getGroup(groups, i)]));
	}

	RealType predictEstimate(RealType xBeta){
		return xBeta;
	}
};

template <typename RealType>
struct TimeVaryingCoxProportionalHazards : public BreslowTiedCoxProportionalHazards<RealType> {
public:
    typedef typename Storage<RealType>::RealVector RealVector;
    TimeVaryingCoxProportionalHazards(const RealVector& y, const RealVector& offs)
        : BreslowTiedCoxProportionalHazards<RealType>(y, offs) { }

    const static bool isScanByKey = true;
};

// ESK: Add Fine-Gray structure
template <typename RealType>
struct BreslowTiedFineGray: public Storage<RealType>, OrderedWithTiesData, SurvivalProjection, SortedPid, NoFixedLikelihoodTerms, Survival<RealType> {
public:
    typedef typename Storage<RealType>::RealVector RealVector;
    BreslowTiedFineGray(const RealVector& y, const RealVector& offs)
            : Storage<RealType>(y, offs) { }

    const static bool precomputeHessian = false;

    const static bool isTwoWayScan = true; // ESK: Added

    const static bool isScanByKey = false;

    static RealType getDenomNullValue () { return static_cast<RealType>(0); }

    bool resetAccumulators(int* pid, int k, int currentPid) {
        return pid[k] != currentPid;
    }

    // ESK: observationCount = Uncensored observation
    RealType observationCount(RealType yi) {
        return static_cast<RealType>(yi) != static_cast<RealType>(1) ? static_cast<RealType>(0) : static_cast<RealType>(1);
    }

    template <class IteratorType, class Weights>
    void incrementGradientAndHessian(
            const IteratorType& it,
            Weights false_signature,
            RealType* gradient, RealType* hessian,
             RealType numer, RealType numer2, RealType denom,
            RealType nEvents,
            RealType x, RealType xBeta, RealType y) {

    const RealType t = numer / denom;
    const RealType g = nEvents * t; // Always use weights (not censured indicator)
    *gradient += g;
       if (IteratorType::isIndicator) {
            *hessian += g * (static_cast<RealType>(1.0) - t);
        } else {
            *hessian += nEvents * (numer2 / denom - t * t); // Bounded by x_j^2
        }
    }

    template <class IteratorType, class WeightOperationType>
    inline Fraction<RealType> incrementGradientAndHessian(const Fraction<RealType>& lhs,
                                                          RealType numerator, RealType numerator2, RealType denominator, RealType weight,
                                                          RealType xBeta, RealType y) {


        throw std::logic_error("breslow cox model not yet support");

        const RealType g = numerator / denominator;

        const RealType gradient =
                (WeightOperationType::isWeighted) ? weight * g : g;

        const RealType hessian =
                (IteratorType::isIndicator) ?
                (WeightOperationType::isWeighted) ?
                weight * g * (static_cast<RealType>(1.0) - g) :
                g * (static_cast<RealType>(1.0) - g)
                                                :
                (WeightOperationType::isWeighted) ?
                weight * (numerator2 / denominator - g * g) :
                (numerator2 / denominator - g * g);

        return { lhs.real() + gradient, lhs.imag() + hessian };
    }

    RealType getOffsExpXBeta(const RealType offs, const RealType xBeta) {
        return std::exp(xBeta);
    }

    RealType getOffsExpXBeta(const RealType* offs, RealType xBeta, RealType y, int k) {
        return std::exp(xBeta);
    }

    RealType logLikeDenominatorContrib(RealType ni, RealType accDenom) {
        return ni*std::log(accDenom);
    }

    RealType logPredLikeContrib(RealType y, RealType weight, RealType xBeta, RealType denominator) {
        return weight == static_cast<RealType>(0) ? static_cast<RealType>(0) :
               y * weight * (xBeta - std::log(denominator));
    }

    RealType logPredLikeContrib(RealType ji, RealType weighti, RealType xBetai, const RealType* denoms,
                                const int* groups, int i) {
        return weighti == 0.0 ? 0.0 :
              ji * weighti * (xBetai - std::log(denoms[getGroup(groups, i)]));
    }

    RealType predictEstimate(RealType xBeta){
        return xBeta;
    }
};

template <typename RealType>
struct LeastSquares : public Storage<RealType>, IndependentData, FixedPid, NoFixedLikelihoodTerms {
public:
    typedef typename Storage<RealType>::RealVector RealVector;
    LeastSquares(const RealVector& y, const RealVector& offs)
        : Storage<RealType>(y, offs) { }

    using Storage<RealType>::hXBeta;

	const static bool storesResidual = true;

	const static bool precomputeGradient = false; // XjY

	const static bool precomputeHessian = true; // XjX

	const static bool likelihoodHasDenominator = false;

	const static bool hasTwoNumeratorTerms = false;

	const static bool efron = false;

	const static bool exactCLR = false;

    const static bool isTwoWayScan = false; // ESK: Added

    const static bool isSurvivalModel = false; //ESK: Added

    const static bool isScanByKey = false;

    static RealType getDenomNullValue () { return static_cast<RealType>(0); }

	RealType observationCount(RealType yi) {
		return static_cast<RealType>(1);
	}

	RealType logLikeNumeratorContrib(RealType yi, RealType xBetai) {
	    const RealType residual = yi - xBetai;
		return - (residual * residual);
	}

	template <class XType>
	static RealType gradientNumeratorContrib(XType x, RealType predictor, RealType xBeta, RealType y) {
			return static_cast<RealType>(2) * (xBeta - y) * x;
	}

	template <class XType>
	static RealType gradientNumerator2Contrib(XType x, RealType predictor) {
        throw std::logic_error("Not model-specific");
		return static_cast<RealType>(0);
	}

	template <class IteratorType, class Weights>
	void incrementFisherInformation(
			const IteratorType& it,
			Weights false_signature,
			RealType* information,
			RealType predictor,
			RealType numer, RealType numer2, RealType denom,
			RealType weight,
			RealType x, RealType xBeta, RealType y) {
		*information += weight * it.value();
	}

	template <class IteratorType, class Weights>
	static void incrementGradientAndHessian(
			const IteratorType& it,
			const Weights& w,
			RealType* gradient, RealType* hessian,
			RealType numer, RealType numer2, RealType denom, RealType weight,
			RealType x, RealType xBeta, RealType y
			) {
		// Reduce contribution here
		if (Weights::isWeighted) {
			*gradient += weight * numer;
		} else {
			*gradient += numer;
		}
	}

	template <class IteratorType, class Weights>
	inline void incrementThirdDerivative(
	        const IteratorType& it,
	        Weights false_signature,
	        RealType* third,
	        RealType numer, RealType numer2, RealType denom,
	        RealType nEvents,
	        RealType x, RealType xBeta, RealType y) {
	   // Do nothing
	}

	template <class IteratorType, class Weights>
	inline void incrementMMGradientAndHessian(
	        RealType& gradient, RealType& hessian,
	        RealType expXBeta, RealType denominator,
	        RealType weight, RealType x, RealType xBeta,
	        RealType y, RealType norm) {

	    throw std::logic_error("Not model-specific");
	}

	template <class IteratorType, class WeightOperationType>
	static inline Fraction<RealType> incrementGradientAndHessian(const Fraction<RealType>& lhs,
	    RealType numerator, RealType numerator2, RealType denominator, RealType weight,
	    RealType xBeta, RealType y) {

 	    const RealType gradient = WeightOperationType::isWeighted ? weight * numerator : numerator;
        return { lhs.real() + gradient, lhs.imag() };
    }

	RealType getOffsExpXBeta(const RealType offs, const RealType xBeta) {
        throw std::logic_error("Not model-specific");
		return static_cast<RealType>(0);
    }

	RealType getOffsExpXBeta(const  RealType* offs, RealType xBeta, RealType y, int k) {
        throw std::logic_error("Not model-specific");
		return static_cast<RealType>(0);
	}

	RealType logLikeDenominatorContrib(RealType ni, RealType denom) {
		return ni * std::log(denom);
	}

	RealType logPredLikeContrib(RealType y, RealType weight, RealType xBeta, RealType denominator) {
	    const RealType residual = y - xBeta;
	    return - (residual * residual * weight);
	}

	RealType logPredLikeContrib(RealType ji, RealType weighti, RealType xBetai, const RealType* denoms,
			const int* groups, int i) {
	    RealType residual = ji - xBetai;
		return - (residual * residual * weighti);
	}

	RealType predictEstimate(RealType xBeta){
		return xBeta;
	}
};

template <typename RealType>
struct PoissonRegression : public Storage<RealType>, IndependentData, GLMProjection, FixedPid {
public:
    typedef typename Storage<RealType>::RealVector RealVector;
    PoissonRegression(const RealVector& y, const RealVector& offs)
        : Storage<RealType>(y, offs) { }

	const static bool precomputeHessian = false; // XjX

	const static bool likelihoodHasFixedTerms = true;

	static RealType getDenomNullValue () { return static_cast<RealType>(0); }

	RealType observationCount(RealType yi) {
		return static_cast<RealType>(1);
	}

	template <class IteratorType, class Weights>
	void incrementFisherInformation(
			const IteratorType& it,
			Weights false_signature,
			RealType* information,
			RealType predictor,
			RealType numer, RealType numer2, RealType denom,
			RealType weight,
			RealType x, RealType xBeta, RealType y) {
		*information += weight * predictor * it.value();
	}

	template <class IteratorType, class Weights>
	static void incrementGradientAndHessian(
		const IteratorType& it,
		const Weights& w,
		RealType* gradient, RealType* hessian,
		RealType numer, RealType numer2, RealType denom, RealType weight,
		RealType x, RealType xBeta, RealType y
		) {
	    // Reduce contribution here
	    if (IteratorType::isIndicator) {
	        if (Weights::isWeighted) {
	            const RealType value = weight * numer;
	            *gradient += value;
	            *hessian += value;
	        } else {
	            *gradient += numer;
	            *hessian += numer;
	        }
	    } else {
	        if (Weights::isWeighted) {
	            *gradient += weight * numer;
	            *hessian += weight * numer2;
	        } else {
	            *gradient += numer;
	            *hessian += numer2;
	        }
	    }
			// // Reduce contribution here
			// if (IteratorType::isIndicator) {
			// 		*gradient += numer;
			// 		*hessian += numer;
			// } else {
			// 		*gradient += numer;
			// 		*hessian += numer2;
			// }
	}

	template <class IteratorType, class Weights>
	inline void incrementThirdDerivative(
	        const IteratorType& it,
	        Weights false_signature,
	        RealType* third,
	        RealType numer, RealType numer2, RealType denom,
	        RealType nEvents,
	        RealType x, RealType xBeta, RealType y) {

	    throw std::logic_error("3rd derivatives are not yet implemented");
	}

	template <class IteratorType, class Weights>
	inline void incrementMMGradientAndHessian(
	        RealType& gradient, RealType& hessian,
	        RealType expXBeta, RealType denominator,
	        RealType weight, RealType x, RealType xBeta, RealType y, RealType norm) {

	    throw std::logic_error("Not model-specific");
	}

	template <class IteratorType, class WeightOperationType>
	static inline Fraction<RealType> incrementGradientAndHessian(const Fraction<RealType>& lhs,
	    RealType numerator, RealType numerator2, RealType denominator, RealType weight,
	    RealType xBeta, RealType y) {

        RealType gradient = numerator;
        RealType hessian = (IteratorType::isIndicator) ? numerator : numerator2;

        if (WeightOperationType::isWeighted) {
            gradient *= weight;
            hessian *= weight;
        }

        return { lhs.real() + gradient, lhs.imag() + hessian };
    }


	RealType getOffsExpXBeta(const RealType offs, const RealType xBeta) {
		return std::exp(xBeta);
	}

	RealType getOffsExpXBeta(const RealType* offs, RealType xBeta, RealType y, int k) {
		return std::exp(xBeta);
	}

	RealType logLikeDenominatorContrib(RealType ni, RealType denom) {
		return ni * denom;
	}

	RealType logPredLikeContrib(RealType y, RealType weight, RealType xBeta, RealType denominator) {
	    return (y *  xBeta - std::exp(xBeta)) * weight;
	}

	RealType logPredLikeContrib(RealType ji, RealType weighti, RealType xBetai, const RealType* denoms,
		const int* groups, int i) {
			return (ji*xBetai - std::exp(xBetai))*weighti;
	}

	RealType predictEstimate(RealType xBeta){
		return std::exp(xBeta);
	}

	RealType logLikeFixedTermsContrib(RealType yi, RealType offseti, RealType logoffseti) {
	    RealType logLikeFixedTerm = 0.0;
		for(int i = 2; i <= (int)yi; i++)
			logLikeFixedTerm += -log(static_cast<RealType>(i));
		return logLikeFixedTerm;
	}

};

struct OneValue { };

template <class T>
inline T operator*(const T& lhs, const OneValue& rhs) { return lhs; }

template <class IteratorType, class RealType, int index>
struct TupleXGetterNew {

    typedef RealType ReturnType;

    template <class TupleType>
    inline ReturnType operator()(TupleType& tuple) const {
        return std::get<index>(tuple);
    }
};

template <class RealType, int index>
struct TupleXGetterNew<IndicatorIterator<RealType>, RealType, index> {

    typedef OneValue ReturnType;

    template <class TupleType>
    inline ReturnType operator()(TupleType& tuple) const {
        return OneValue();
    }
};

template <class RealType, int index>
struct TupleXGetterNew<InterceptIterator<RealType>, RealType, index> {

    typedef OneValue ReturnType;

    template <class TupleType>
    inline ReturnType operator()(TupleType& tuple) const {
        return OneValue();
    }
};

template <class BaseModel, class IteratorType, class RealType>
struct TestNumeratorKernel {

    template <class NumeratorType, class TupleType>
    NumeratorType operator()(const NumeratorType lhs, const TupleType tuple) {

        const auto expXBeta = std::get<0>(tuple);
        const auto x = getX(tuple); //boost::get<1>(tuple);

        return {
            lhs.first + BaseModel::gradientNumeratorContrib(x, expXBeta, 0.0, 0.0),
            (!IteratorType::isIndicator && BaseModel::hasTwoNumeratorTerms) ?
            lhs.second +  BaseModel::gradientNumerator2Contrib(x, expXBeta) :
            0.0
        };
    }

    private:	 // TODO Code duplication; remove
        template <class TupleType>
        inline auto getX(TupleType tuple) const -> typename TupleXGetterNew<IteratorType, RealType, 5>::ReturnType {
            return TupleXGetterNew<IteratorType, RealType, 1>()(tuple);
        }

};

template <class BaseModel, class IteratorType, class WeightType, class RealType>
struct TestGradientKernel {

    template <class GradientType, class NumeratorType, class TupleType>
    GradientType operator()(const GradientType lhs, const NumeratorType numerator, const TupleType tuple) {
        const auto denominator = std::get<0>(tuple);
        const auto weight = std::get<1>(tuple);

        return BaseModel::template incrementGradientAndHessian<IteratorType,
                                                               WeightType>(
                                                                       lhs,
                                                                       numerator.first, numerator.second,
                                                                       denominator, weight, 0.0, 0.0
                                                               );
    }
};

} // namespace

#include "ModelSpecifics.hpp"

#endif /* MODELSPECIFICS_H_ */
