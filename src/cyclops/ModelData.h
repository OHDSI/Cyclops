/*
 * ModelData.h
 *
 *  Created on: August, 2012
 *      Author: msuchard
 */

#ifndef MODELDATA_H_
#define MODELDATA_H_

#include <iostream>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <map>
#include <algorithm>
#include <cmath>
#include <limits>
#include <cstring>
#include <type_traits>
#include <numeric>

// using std::map;
// using std::string;
// using std::vector;
// using std::stringstream;

#include "CompressedDataMatrix.h"
#include "Iterators.h"
#include "io/ProgressLogger.h"
#include "io/SparseIndexer.h"
#include "PooledRows.h"

//#define USE_DRUG_STRING

namespace bsccs {

 template <class T> void reindexVector(std::vector<T>& vec, std::vector<int> ind) {
 	int n = (int) vec.size();
 	std::vector<T> temp = vec;
 	for(int i = 0; i < n; i++){
 		vec[i] = temp[ind[i]];
 	}
 }

// A read-only view of a vector of ids or values held elsewhere (an R vector), read element by element so that loading
// does not copy it. Ids read as int64 as bit64::as.integer64() reads them: integers as they are, doubles truncated
// toward zero, NA, NaN and doubles outside the int64 range as NA_integer64 (INT64_MIN; bit64 also warns). Values read
// as doubles, an integer NA as R's NA_real_
struct NumberView {
    enum Kind { INT32, INT64, DOUBLE };
    const void* data = nullptr;
    size_t size = 0;
    Kind kind = DOUBLE;
    const int* order = nullptr; // optional: element i is data[order[i] - orderBase]
    int orderBase = 1;          // 1: order holds positions, as R's order(); 0: it holds 0-based indices (a matrix's @i)
    NumberView() = default;
    NumberView(const void* data, size_t size, Kind kind, const int* order = nullptr) :
        data(data), size(size), kind(kind), order(order) { }
    template <typename T>
    explicit NumberView(const std::vector<T>& vector) : data(vector.data()), size(vector.size()),
        kind(std::is_same<T, int64_t>::value ? INT64 : std::is_same<T, int>::value ? INT32 : DOUBLE) {
        static_assert(std::is_same<T, int64_t>::value || std::is_same<T, int>::value || std::is_same<T, double>::value,
                      "ids or values of type int, int64_t or double");
    }

    static constexpr int64_t naId = std::numeric_limits<int64_t>::min();

    // a double as an id: truncated toward zero, or NA when NaN or outside the int64 range (a cast would be undefined)
    static int64_t idOfDouble(double v) {
        return (v > -9223372036854775808.0 && v < 9223372036854775808.0) ? static_cast<int64_t>(v) : naId;
    }

    int64_t id(size_t i) const {
        if (order != nullptr) i = static_cast<size_t>(order[i] - orderBase);
        switch (kind) {
        case INT32: {
            const int v = static_cast<const int*>(data)[i];
            return v == std::numeric_limits<int>::min() ? naId : v;
        }
        case INT64:
            return int64At(i);
        default:
            return idOfDouble(static_cast<const double*>(data)[i]);
        }
    }

    double value(size_t i) const {
        if (order != nullptr) i = static_cast<size_t>(order[i] - orderBase);
        switch (kind) {
        case INT32: {
            const int v = static_cast<const int*>(data)[i];
            return v == std::numeric_limits<int>::min() ? naReal() : v;
        }
        case INT64: {
            const int64_t v = int64At(i);
            return v == naId ? naReal() : static_cast<double>(v);
        }
        default:
            return static_cast<const double*>(data)[i];
        }
    }

private:
    // integer64 vectors keep their int64 values in R's double storage: read the bytes, not through an aliased pointer
    int64_t int64At(size_t i) const {
        int64_t v;
        std::memcpy(&v, static_cast<const char*>(data) + i * sizeof(int64_t), sizeof(int64_t));
        return v;
    }

    static double naReal() { // R's NA_real_: a NaN with payload 1954
        const uint64_t bits = 0x7FF00000000007A2ULL;
        double v;
        std::memcpy(&v, &bits, sizeof(double));
        return v;
    }
};

// Read-only typed views for positional (0-based) loading from host buffers (e.g. NumPy arrays)
// without R NA sentinel conversions.
struct PositionalIndexView {
    enum Kind { INT32, INT64 };
    const void* data = nullptr;
    size_t size = 0;
    Kind kind = INT64;

    int64_t at(size_t i) const {
        return (kind == INT32)
            ? static_cast<int64_t>(static_cast<const int32_t*>(data)[i])
            : static_cast<const int64_t*>(data)[i];
    }
};

struct PositionalValueView {
    enum Kind { NONE, FLOAT64, FLOAT32, BOOL, INT8, UINT8, INT32, INT64 };
    const void* data = nullptr;
    size_t size = 0;
    Kind kind = NONE;
};

class AbstractModelData {
    // fp-agnostic interface to model data
public:

    virtual PrecisionType getPrecisionType() const = 0;

    virtual void clean() const = 0;

    virtual int getColumnIndexByName(IdType name) const = 0;

    virtual std::string getColumnLabel(const IdType& covariate) const = 0;

    virtual IdType getColumnNumericalLabel(const IdType& covariate) const = 0;

    virtual size_t getColumnIndex(const IdType covariate) const = 0;

    virtual FormatType getColumnType(const IdType& covariate) const = 0;

    virtual std::string getColumnTypeString(const IdType& covariate) const = 0;

    virtual ModelType getModelType() const = 0;

    virtual const IntVector& getPidVectorRef() const = 0;

    virtual IntVector getPidVectorSTL() const = 0;

    virtual size_t getNumberOfPatients() const = 0;

    virtual size_t getNumberOfRows() const = 0;

    virtual size_t getNumberOfEntries(const IdType& covariate) const = 0;

    virtual size_t getNumberOfCovariates() const = 0;

    virtual bool getHasOffsetCovariate() const = 0;

    virtual bool getHasInterceptCovariate() const = 0;

    virtual bool getHasRowLabels() const = 0;

    virtual std::string getRowLabel(const size_t covariate) const = 0;

    virtual bool getTouchedY() const = 0;

    virtual bool getTouchedX() const = 0;

    virtual double getNormalBasedDefaultVar() const = 0;

    virtual int getNumberOfTypes() const = 0;

    virtual std::vector<double> copyYVector() const = 0;

    virtual std::vector<double> copyTimeVector() const = 0;

    virtual std::vector<double> copyStartTimeVector() const = 0;

    virtual std::vector<double> copyZVector() const = 0;

    virtual std::vector<double> univariableCorrelation(
            const std::vector<IdType>& covariateLabel) const = 0;

    virtual void sumByPid(
            std::vector<double>& result, const IdType covariate, const int power) const = 0;

    virtual void sumByGroup(
            std::vector<double>& result, const IdType covariate, const IdType groupBy,
            const int power = 1) const = 0;

    virtual double sum(const IdType covariate, const int power) const = 0;

    virtual std::vector<double> normalizeCovariates(NormalizationType normalizationType) = 0;

    virtual void setHasInterceptCovariate(bool hasIntercept) = 0;

    virtual void setInterceptCovariate() = 0;

    virtual bool getIsFinalized() const = 0;

    virtual void setIsFinalized(bool finalized) = 0;

    virtual void addIntercept() = 0;

    virtual void setOffsetCovariate(const IdType covariate) = 0;

    virtual void logTransformCovariate(const IdType covariate) = 0;

    virtual void convertCovariateToDense(const IdType covariate) = 0;

	virtual double innerProductWithOutcome(const size_t index) const = 0;

    virtual void loadY(
            const std::vector<IdType>& stratumId,
            const std::vector<IdType>& rowId,
            const std::vector<double>& y,
            const std::vector<double>& time
    ) = 0;

    virtual void loadStartTime(const std::vector<double>& startTime) = 0;

    virtual void loadSubjectId(const std::vector<IdType>& subjectId) = 0;

    // Fine-Gray rows of Cox models (see ModelData::loadFineGray)
    virtual void loadFineGray(const std::vector<int>& group, const std::vector<int>& censoringGroup,
                              const std::vector<double>& censoringTime,
                              const std::vector<double>& censoringSurvival) = 0;

    virtual const IntVector& getSubjectIndexVectorRef() const = 0;

    virtual int loadX(
            const IdType covariateId,
            const std::vector<IdType>& rowId,
            const std::vector<double>& covariateValue,
            const bool reload,
            const bool append,
            const bool forceSparse,
            const bool checkExisting = true // false: the caller has already checked that covariateId is new
    ) = 0;

    // covariateId and rowId sorted by covariate id (equal ids together) and then row id; covariateValue empty for
    // indicator columns
    virtual int loadMultipleX(
            const NumberView& covariateId,
            const NumberView& rowId,
            const NumberView& covariateValue,
            const bool checkCovariateIds,
            const bool checkCovariateBounds,
            const bool append,
            const bool forceSparse
    ) = 0;

    // Columns of a compressed sparse column matrix (a Matrix dgCMatrix, lgCMatrix or ngCMatrix): column j holds entries
    // columnStarts[j] .. columnStarts[j + 1] - 1, its id is columnIds.id(j), and rowIds reads each entry's row id (in
    // increasing order within a column); values is empty for a pattern matrix. Columns without entries are left out, as
    // a covariate without rows in a data frame. Loads as loadMultipleX() loads the same entries sorted by column and row
    virtual int loadColumns(
            const int* columnStarts,
            const size_t columns,
            const NumberView& columnIds,
            const NumberView& rowIds,
            const NumberView& values,
            const bool forceSparse
    ) = 0;

    // Positional (0-based) loaders reading directly from host buffers without intermediate copies.
    virtual void loadYPositional(
            const PositionalValueView& y,
            const PositionalValueView& time,
            const PositionalIndexView& stratumId,
            const PositionalIndexView& rowId
    ) = 0;

    virtual void loadDenseColumn(
            const IdType covariateId,
            const PositionalValueView& values,
            const ptrdiff_t byteStride,
            const bool checkExisting = true
    ) = 0;

    // Caller validates dimensions, indptr monotonicity and covariateId uniqueness; row bounds, duplicates and
    // ascending order are validated internally before mutating X. Empty columns are preserved (as INDICATOR unless
    // forceSparse). When isIndicator != nullptr, entries with isIndicator[j] != 0 and !forceSparse skip scanning
    // values and load directly into INDICATOR storage.
    virtual void loadPositionalCSC(
            const PositionalIndexView& indptr,
            const PositionalIndexView& rowIndices,
            const PositionalValueView& values,
            const PositionalIndexView& covariateIds,
            const bool forceSparse,
            const uint8_t* isIndicator
    ) = 0;

    // Two-pass CSR loader: validates colIndices and duplicate (row, col) entries atomically before mutating X,
    // then scatters output rows r = 0..nRows-1 (reading input row rowOrder[r] if rowOrder != nullptr) directly into
    // pre-sized columns in ascending row order without transposition or per-column sorting.
    virtual void loadPositionalCSR(
            const PositionalIndexView& indptr,
            const PositionalIndexView& colIndices,
            const PositionalValueView& values,
            const PositionalIndexView& covariateIds,
            const PositionalIndexView* rowOrder,
            const bool forceSparse,
            const uint8_t* isIndicator
    ) = 0;

    virtual std::vector<std::string> loadStratTimeEffects(
            const std::vector<IdType>& oStratumId,
            const std::vector<IdType>& oRowId,
            const std::vector<IdType>& oSubjectId,
            const std::vector<IdType>& timeEffectCovariateId
    ) = 0;

    virtual size_t append(
            const std::vector<IdType>& oStratumId,
            const std::vector<IdType>& oRowId,
            const std::vector<double>& oY,
            const std::vector<double>& oTime,
            const std::vector<IdType>& cRowId,
            const std::vector<IdType>& cCovariateId,
            const std::vector<double>& cCovariateValue
    ) = 0;

    virtual void printMatrixMarketFormat(std::ostream& stream) const = 0;

    virtual int getFloatingPointSize() const = 0;

    virtual ~AbstractModelData() { }

    // Person-interval rows of pooled logistic regression ("plr"); see PooledRows.h
    PooledRows& getPooledRows() { return pooledRows; }

    const PooledRows& getPooledRows() const { return pooledRows; }

protected:
    PooledRows pooledRows;

// private:
//     AbstractModelData(const AbstractModelData&);
//     AbstractModelData& operator = (const AbstractModelData&);

};


template <typename RealType>
class ModelData : public AbstractModelData {
public:
//	ModelData();

    typedef typename CompressedDataColumn<RealType>::RealVector RealVector;
    typedef typename CompressedDataColumn<RealType>::RealVectorPtr RealVectorPtr;

    int getFloatingPointSize() const { return sizeof(RealType) * 8; }

    size_t getNumberOfColumns() const { return X.getNumberOfColumns(); }

    size_t getNumberOfRows() const { return X.getNumberOfRows(); }

  	size_t getNumberOfEntries(const IdType& covariate) const { return X.getNumberOfEntries(covariate); }

    int getColumnIndexByName(IdType name) const { return X.getColumnIndexByName(name); }

    void printMatrixMarketFormat(std::ostream& stream) const { X.printMatrixMarketFormat(stream); }


    // using CompressedDataMatrix<RealType>::getNumberOfColumns;
    // using CompressedDataMatrix<RealType>::getNumberOfRows;
    // using CompressedDataMatrix<RealType>::getFormatType;
    // using CompressedDataMatrix<RealType>::getColumn;
    // using CompressedDataMatrix<RealType>::push_back;
    // using CompressedDataMatrix<RealType>::moveToFront;
    // using CompressedDataMatrix<RealType>::insert;

    CompressedDataMatrix<RealType> X;

	ModelData(
    	ModelType modelType,
        loggers::ProgressLoggerPtr log,
        loggers::ErrorHandlerPtr error
    );

//	pid.begin(), pid.end(),
//	y.begin(), y.end(),
//	z.begin(), z.end(),
//	offs.begin(), offs.end(),
//	xip.begin(), xii.end()

	template <typename InputIntegerVector, typename InputRealVector>
	ModelData(
	        ModelType _modelType,
			const InputIntegerVector& _pid,
			const InputRealVector& _y,
			const InputRealVector& _z,
			const InputRealVector& _offs,
            loggers::ProgressLoggerPtr _log,
            loggers::ErrorHandlerPtr _error
			) :
		modelType(_modelType), nPatients(0), nStrata(0), hasOffsetCovariate(false), hasInterceptCovariate(false), isFinalized(false)
		, pid(_pid.begin(), _pid.end()) // copy
		, y(_y.begin(), _y.end()) // copy
		, z(_z.begin(), _z.end()) // copy
		, offs(_offs.begin(), _offs.end()) // copy
		, sparseIndexer(X)
		, log(_log), error(_error)
		, touchedY(true), touchedX(true)
		{

	}

	virtual ~ModelData();

	AbstractModelData* castToFloat() {
	    auto* floatModelData = new ModelData<float>(modelType, pid, y, z, offs, log, error);



	    return floatModelData;
	}

	const CompressedDataMatrix<RealType>& getX() const {
	    return X;
	}

	CompressedDataMatrix<RealType>& getX() {
	    return X;
	}

	PrecisionType getPrecisionType() const;

	std::string getColumnLabel(const IdType& covariate) const {
	    return X.getColumn(covariate).getLabel();
	}

	std::string getColumnTypeString(const IdType& covariate) const {
	    return X.getColumn(covariate).getTypeString();
	}

	FormatType getColumnType(const IdType& covariate) const {
		return X.getColumn(covariate).getFormatType();
	}

	IdType getColumnNumericalLabel(const IdType& covariate) const {
	    return X.getColumn(covariate).getNumericalLabel();
	}

	size_t append(
        const std::vector<IdType>& oStratumId,
        const std::vector<IdType>& oRowId,
        const std::vector<double>& oY,
        const std::vector<double>& oTime,
        const std::vector<IdType>& cRowId,
        const std::vector<IdType>& cCovariateId,
        const std::vector<double>& cCovariateValue
    );


	void loadY(
		const std::vector<IdType>& stratumId,
		const std::vector<IdType>& rowId,
		const std::vector<double>& y,
		const std::vector<double>& time
	);

	void loadStartTime(const std::vector<double>& startTime);

	void loadSubjectId(const std::vector<IdType>& subjectId);

	// Fine-Gray rows of Cox models: a row with group[k] = g > 0 ended with a competing event at its stop time
	// T_k and stays in the risk set of every later event time t of its stratum, with its weight multiplied
	// by G_g(t-) / G_g(T_k-), where G_g is the right-continuous step function with values
	// censoringSurvival at censoringTime (rows of censoringGroup g; 1 before the first). Groups without
	// entries have G_g = 1.
	void loadFineGray(const std::vector<int>& group, const std::vector<int>& censoringGroup,
	                  const std::vector<double>& censoringTime, const std::vector<double>& censoringSurvival);

	bool hasFineGray() const { return !fineGrayGroup.empty(); }

	const IntVector& getFineGrayGroupRef() const { return fineGrayGroup; }

	// G_g(t-): the value of group g's step function at its last time before t (1 if none)
	double fineGraySurvivalBefore(int group, double t) const;

	int getNumberOfFineGrayGroups() const { return static_cast<int>(fineGrayTimes.size()); }

	const IntVector& getSubjectIndexVectorRef() const {
		return subjectIndex;
	}

	int loadX(
		const IdType covariateId,
		const std::vector<IdType>& rowId,
		const std::vector<double>& covariateValue,
		const bool reload,
		const bool append,
		const bool forceSparse,
		const bool checkExisting = true
	);

	int loadMultipleX(
		const NumberView& covariateId,
		const NumberView& rowId,
		const NumberView& covariateValue,
		const bool checkCovariateIds,
		const bool checkCovariateBounds,
		const bool append,
		const bool forceSparse
	);

	int loadColumns(
		const int* columnStarts,
		const size_t columns,
		const NumberView& columnIds,
		const NumberView& rowIds,
		const NumberView& values,
		const bool forceSparse
	);

	void loadYPositional(
		const PositionalValueView& y,
		const PositionalValueView& time,
		const PositionalIndexView& stratumId,
		const PositionalIndexView& rowId
	);

	void loadDenseColumn(
		const IdType covariateId,
		const PositionalValueView& values,
		const ptrdiff_t byteStride,
		const bool checkExisting = true
	);

	void loadPositionalCSC(
		const PositionalIndexView& indptr,
		const PositionalIndexView& rowIndices,
		const PositionalValueView& values,
		const PositionalIndexView& covariateIds,
		const bool forceSparse,
		const uint8_t* isIndicator
	);

	void loadPositionalCSR(
		const PositionalIndexView& indptr,
		const PositionalIndexView& colIndices,
		const PositionalValueView& values,
		const PositionalIndexView& covariateIds,
		const PositionalIndexView* rowOrder,
		const bool forceSparse,
		const uint8_t* isIndicator
	);

	std::vector<std::string> loadStratTimeEffects(
		const std::vector<IdType>& oStratumId,
		const std::vector<IdType>& oRowId,
		const std::vector<IdType>& oSubjectId,
		const std::vector<IdType>& timeEffectCovariateId
	);

	const int* getPidVector() const;
	const RealType* getYVector() const;
	void setYVector(std::vector<double> y_);
	int* getNEventVector();
	RealType* getOffsetVector();
//	map<int, IdType> getDrugNameMap();
	size_t getNumberOfPatients() const;
	const std::string getConditionId() const;
	IntVector getPidVectorSTL() const;

	const RealVector& getZVectorRef() const {
		return z;
	}

	const RealVector& getTimeVectorRef() const {
		return offs;
	}

	const RealVector& getStartTimeVectorRef() const {
		return startTime;
	}

	const RealVector& getYVectorRef() const {
		return y;
	}

	const IntVector& getPidVectorRef() const { // Not const because PIDs can get renumbered
		return pid;
	}

	// Stratum index per row, valid whether or not strata were supplied.
	//
	// `pid` is left empty for unstratified data (loadY() only fills it when
	// given stratum IDs), so reading it directly is only safe where an empty
	// vector is handled explicitly. This accessor is the safe form of
	// getPidVectorSTL(), returning a reference instead of a copy so it can be
	// used on hot paths.
	const IntVector& getStratumIndexRef() const {
		if (pid.size() == getNumberOfRows()) {
			return pid;
		}
		if (identityPid.size() != getNumberOfRows()) { // Each row its own stratum
			identityPid.resize(getNumberOfRows());
			std::iota(std::begin(identityPid), std::end(identityPid), 0);
		}
		return identityPid;
	}

	std::vector<double> copyYVector() const {
        std::vector<double> copy(y.size());
	    std::copy(std::begin(y), std::end(y), std::begin(copy));
	    return copy;
	}

	std::vector<double> copyZVector() const {
	    std::vector<double> copy(z.size());
	    std::copy(std::begin(z), std::end(z), std::begin(copy));
	    return copy;
	}

	std::vector<double> copyTimeVector() const {
	    std::vector<double> copy(offs.size());
	    std::copy(std::begin(offs), std::end(offs), std::begin(copy));
	    return copy;
	}

	std::vector<double> copyStartTimeVector() const {
	    return std::vector<double>(std::begin(startTime), std::end(startTime));
	}

	RealVector& getZVectorRef() {
		return z;
	}

    RealVector& getYVectorRef() {
		return y;
	}

	IntVector& getPidVectorRef() { // Not const because PIDs can get renumbered
		return pid;
	}

//	const std::vector<int>& getNEventsVectorRef() const {
//		return nevents;
//	}

    void addIntercept();

    void setInterceptCovariate();

	void setOffsetCovariate(const IdType covariate);

	void logTransformCovariate(const IdType covariate);

	void convertAllCovariatesToDense(int length);

	void convertCovariateToDense(const IdType covariate);

    size_t getNumberOfCovariates() const {
        return getNumberOfColumns();
    }

	bool getHasOffsetCovariate() const {
		return hasOffsetCovariate;
	}

	void setHasOffsetCovariate(bool b) {
		hasOffsetCovariate = b;
	}

	bool getHasInterceptCovariate() const {
		return hasInterceptCovariate;
	}

	void setHasInterceptCovariate(bool b) {
		hasInterceptCovariate = b;
	}

	bool getHasRowLabels() const {
		return consecutiveRowIds || (labels.size() == getNumberOfRows());
	}

	bool getIsFinalized() const {
	    return isFinalized;
	}

	void setIsFinalized(bool b) {
	    isFinalized = b;
	}

	void sortDataColumns(std::vector<int> sortedInds);

	double getSquaredNorm() const;

	double getNormalBasedDefaultVar() const;

	int getNumberOfVariableColumns() const;

	int getNumberOfTypes() const;

	ModelType getModelType() const { return modelType; }

	size_t getNumberOfStrata() const;

    size_t getColumnIndex(const IdType covariate) const;

    // plr: one flag per column, 1 for a parent column (stored once per parent, at its first subject; PooledRows.h).
    // The loader checked that every parent column id is a column; each column's id is looked up among the sorted
    // parent ids (getColumnIndex() searches the columns one by one: O(columns) per id)
    std::vector<char> pooledParentColumns() const {
        std::vector<char> flags(getNumberOfColumns(), 0);
        if (pooledRows.parentColumns.empty()) return flags;
        std::vector<int64_t> ids(pooledRows.parentColumns);
        std::sort(ids.begin(), ids.end());
        for (size_t j = 0; j < flags.size(); ++j) {
            flags[j] = std::binary_search(ids.begin(), ids.end(), X.getColumn(j).getNumericalLabel()) ? 1 : 0;
        }
        return flags;
    }

    void moveTimeToCovariate(bool takeLog);

    std::vector<double> normalizeCovariates(const NormalizationType type);

	std::string getRowLabel(const size_t i) const;

	void clean() const {
		touchedY.store(false, std::memory_order_relaxed);
		touchedX.store(false, std::memory_order_relaxed);
	}

	bool getTouchedY() const { return touchedY.load(std::memory_order_relaxed); }

	bool getTouchedX() const { return touchedX.load(std::memory_order_relaxed); }

	double sum(const IdType covariate, const int power = 1) const;

	void standardize(const IdType covariate);

	void sumByGroup(std::vector<double>& out, const IdType covariate, const IdType groupBy, const int power = 1) const;

	void sumByPid(std::vector<double>& out, const IdType covariate, const int power = 1) const;

	template <typename F>
	void transform(const size_t index, F func) {
	    switch (X.getFormatType(index)) {
	    case INDICATOR :
	        transformImpl<IndicatorIterator<RealType>>(index, func);
	        break;
	    case SPARSE :
	        transformImpl<SparseIterator<RealType>>(index, func);
	        break;
	    case DENSE :
	        transformImpl<DenseIterator<RealType>>(index, func);
	        break;
	    case INTERCEPT :
	        transformImpl<InterceptIterator<RealType>>(index, func);
	        break;
	    }
	}

	template <typename F>
	double reduce(const long index, F func) const {
	    if (index < 0) { // reduce outcome
	        return reduceOutcomeImpl(func);
	    }
	    double sum = 0.0;
	    switch (X.getFormatType(index)) {
	    case INDICATOR :
	        sum = reduceImpl<IndicatorIterator<RealType>>(index, func);
	        break;
	    case SPARSE :
	        sum = reduceImpl<SparseIterator<RealType>>(index, func);
	        break;
	    case DENSE :
	        sum = reduceImpl<DenseIterator<RealType>>(index, func);
	        break;
	    case INTERCEPT :
	        sum = reduceImpl<InterceptIterator<RealType>>(index, func);
	        break;
	    }
	    return sum;
	}

	template <typename F>
	double innerProductWithOutcome(const size_t index, F func) const {
	    double sum = 0.0;
	    switch (X.getFormatType(index)) {
	    case INDICATOR :
	        sum = innerProductWithOutcomeImpl<IndicatorIterator<RealType>>(index, func);
	        break;
	    case SPARSE :
	        sum = innerProductWithOutcomeImpl<SparseIterator<RealType>>(index, func);
	        break;
	    case DENSE :
	        sum = innerProductWithOutcomeImpl<DenseIterator<RealType>>(index, func);
	        break;
	    case INTERCEPT :
	        sum = innerProductWithOutcomeImpl<InterceptIterator<RealType>>(index, func);
	        break;
	    }
	    return sum;
	}

	double innerProductWithOutcome(const size_t index) const {
		return innerProductWithOutcome(index, InnerProduct());
	}

	template <typename T, typename F>
	void reduceByGroup(T& out, const size_t reductionIndex, const size_t groupByIndex, F func) const {
	    if (X.getFormatType(groupByIndex) != INDICATOR) {
	        std::ostringstream stream;
	        stream << "Grouping by non-indicators is not yet supported.";
	        error->throwError(stream);
	    }
	    switch (X.getFormatType(reductionIndex)) {
	    case INDICATOR :
	        reduceByGroupImpl<IndicatorIterator<RealType>>(out, reductionIndex, groupByIndex, func);
	        break;
	    case SPARSE :
	        reduceByGroupImpl<SparseIterator<RealType>>(out, reductionIndex, groupByIndex, func);
	        break;
	    case DENSE :
	        reduceByGroupImpl<DenseIterator<RealType>>(out, reductionIndex, groupByIndex, func);
	        break;
	    case INTERCEPT :
	        reduceByGroupImpl<InterceptIterator<RealType>>(out, reductionIndex, groupByIndex, func);
	        break;
	    }
	}

	struct Sum {
	    inline RealType operator()(RealType x, RealType y) {
	        return x + y;
	    }
	};

	struct ZeroPower {
	    inline RealType operator()(RealType x) {
	        return x == 0.0 ? 0.0 : 1.0;
	    }
	};

	struct FirstPower {
	    inline RealType operator()(RealType x) {
	        return x;
	    }
	};

	struct SecondPower {
	    inline RealType operator()(RealType x) {
	        return x * x;
	    }
	};

	struct InnerProduct {
	    inline RealType operator()(RealType x, RealType y) {
	        return x * y;
	    }
	};


	std::vector<double> univariableCorrelation(const std::vector<IdType>& covariateLabel) const {

	    const double Ey1 = reduce(-1, FirstPower()) / getNumberOfRows();
	    const double Ey2 = reduce(-1, SecondPower()) / getNumberOfRows();
	    const double Vy = Ey2 - Ey1 * Ey1;

	    std::vector<double> result;

	    auto oneVariable = [this, &result, Ey1, Vy](const size_t index) {
	        const double Ex1 = this->reduce(index, FirstPower()) / this->getNumberOfRows();
	        const double Ex2 = this->reduce(index, SecondPower()) / this->getNumberOfRows();
	        const double Exy = this->innerProductWithOutcome(index, InnerProduct()) / this->getNumberOfRows();

	        const double Vx = Ex2 - Ex1 * Ex1;
	        const double cov = Exy - Ex1 * Ey1;
	        const double cor = (Vx > 0.0 && Vy > 0.0) ?
	        cov / std::sqrt(Vx) / std::sqrt(Vy) : std::numeric_limits<double>::quiet_NaN();

	        // Rcpp::Rcout << index << " " << Ey1 << " " << Ey2 << " " << Ex1 << " " << Ex2 << std::endl;
	        // Rcpp::Rcout << index << " " << ySquared << " " << xSquared <<  " " << crossProduct << std::endl;
	        result.push_back(cor);
	    };

	    if (covariateLabel.size() == 0) {
	        result.reserve(getNumberOfCovariates());
	        size_t index = (getHasOffsetCovariate()) ? 1 : 0;
	        for (; index <  getNumberOfCovariates(); ++index) {
	            oneVariable(index);
	        }
	    } else {
	        result.reserve(covariateLabel.size());
	        for(auto it = covariateLabel.begin(); it != covariateLabel.end(); ++it) {
	            oneVariable(getColumnIndex(*it));
	        }
	    }

	    return result;
	}


	template <typename T, typename F>
	void binaryReductionByStratum(T& out, const size_t reductionIndex, F func) const {
	    // getStratumIndexRef(), not `pid`: unstratified data leave `pid` empty,
	    // and indexing `out` through it then reads past the end of the vector.
	    binaryReductionByGroup(out, reductionIndex, getStratumIndexRef(), func);
	}

	// TODO Improve encapsulation
	// friend class SCCSInputReader;
	// friend class CLRInputReader;
	// friend class RTestInputReader;
	// friend class CoxInputReader;
	// friend class CCTestInputReader;
	// friend class GenericSparseReader;
	// friend class InputReader;
	//
	// template <class FormatType, class MissingPolicy> friend class BaseInputReader;
	template <class ImputationPolicy> friend class BBRInputReader;
	// template <class ImputationPolicy> friend class CSVInputReader;

	friend void push_back_label(ModelData<double>& modeData, const std::string& label);
	friend void push_back_pid(ModelData<double>& modeData, const int cases);
	friend void push_back_y(ModelData<double>& modelData, const double value);
	friend void push_back_nevents(ModelData<double>& modelData, const int num);
	friend void push_back_z(ModelData<double>& modelData, const double value);
	friend void push_back_offs(ModelData<double>& modelData, const double value);
	friend void setConditionId(ModelData<double>& modelData, const std::string& id);
	friend void setNumberPatients(ModelData<double>& modelData, const int cases);
	friend void setNumberRows(ModelData<double>& modelData, const int nrows);

    friend void push_back_label(ModelData<float>& modeData, const std::string& label);
    friend void push_back_pid(ModelData<float>& modeData, const int cases);
    friend void push_back_y(ModelData<float>& modelData, const float value);
    friend void push_back_nevents(ModelData<float>& modelData, const int num);
    friend void push_back_z(ModelData<float>& modelData, const float value);
    friend void push_back_offs(ModelData<float>& modelData, const float value);
    friend void setConditionId(ModelData<float>& modelData, const std::string& id);
    friend void setNumberPatients(ModelData<float>& modelData, const int cases);
    friend void setNumberRows(ModelData<float>& modelData, const int nrows);

protected:

    template <typename T, typename F>
    void binaryReductionByGroup(T& out, const size_t reductionIndex, const std::vector<int>& groups, F func) const {
        switch (X.getFormatType(reductionIndex)) {
        case INDICATOR :
            binaryReductionByGroup<IndicatorIterator<RealType>>(out, reductionIndex, groups, func);
            break;
        case SPARSE :
            binaryReductionByGroup<SparseIterator<RealType>>(out, reductionIndex, groups, func);
            break;
        case DENSE :
            binaryReductionByGroup<DenseIterator<RealType>>(out, reductionIndex, groups, func);
            break;
        case INTERCEPT :
            binaryReductionByGroup<InterceptIterator<RealType>>(out, reductionIndex, groups, func);
            break;

        }
    }

    template <typename IteratorType, typename T, typename F>
    void binaryReductionByGroup(T& out, const size_t reductionIndex, const std::vector<int>& groups, F func) const {
        IteratorType it(X, reductionIndex);

        for (; it; ++it) {
            out[groups[it.index()]] = func(out[groups[it.index()]], it.value());
        }
    }

    template <typename T, typename F>
    void reduceByGroup(T& out, const size_t reductionIndex, const std::vector<int>& groups, F func) const {
        switch (X.getFormatType(reductionIndex)) {
        case INDICATOR :
            reduceByGroupImpl<IndicatorIterator<RealType>>(out, reductionIndex, groups, func);
            break;
        case SPARSE :
            reduceByGroupImpl<SparseIterator<RealType>>(out, reductionIndex, groups, func);
            break;
        case DENSE :
            reduceByGroupImpl<DenseIterator<RealType>>(out, reductionIndex, groups, func);
            break;
        case INTERCEPT :
            reduceByGroupImpl<InterceptIterator<RealType>>(out, reductionIndex, groups, func);
            break;

        }
    }

    template <typename IteratorType, typename T, typename F>
    void reduceByGroupImpl(T& out, const size_t reductionIndex, const size_t groupByIndex, F func) const {
        IteratorType reduceIt(X, reductionIndex);
        IndicatorIterator<RealType> groupByIt(X, groupByIndex);

        GroupByIterator<IteratorType,RealType> it(reduceIt, groupByIt);
        for (; it; ++it) {
            out[it.group()] += func(it.value()); // TODO compute reduction in registers
        }
    }

    template <typename IteratorType, typename T, typename F>
    void reduceByGroupImpl(T& out, const size_t reductionIndex, const std::vector<int>& groups, F func) const {
        IteratorType it(X, reductionIndex);

        for (; it; ++it) {
            out[groups[it.index()]] += func(it.value()); // TODO compute reduction in registers
        }
    }

    template <typename IteratorType, typename F>
    void transformImpl(const size_t index, F func) {
        IteratorType it(X, index);
        for (; it; ++it) {
            it.ref() = func(it.value()); // TODO No yet implemented
        }
    }

    template <typename F>
    double reduceOutcomeImpl(F func) const {
        double sum = 0.0;
        for(auto it = std::begin(y); it != std::end(y); ++it) {
            sum += func(*it);
        }
        return sum;
    }

    template <typename IteratorType, typename F>
    double reduceImpl(const size_t index, F func) const {
        double sum = 0.0;
        IteratorType it(X, index);
        for (; it; ++it) {
            sum += func(it.value());
        }
        return sum;
    }

    template <typename IteratorType, typename F>
    double innerProductWithOutcomeImpl(const size_t index, F func) const {
        double sum = 0.0;
        IteratorType it(X, index);
        for (; it; ++it) {
            sum += func(y[it.index()], it.value());
        }
        return sum;
    }

    ModelType modelType;

	mutable int nPatients;
	mutable size_t nStrata;

	bool hasOffsetCovariate;
	bool hasInterceptCovariate;
	bool isFinalized;

	IntVector pid;
	RealVector y;
	RealVector z; // TODO Remove
	RealVector offs; // TODO Rename to 'time'
	RealVector startTime; // counting-process entry times; empty when all rows start at the origin
	IntVector subjectIndex; // subject of each row for cross-validation folds; empty: one subject per row
	IntVector fineGrayGroup; // censoring group of each Fine-Gray row (0: none); empty: no Fine-Gray rows
	std::vector<std::vector<double>> fineGrayTimes; // per group g - 1: increasing jump times of G_g
	std::vector<std::vector<double>> fineGraySurvival; // and G_g after each
	IntVector nevents; // TODO Where are these used?
	std::string conditionId;
	std::vector<std::string> labels; // TODO Change back to 'long'

	int nTypes;
	int64_t maxCovariateId = 0;
	unordered_map<IdType, IdType> timeEffectCovariateIdMap; // (timeEffectCovariateName, index)

private:
	// Disable copy-constructors and copy-assignment
	ModelData(const ModelData&);
	ModelData& operator = (const ModelData&);

	static const std::string missing;

    std::pair<IdType,int> lastStratumMap;

    SparseIndexer<RealType> sparseIndexer;

protected:
    loggers::ProgressLoggerPtr log;
    loggers::ErrorHandlerPtr error;

    typedef bsccs::unordered_map<IdType,size_t> RowIdMap;
    RowIdMap rowIdMap;

    // Row IDs firstRowId, firstRowId + 1, ...: row i has ID firstRowId + i, and neither rowIdMap nor labels is filled.
    // A new reader of rowIdMap or labels must call materializeRowIds() first
    bool consecutiveRowIds = false;
    IdType firstRowId = 0;

    // Fills rowIdMap and labels for consecutive row IDs, for the loaders that add rows or look rows up through the map
    void materializeRowIds() {
        if (!consecutiveRowIds) return;
        for (size_t i = 0; i < getX().nRows; ++i) {
            rowIdMap[firstRowId + static_cast<IdType>(i)] = i;
            labels.push_back(std::to_string(firstRowId + static_cast<IdType>(i)));
        }
        consecutiveRowIds = false;
    }

    // Appends entries [begin, end) of rowIds and values to column index, or to a new column with the given id when index
    // is negative (indicator unless the first value is neither 0 nor 1, or forceSparse); values of 0 are not kept
    void appendEntries(int index, const int64_t columnId, const NumberView& rowIds, const NumberView& values,
                       const size_t begin, const size_t end, const bool forceSparse);

    // Row of a covariate rowId; a rowId that is not among the outcome rowIds is an error (operator[] would
    // silently insert it as row 0)
    size_t mapRowId(IdType rowId) const {
        if (consecutiveRowIds) { // unsigned: no overflow for any pair of IDs
            const uint64_t offset = static_cast<uint64_t>(rowId) - static_cast<uint64_t>(firstRowId);
            if (offset >= static_cast<uint64_t>(getX().nRows)) {
                std::ostringstream stream;
                stream << "Covariate rowId " << rowId << " is not among the outcome rowIds";
                throw std::range_error(stream.str());
            }
            return static_cast<size_t>(offset);
        }
        const auto it = rowIdMap.find(rowId);
        if (it == rowIdMap.end()) {
            std::ostringstream stream;
            stream << "Covariate rowId " << rowId << " is not among the outcome rowIds";
            throw std::range_error(stream.str());
        }
        return it->second;
    }

    // Lazily built by getStratumIndexRef() when `pid` is empty.
    mutable IntVector identityPid;


    // fold fits in other threads share the data and clear these together
    mutable std::atomic<bool> touchedY;
    mutable std::atomic<bool> touchedX;
};


template <typename Itr>
auto median(Itr begin, Itr end) -> typename Itr::value_type {
    const auto size = std::distance(begin, end);
    if (size == 0) {
        return static_cast<typename Itr::value_type>(0);
    }
    auto target = begin + size / 2;

    std::nth_element(begin, target, end);
    if (size % 2 != 0) { // Odd number of elements
        return *target;
    } else { // Even number of elements
        auto targetNeighbor = std::max_element(begin, target);
        return (*target + *targetNeighbor) / 2.0;
    }
}

template <typename Itr>
auto quantile(Itr begin, Itr end, double q) -> typename Itr::value_type {
    const auto size = std::distance(begin, end);
    if (size == 0) {
        return static_cast<typename Itr::value_type>(0);
    }

    auto fraction = (size - 1) * q;
    const auto lo = std::floor(fraction);
    const auto hi = std::ceil(fraction);
    fraction -= lo;

    auto high = begin + hi;
    std::nth_element(begin, high, end);

    if (hi == lo) { // whole number
        return *high;
    } else {
        auto low = std::max_element(begin, high);
        return (1.0 - fraction) * (*low) + fraction * (*high);
    }
}

} // namespace

// #include "ModelData.cpp"

#endif /* MODELDATA_H_ */
