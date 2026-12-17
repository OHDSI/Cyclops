/*
 * CyclicCoordinateDescent.cpp
 *
 *  Created on: May-June, 2010
 *      Author: msuchard
 */

#include <iostream>
#include <fstream>
#include <sstream>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <tuple>
#include <time.h>
#include <set>
#include <list>
#include <functional>
#include <algorithm>

//#include "Rcpp.h"

#include "CyclicCoordinateDescent.h"
#include "NewtonSolver.h"
#include "Iterators.h"
#include "PieceIterator.h"
#include "Timing.h"

#include "priors/CovariatePrior.h"

namespace bsccs {

namespace {
// sum_i x_ij / sum_i x_ij^2 over the stored entries of column j (1 for indicator and intercept columns)
template <typename RealType>
double columnFirstOverSecondMoment(const CompressedDataMatrix<RealType>& X, int j) {
	const FormatType format = X.getFormatType(j);
	if (format != SPARSE && format != DENSE) {
		return 1.0;
	}
	const size_t n = (format == DENSE) ? X.getNumberOfRows() : X.getNumberOfEntries(j);
	const RealType* x = X.getDataVector(j);
	double s1 = 0.0, s2 = 0.0;
	for (size_t i = 0; i < n; ++i) {
		s1 += x[i];
		s2 += static_cast<double>(x[i]) * x[i];
	}
	return (s2 > 0.0) ? s1 / s2 : 1.0;
}

// pooled logistic regression: the stored entries and the moment ratio of column j on the expanded person-interval
// rows, as logistic regression on those rows counts them (x_ij tau_s(t_r) in row r of subject i), and the subjects
// of its entries (b: its time-basis column, -1 for none; parents: those of a parent column's entries, else nullptr)
template <typename RealType>
void pooledColumnMoments(const ModelData<RealType>& data, int j, int b, const PooledRows* parents, double* rows,
                         double* ratio, double* pieces) {
	const PooledRows& p = data.getPooledRows();
	const auto& X = data.getX();
	const FormatType format = X.getFormatType(j);
	double count = 0.0, s1 = 0.0, s2 = 0.0;
	*pieces = 0.0;
	for (PieceIterator<RealType> it(X, j, parents); it; ++it) {
		*pieces += 1.0;
		const size_t i = it.index();
		const double x = static_cast<double>(it.value());
		for (size_t r = p.rowStart[i]; r < p.rowStart[i + 1]; ++r) {
			const double z = (b < 0) ? x : x * p.basis[static_cast<size_t>(p.intervalOf(i, r)) * p.basisColumns + b];
			if (z == 0.0 && b >= 0) continue;
			count += 1.0;
			s1 += z;
			s2 += z * z;
		}
	}
	*rows = (b < 0 && (format == DENSE || format == INTERCEPT)) ? static_cast<double>(p.rows()) : count;
	*ratio = (b < 0 && (format == INDICATOR || format == INTERCEPT)) ? 1.0 : ((s2 > 0.0) ? s1 / s2 : 1.0);
}

// sum (y - mean(y))^2 over every row; -1 if the outcomes are not available or there are fewer than 2 rows
double outcomeSumOfSquares(const AbstractModelData& data) {
	const auto* data64 = dynamic_cast<const ModelData<double>*>(&data);
	const auto* data32 = dynamic_cast<const ModelData<float>*>(&data);
	const size_t n = data.getNumberOfRows();
	if ((!data64 && !data32) || n < 2) {
		return -1.0;
	}
	double mean = 0.0;
	for (size_t i = 0; i < n; ++i) {
		mean += data64 ? data64->getYVectorRef()[i] : data32->getYVectorRef()[i];
	}
	mean /= static_cast<double>(n);
	double ss = 0.0;
	for (size_t i = 0; i < n; ++i) {
		const double d = (data64 ? data64->getYVectorRef()[i] : data32->getYVectorRef()[i]) - mean;
		ss += d * d;
	}
	return ss;
}

// Least squares (log likelihood -sum r^2): a kkt residual |g| / sqrt(h) has standard deviation sqrt(2) sigma for a
// residual standard deviation sigma; sd(y) bounds sigma and scales with y. 1 if y is constant
double leastSquaresKktScale(const AbstractModelData& data) {
	const double ss = outcomeSumOfSquares(data);
	if (ss < 0.0) {
		return 1.0;
	}
	const double scale = std::sqrt(2.0 * ss / static_cast<double>(data.getNumberOfRows() - 1));
	return (scale > 0.0 && std::isfinite(scale)) ? scale : 1.0;
}

// Least squares: the outcome's standard deviation over every row (with divisor n, as glmnet), the scale of the normal
// part of an elastic net prior. 1 if y is constant
double leastSquaresOutcomeSd(const AbstractModelData& data) {
	const double ss = outcomeSumOfSquares(data);
	if (ss < 0.0) {
		return 1.0;
	}
	const double sd = std::sqrt(ss / static_cast<double>(data.getNumberOfRows()));
	return (sd > 0.0 && std::isfinite(sd)) ? sd : 1.0;
}
} // namespace

using namespace std; // TODO Bad form

CyclicCoordinateDescent::CyclicCoordinateDescent(
			//ModelData* reader,
			const AbstractModelData& reader,
			AbstractModelSpecifics& specifics,
			priors::JointPriorPtr prior,
			loggers::ProgressLoggerPtr _logger,
			loggers::ErrorHandlerPtr _error
		) : privateModelSpecifics(nullptr), modelSpecifics(specifics), jointPrior(prior),
		 hXI(reader), // hXBeta(modelSpecifics.getXBeta()), hXBetaSave(modelSpecifics.getXBetaSave()), // TODO Remove
		 logger(_logger), error(_error) {
	N = hXI.getNumberOfPatients();
	K = hXI.getNumberOfRows();
	J = hXI.getNumberOfCovariates();

// 	hXI = reader;
	// hY = hXI.getYVector(); // TODO Delegate all data to ModelSpecifics
//	hOffs = reader->getOffsetVector();
	// hPid = hXI.getPidVector();

	//conditionId = hXI.getConditionId();

	updateCount = 0;
	likelihoodCount = 0;
	noiseLevel = NOISY;
	initialBound = 2.0;

	priorType = priors::NONE;

	init(hXI.getHasOffsetCovariate());
}

CyclicCoordinateDescent* CyclicCoordinateDescent::clone(ComputeDeviceArguments computeDevice) {
	return new (std::nothrow) CyclicCoordinateDescent(*this, computeDevice);
}

//template <typename T>
//struct GetType<T>;
CyclicCoordinateDescent::CyclicCoordinateDescent(const CyclicCoordinateDescent& copy, ComputeDeviceArguments computeDevice)
	: privateModelSpecifics(
			bsccs::unique_ptr<AbstractModelSpecifics>(
				copy.modelSpecifics.clone(computeDevice))), // deep copy
	  modelSpecifics(*privateModelSpecifics),
      jointPrior(copy.jointPrior), // swallow
      hXI(copy.hXI), // swallow
// 	  hXBeta(modelSpecifics.getXBeta()), hXBetaSave(modelSpecifics.getXBetaSave()), // TODO Remove
// 	  jointPrior(priors::JointPriorPtr(copy.jointPrior->clone())), // deep copy
	  logger(copy.logger), error(copy.error) {

	N = hXI.getNumberOfPatients();
	K = hXI.getNumberOfRows();
	J = hXI.getNumberOfCovariates();

	// hY = hXI.getYVector(); // TODO Delegate all data to ModelSpecifics
	// hPid = hXI.getPidVector();

	// conditionId = hXI.getConditionId();

	updateCount = 0;
	likelihoodCount = 0;
	noiseLevel = copy.noiseLevel;
	initialBound = copy.initialBound;

	priorType = copy.priorType;

	init(hXI.getHasOffsetCovariate());

	if (copy.hWeights.size() > 0) {

	    std::vector<double> buffer;
	    buffer.resize(copy.hWeights.size());
	    std::copy(std::begin(copy.hWeights), std::end(copy.hWeights), std::begin(buffer));

	    setWeights(buffer.data());
	    checkAllLazyFlags();
	}

	// ESK: Copy hWeights functionality for cWeights
	if (copy.cWeights.size() > 0) {

	    std::vector<double> buffer;
	    buffer.resize(copy.cWeights.size());
	    std::copy(std::begin(copy.cWeights), std::end(copy.cWeights), std::begin(buffer));

	    setCensorWeights(buffer.data());
	    checkAllLazyFlags();
	}

	// Copy over exisiting beta;
	bool allBetaZero = true;
	for (int j = 0; j < J; ++j) {
	    hBeta[j] = copy.hBeta[j];
	    if (copy.hBeta[j] != 0.0) allBetaZero = false;
	}
	xBetaKnown = allBetaZero;

	// Cold starts (resetBeta) in a clone must begin where the original's do, such as the intercept
	// at the log-odds of the outcome, and fixed coefficients stay fixed
	startingBeta = copy.startingBeta;
	fixBeta = copy.fixBeta;
	lowerBound = copy.lowerBound;
}

CyclicCoordinateDescent::~CyclicCoordinateDescent(void) {

//	free(hPid);
//	free(hNEvents);
//	free(hY);
//	free(hOffs);

//	free(hBeta);
//	free(hXBeta);
//	free(hXBetaSave);
//	free(hDelta);

// #ifdef TEST_ROW_INDEX
// 	for (int j = 0; j < J; ++j) {
// 		if (hXColumnRowIndicators[j]) {
// 			free(hXColumnRowIndicators[j]);
// 		}
// 	}
// 	free(hXColumnRowIndicators);
// #endif

//	free(hXjY);
//	free(offsExpXBeta);
//	free(xOffsExpXBeta);
//	free(denomPid);  // Nested in numerPid allocation
//	free(numerPid);
//	free(t1);

// #ifdef NO_FUSE
// 	free(wPid);
// #endif

// 	if (hWeights) {
// 		free(hWeights);
// 	}

#ifdef SPARSE_PRODUCT
// 	for (std::vector<std::vector<int>* >::iterator it = sparseIndices.begin();
// 			it != sparseIndices.end(); ++it) {
// 		if (*it) {
// 			delete *it;
// 		}
// 	}
#endif
}

void CyclicCoordinateDescent::setNoiseLevel(NoiseLevels noise) {
	noiseLevel = noise;
}

string CyclicCoordinateDescent::getPriorInfo() const {
	return jointPrior->getDescription();
}

void CyclicCoordinateDescent::setCrossValidationInfo(string info) {
    crossValidationInfo = info;
}

string CyclicCoordinateDescent::getCrossValidationInfo() const {
    return crossValidationInfo;
}

// void CyclicCoordinateDescent::setBootStrapInfo(string info) {
//     bootStrapInfo = info;
// }
//
// string CyclicCoordinateDescent::getBootStrapInfo() const {
//     return bootStrapInfo;
// }

void CyclicCoordinateDescent::setBootStrapInfo(const std::vector<double>& info) {
    bootStrapInfoVector = info;
}

const std::vector<double>& CyclicCoordinateDescent::getBootStrapInfo() const {
    return bootStrapInfoVector;
}

void CyclicCoordinateDescent::setPrior(priors::JointPriorPtr newPrior) {
    jointPrior = newPrior;
    jointPrior->setFirstCoefficient(hXI.getHasOffsetCovariate() ? 1 : 0); // an offset covariate has no prior
}

void CyclicCoordinateDescent::setInitialBound(double bound) {
    initialBound = bound;
}

void CyclicCoordinateDescent::resetBounds() {
	for (int j = 0; j < J; j++) {
		hDelta[j] = initialBound;
	}
	lastStep.assign(J, 0.0);
	flipCount.assign(J, 0);
}

void CyclicCoordinateDescent::init(bool offset) {

	// Set parameters and statistics space
	hDelta.resize(J, static_cast<double>(initialBound));
	hBeta.resize(J, static_cast<double>(0.0));

	// initialize starting betas to default value 0.0
	startingBeta.resize(J, static_cast<double>(0.0));

// 	hXBeta.resize(K, static_cast<double>(0.0));
// 	hXBetaSave.resize(K, static_cast<double>(0.0));

	fixBeta.resize(J, false);

	hWeights.resize(0);
    cWeights.resize(0); // ESK: For censor weights

	useCrossValidation = false;
	validWeights = false;
	separationCache.clear();
	profilePool.clear();
	sufficientStatisticsKnown = false;
	fisherInformationKnown = false;
	varianceKnown = false;
	if (offset) {
		hBeta[0] = static_cast<double>(1);
		startingBeta[0] = static_cast<double>(1);
		fixBeta[0] = true;
		xBetaKnown = false;
	} else {
		xBetaKnown = true; // all beta = 0 => xBeta = 0
	}
	doLogisticRegression = false;

	modelSpecifics.initialize(N, K, J,
                           //&hXI,
                           nullptr,
                           NULL, NULL, NULL,
			NULL, NULL,
			NULL, // hPid,
			NULL,
			NULL, NULL,
			NULL,
			NULL
		//	hY
			);

	usingGPU = modelSpecifics.isGPU();
	usingCUDA = modelSpecifics.isCUDA();
	resetBeta();
}

int CyclicCoordinateDescent::getAlignedLength(int N) {
	return (N / 16) * 16 + (N % 16 == 0 ? 0 : 16);
}

void CyclicCoordinateDescent::computeNEvents() {
	if (syncCV) {
		for (int i=0; i<syncCVFolds; i++) {
			modelSpecifics.setWeights(
					hWeightsPool[i].size() > 0 ? hWeightsPool[i].data() : nullptr,
							useCrossValidation, i);
		}
	} else {
		modelSpecifics.setHeldOutRowsUnused(heldOutRowsUnused);
		modelSpecifics.setWeights(
				hWeights.size() > 0 ? hWeights.data() : nullptr,
				cWeights.size() > 0 ? cWeights.data() : nullptr,
				useCrossValidation);
		if (foldPartition) {
			modelSpecifics.setFoldPartition(foldPartition, foldPartitionFold);
		}
	}
/*
	//modelSpecifics.setWeights(
	//	hWeights.size() > 0 ? hWeights.data() : nullptr,
	//	useCrossValidation);
	// ESK: My version to incorporate censor weights as well
	modelSpecifics.setWeights(
	    hWeights.size() > 0 ? hWeights.data() : nullptr,
	    cWeights.size() > 0 ? cWeights.data() : nullptr,
	    useCrossValidation);
*/
}

void CyclicCoordinateDescent::resetBeta(void) {

    auto start = hXI.getHasOffsetCovariate() ? 1 : 0;
    for (auto j = start; j < J; j++) {

    	// fixed coefficients keep their values, such as the one a profile likelihood holds
    	if (fixBeta[j]) {
    		continue;
    	}

    	// check if a non-zero starting beta is present
    	if (startingBeta[j] != 0.0) {
    		hBeta[j] = startingBeta[j];
    	} else {
    		hBeta[j] = 0.0;
    	}
    }
	if (usingGPU || usingCUDA) {
		modelSpecifics.resetBeta();
	}
	computeXBeta();
	sufficientStatisticsKnown = false;
}

void CyclicCoordinateDescent::logResults(const char* fileName, bool withASE) {

	ofstream outLog(fileName);
	if (!outLog) {
	    std::ostringstream stream;
		stream << "Unable to open log file: " << fileName;
		error->throwError(stream);
	}
	string sep(","); // TODO Make option

	outLog << "label"
			<< sep << "estimate"
			//<< sep << "score"
			;
	if (withASE) {
		outLog << sep << "ASE";
	}
	outLog << endl;

	for (int i = 0; i < J; i++) {
		outLog << hXI.getColumnLabel(i)
//				<< sep << conditionId
				<< sep << hBeta[i];
		if (withASE) {
			double ASE = sqrt(getAsymptoticVariance(i,i));
			outLog << sep << ASE;
		}
		outLog << endl;
	}
	outLog.flush();
	outLog.close();
}

// double CyclicCoordinateDescent::getPredictiveLogLikelihood(double* weights) {
//
//     xBetaKnown = false;
//
//     if (!xBetaKnown) {
//         computeXBeta();
//         xBetaKnown = true;
//         sufficientStatisticsKnown = false;
//     }
//
//     if (!sufficientStatisticsKnown) {
//         computeRemainingStatistics(true, 0); // TODO Remove index????
//         sufficientStatisticsKnown = true;
//     }
//
//     getDenominators();
//
//     return modelSpecifics.getPredictiveLogLikelihood(weights); // TODO Pass double
// }

double CyclicCoordinateDescent::getNewPredictiveLogLikelihood(double* weights) {

//     std::vector<double> savedWeights;
//
// 	if (weights != nullptr) {
// 	    savedWeights = hWeights; // Save original
// 	    setWeights(weights);
// 	    // modelSpecifics.setWeights(weights, true);
// 	}
//
// 	auto result = getLogLikelihood();
// 	// auto result = modelSpecifics.getPredictiveLogLikelihood(weights);
//
// 	if (weights != nullptr) {
// 	    setWeights(savedWeights.data());
// 	    // modelSpecifics.setWeights(savedWeights.data(), true);
// 	}
//
// 	return result;

    xBetaKnown = false;

    if (!xBetaKnown) {
        computeXBeta();
        xBetaKnown = true;
        sufficientStatisticsKnown = false;
    }

    if (!sufficientStatisticsKnown) {
        computeRemainingStatistics(true, 0); // TODO Remove index????
        sufficientStatisticsKnown = true;
    }

    getDenominators();

    return modelSpecifics.getPredictiveLogLikelihood(weights); // TODO Pass double
}

void CyclicCoordinateDescent::getPredictiveEstimates(double* y, double* weights) const {
	modelSpecifics.getPredictiveEstimates(y, weights);
}

int CyclicCoordinateDescent::getBetaSize(void) {
	return J;
}

int CyclicCoordinateDescent::getPredictionSize(void) const {
	return K;
}

bool CyclicCoordinateDescent::getIsRegularized(int i) const {
    return jointPrior->getIsRegularized(i);
}

double CyclicCoordinateDescent::getBeta(int i) {
	if (!sufficientStatisticsKnown) {
		computeRemainingStatistics(true, i);
	}
	return static_cast<double>(hBeta[i]);
}

bool CyclicCoordinateDescent::getFixedBeta(int i) {
	return fixBeta[i];
}

void CyclicCoordinateDescent::setFixedBeta(int i, bool value) {
	fixBeta[i] = value;
}

void CyclicCoordinateDescent::setLowerBounds(const std::vector<double>& bounds) {
	if (!bounds.empty() && bounds.size() != static_cast<size_t>(J)) {
		std::ostringstream stream;
		stream << "Must provide a lower bound for each coefficient (" << J << " expected, " << bounds.size() << " given)";
		error->throwError(stream);
	}
	bool any = false;
	for (double bound : bounds) {
		if (std::isnan(bound) || bound > 0.0) { // a positive bound would make the start at 0 infeasible (as glmnet)
			std::ostringstream stream;
			stream << "Lower bounds must be 0 or negative (-Inf for none)";
			error->throwError(stream);
		}
		any = any || std::isfinite(bound);
	}
	lowerBound = any ? bounds : std::vector<double>();
}

bool CyclicCoordinateDescent::anyLowerBound() const {
	for (size_t j = 0; j < lowerBound.size(); ++j) {
		if (!fixBeta[j] && std::isfinite(lowerBound[j])) return true;
	}
	return false;
}

priors::GradientHessian CyclicCoordinateDescent::kktResidual(int index, double gradient, double beta) const {
	if (!atLowerBound(index, beta)) {
		return jointPrior->getKktResidual(index, gradient, beta);
	}
	// At the bound the subdifferential is (-Inf, r], r the right derivative of -log likelihood - log prior: its
	// minimum-norm element is 0 when r >= 0 and r otherwise
	double precision = 0.0, lambda = 0.0;
	if (!jointPrior->getNewtonPenalty(index, &precision, &lambda)) {
		return priors::GradientHessian(NAN, 0.0);
	}
	const double right = gradient + precision * beta + (beta >= 0.0 ? lambda : -lambda);
	return priors::GradientHessian(std::max(-right, 0.0), precision); // (NaN stays NaN)
}

bool CyclicCoordinateDescent::isOptimalAtBounds() {
	checkAllLazyFlags();
	setOutcomeScale();
	for (int index = 0; index < J; ++index) {
		if (!fixBeta[index]) {
			if (useZeroCertificates && certifiedZero(index)) {
				countCertifiedZero(index);
				continue;
			}
			computeNumeratorForGradient(index);
			priors::GradientHessian gh;
			computeGradientAndHessian(index, &gh.first, &gh.second);
			if (std::isnan(gh.second)) {
				return false; // NaN curvature: do not mask POOR_BLR_STEP
			}
			gh.second = std::max(gh.second, 0.0); // a negative curvature is rounding (a step treats it as 0); keep the gradient
			const double rawDelta = boundedDelta(gh, index);
			const double scaled = scaledKktResidual(index, rawDelta, gh);
			if (std::isnan(scaled)) {
				if (heldAtZero(index, rawDelta)) continue;
				return false;
			}
			if (scaled > 1e-10) {
				return false;
			}
		}
	}
	return true;
}

void CyclicCoordinateDescent::checkAllLazyFlags(void) {
	if (!xBetaKnown) {
		computeXBeta();
		xBetaKnown = true;
		sufficientStatisticsKnown = false;
	}

	if (!validWeights) {
		computeNEvents();
		computeFixedTermsInLogLikelihood();
		computeFixedTermsInGradientAndHessian();
		validWeights = true;
	}

	if (!sufficientStatisticsKnown) {
		computeRemainingStatistics(true, 0); // TODO Check index?
		sufficientStatisticsKnown = true;
	}
}

double CyclicCoordinateDescent::getLogLikelihood(void) {

	checkAllLazyFlags();

	getDenominators();
	likelihoodCount += 1;

	return modelSpecifics.getLogLikelihood(useCrossValidation);
}

void CyclicCoordinateDescent::getDenominators() {
	// Do nothing
}

double convertVarianceToHyperparameter(double value) {
	return sqrt(2.0 / value);
}

double convertHyperparameterToVariance(double value) {
	return 2.0 / (value * value);
}

void CyclicCoordinateDescent::setHyperprior(int index, double value) {
    jointPrior->setVariance(index, value);
    if (usingGPU) {
		std::vector<double> varianceList = jointPrior->getVariance();
		std::vector<double> temp;
		temp.resize(J, 0.0);
		for (int i=0; i<J; i++) {
			int type = jointPrior->getPriorType(i);
			if (type == 1) {
				temp[i] = convertVarianceToHyperparameter(varianceList[0]);
			}
			if (type == 2) {
				temp[i] = varianceList[0];
			}
		}
		modelSpecifics.setPriorParams(temp);
    }
}

// TODO Depricate
void CyclicCoordinateDescent::setHyperprior(double value) {
	jointPrior->setVariance(0, value);
}

//Hierarchical Support
void CyclicCoordinateDescent::setClassHyperprior(double value) {
	jointPrior->setVariance(1,value);
}

std::vector<double> CyclicCoordinateDescent::getHyperprior(void) const {
	return jointPrior->getVariance();
}

void CyclicCoordinateDescent::makeDirty(void) {
	xBetaKnown = false;
	validWeights = false;
	sufficientStatisticsKnown = false;
}

void CyclicCoordinateDescent::setPriorType(int iPriorType) {
	if (iPriorType < priors::NONE || iPriorType > priors::NORMAL) {
	    std::ostringstream stream;
		stream << "Unknown prior type";
		error->throwError(stream);
	}
	priorType = iPriorType;
}

void CyclicCoordinateDescent::setBeta(const std::vector<double>& beta) {
	for (int j = 0; j < J; ++j) {
		hBeta[j] = beta[j]; // TODO Use std::copy
	}
	xBetaKnown = false;
	sufficientStatisticsKnown = false;
	fisherInformationKnown = false;
	varianceKnown = false;
}

void CyclicCoordinateDescent::getHBeta(void) {
	if (usingCUDA) {
		hBeta = modelSpecifics.getBeta();
	}
}

void CyclicCoordinateDescent::setHXBeta(void) {
	if (usingCUDA) {
		modelSpecifics.setHXBeta();
	}
}

void CyclicCoordinateDescent::setStartingBeta(const std::vector<double>& inStartingBeta) {
	// ToDo: This functionality could be merged into setBeta()
	for (int j = 0; j < J; ++j) {
		startingBeta[j] = inStartingBeta[j];
	}
}

void CyclicCoordinateDescent::setBeta(int i, double beta) {
#define PROCESS_IN_MS
#ifdef PROCESS_IN_MS
	double delta = beta - hBeta[i];
	updateXBeta(delta, i);
#else // Delay and then call computeSufficientStatistics
	SetBetaEntry entry(i, hBeta[i]);
	setBetaList.push_back(entry); // save old value and index
	hBeta[i] = beta;
	xBetaKnown = false;
#endif
	fisherInformationKnown = false;
	varianceKnown = false;
}

std::vector<double> CyclicCoordinateDescent::getWeights() {
    return hWeights; // Makes copy
}

std::vector<double> CyclicCoordinateDescent::getCensorWeights() {
    return cWeights; // Makes copy
}

void CyclicCoordinateDescent::setHeldOutRowsUnused(bool unused) {
	if (unused != heldOutRowsUnused) {
		heldOutRowsUnused = unused;
		validWeights = false;
		separationCache.clear();
		profilePool.clear();
	}
}

FoldPartitionPtr CyclicCoordinateDescent::makeFoldPartition(const std::vector<int>& segmentOfRow, int folds) const {
	return modelSpecifics.makeFoldPartition(segmentOfRow, folds);
}

void CyclicCoordinateDescent::setFoldPartition(FoldPartitionPtr partition, int fold) {
	foldPartition = partition;
	foldPartitionFold = fold;
	validWeights = false;
	separationCache.clear();
	profilePool.clear();
}

void CyclicCoordinateDescent::clearFoldPartition() {
	foldPartition.reset();
	foldPartitionFold = -1;
	modelSpecifics.setFoldPartition(nullptr, -1); // the fold fit falls back to its 0/1 weights
}

void CyclicCoordinateDescent::setWeights(double* iWeights) {

	heldOutRowsUnused = false;
	if (foldPartition) {
		clearFoldPartition();
	}

	if (iWeights == NULL) {
		if (hWeights.size() != 0) {
			hWeights.resize(0);
		}

		// Turn off weights
		useCrossValidation = false;
		validWeights = false;
		separationCache.clear();
		profilePool.clear();
		sufficientStatisticsKnown = false;
	} else {

		if (hWeights.size() < static_cast<size_t>(K)) {
			hWeights.resize(K); // = (double*) malloc(sizeof(double) * K);
		}
		for (int i = 0; i < K; ++i) {
			hWeights[i] = iWeights[i];
		}
		useCrossValidation = true;
		validWeights = false;
		separationCache.clear();
		profilePool.clear();
		sufficientStatisticsKnown = false;
	}
}

void CyclicCoordinateDescent::setCensorWeights(double* dWeights) {
    if (dWeights == NULL) {
        if (cWeights.size() != 0) {
            cWeights.resize(0);
        }
    } else {

        if (cWeights.size() != static_cast<size_t>(K)) {
            cWeights.resize(K);
        }
        for (int i = 0; i < K; ++i) {
            cWeights[i] = dWeights[i];
        }
    }
}

double CyclicCoordinateDescent::getLogPrior(void) {
	return jointPrior->logDensity(hBeta, *this);
}

double CyclicCoordinateDescent::getObjectiveFunction(int convergenceType) {
	if (convergenceType == GRADIENT) {
	    return modelSpecifics.getGradientObjective(useCrossValidation);
	} else
	if (convergenceType == MITTAL) {
		return getLogLikelihood();
	} else
	if (convergenceType == LANGE) {
		return getLogLikelihood() + getLogPrior();
	} else if (convergenceType == ONE_STEP) {
	    return 0.0;
	} else {
    	std::ostringstream stream;
    	stream << "Invalid convergence type: " << convergenceType;
    	error->throwError(stream);
    }
    return 0.0;
}

double CyclicCoordinateDescent::computeZhangOlesConvergenceCriterion(void) {
	double sumAbsDiffs = 0;
	double sumAbsResiduals = 0;

	auto& hXBeta = modelSpecifics.getXBeta();
	auto& hXBetaSave = modelSpecifics.getXBetaSave();

	setUpColumnRows();
	if (!subjectRows.empty()) { // plr: X beta by person-interval row, each with its subject's weight, as lr's rows
		size_t row = 0;
		for (int i = 0; i < K; i++) {
			const double weight = useCrossValidation ? hWeights[i] : 1.0;
			for (size_t r = 0; r < static_cast<size_t>(subjectRows[i]); ++r, ++row) {
				sumAbsDiffs += abs(hXBeta[row] - hXBetaSave[row]) * weight;
				sumAbsResiduals += abs(hXBeta[row]) * weight;
			}
		}
	} else if (useCrossValidation) {
		for (int i = 0; i < K; i++) {
			sumAbsDiffs += abs(hXBeta[i] - hXBetaSave[i]) * hWeights[i];
			sumAbsResiduals += abs(hXBeta[i]) * hWeights[i];
		}
	} else {
		for (int i = 0; i < K; i++) {
			sumAbsDiffs += abs(hXBeta[i] - hXBetaSave[i]);
			sumAbsResiduals += abs(hXBeta[i]);
		}
	}
	return sumAbsDiffs / (1.0 + sumAbsResiduals);
}

void CyclicCoordinateDescent::saveXBeta(void) {
    modelSpecifics.saveXBeta();
	// memcpy(hXBetaSave.data(), hXBeta.data(), K * sizeof(double));
}

void CyclicCoordinateDescent::update(const ModeFindingArguments& arguments) {

	auto maxIterations = arguments.maxIterations;
	auto convergenceType = arguments.convergenceType;
	auto epsilon = arguments.tolerance;
	const int maxCount = arguments.maxBoundCount;
	auto algorthmType = arguments.algorithmType;

	// Second-order paths (Newton plan 2.10): an ineligible fit errors when "gap" or "newton" was asked for, and
	// runs the fitter's previous criterion on CCD when "auto" + "gap" came from the defaults
	convergenceReport = ConvergenceReport();
	// Lower bounds (setLowerBounds()): coordinate descent only, on priors whose one-sided kkt residual is known; a start
	// below a bound (given, or left by an earlier fit) starts at the bound
	const bool bounded = anyLowerBound();
	if (bounded) {
		std::ostringstream stream;
		if (usingGPU || usingCUDA || syncCV) {
			stream << "Lower bounds need the CPU, without synchronized cross-validation folds";
		} else if (algorthmType == AlgorithmType::MM && convergenceType == GAP) { // (MM keeps no step decreases to estimate from)
			stream << "The \"gap\" criterion with lower bounds needs coordinate descent (algorithm \"auto\" or \"ccd\")";
		} else if (algorthmType == AlgorithmType::NEWTON) {
			stream << "Newton steps are not available with lower bounds; use algorithm \"auto\" or \"ccd\"";
		} else if (arguments.useKktSwindle) {
			stream << "The kkt swindle is not available with lower bounds";
		}
		for (int j = 0; j < J && stream.tellp() == 0; ++j) {
			double precision = 0.0, lambda = 0.0;
			if (!fixBeta[j] && std::isfinite(lowerBound[j]) && !jointPrior->getNewtonPenalty(j, &precision, &lambda)) {
				stream << "Lower bounds need a normal, Laplace, elastic net or no prior on the bounded coefficients";
			}
		}
		if (stream.tellp() != 0) {
			error->throwError(stream);
		}
	}
	// (fixed coefficients keep their value, whatever their bound: profiles fix a coefficient on both sides of its estimate)
	auto projectOntoBounds = [this, bounded]() {
		for (int j = 0; j < J && bounded; ++j) {
			if (!fixBeta[j] && hBeta[j] < lowerBound[j]) {
				hBeta[j] = lowerBound[j];
				xBetaKnown = false;
			}
		}
	};
	projectOntoBounds();
	if (convergenceType == GAP || algorthmType == AlgorithmType::AUTO || algorthmType == AlgorithmType::NEWTON) {
		std::string reason = secondOrderIneligibility();
		if (reason.empty() && arguments.useKktSwindle) {
			reason = "the kkt swindle is on";
		}
		if (!reason.empty()) {
			if (arguments.fallbackConvergenceType >= 0 && algorthmType != AlgorithmType::NEWTON) {
				convergenceType = arguments.fallbackConvergenceType;
				epsilon = arguments.fallbackTolerance;
				maxIterations = arguments.fallbackMaxIterations;
				algorthmType = AlgorithmType::CCD;
				convergenceReport.present = true;
				convergenceReport.algorithm = "ccd";
				convergenceReport.ineligible = reason;
			} else {
				std::ostringstream stream;
				stream << "Newton steps and the \"gap\" criterion are not available for this fit: " << reason;
				error->throwError(stream);
			}
		}
	}
	const bool doItAll = arguments.doItAll;
	const int qnQ = 0;

	initialBound = arguments.initialBound;
	// "auto" runs the kkt-guided coordinate descent without L1 penalties, under lower bounds (no Newton steps), and on
	// wide logistic cross-validation search folds with L1 penalties (where active-set cycling skips the mostly-zero
	// coordinates and default folds stop at the kkt fold tolerance instead of certifying a gap, while still switching to
	// prox-Newton if coordinate descent stalls). Final fits, prediction refits, explicit fold criteria, narrow models
	// (activeSetEvery == 0), and default plr keep the Newton-first path; an explicit "ccd" with "gap" is kkt-guided
	// whatever the priors
	bool anyL1 = false;
	for (int j = 0; j < J && !anyL1; ++j) {
		double precision = 0.0, lambda = 0.0;
		anyL1 = !fixBeta[j] && jointPrior->getNewtonPenalty(j, &precision, &lambda) && lambda > 0.0;
	}
	const bool l1DefaultCvFold = anyL1 && arguments.fallbackConvergenceType >= 0 &&
		arguments.certificationBudget == 0.0 && arguments.activeSetEvery > 0 &&
		(hXI.getModelType() == ModelType::LOGISTIC ||
		 (hXI.getModelType() == ModelType::POOLED_LOGISTIC && arguments.lrCostModel));
	kktGuided = convergenceType == GAP &&
		(algorthmType == AlgorithmType::CCD || (algorthmType == AlgorithmType::AUTO && (!anyL1 || bounded || l1DefaultCvFold))) &&
		(hXI.getModelType() == ModelType::LOGISTIC || hXI.getModelType() == ModelType::POOLED_LOGISTIC) && !usingGPU && !usingCUDA && !syncCV && !(profileActive && !bounded);
	// Active-set cycling relies on full sweeps for its stop tests: those of the kkt criterion, or those of the kkt-guided
	// "gap" path (findModeGap(), which decides only after full sweeps; logistic cycles are serial whatever the threads).
	// Other criteria and models sweep every cycle (cross-validation fold fits may use another criterion than the fit)
	activeSetEvery = (convergenceType == KKT || kktGuided) ? arguments.activeSetEvery : 0;
	activeSetThreshold = arguments.activeSetThreshold;
	newtonMemoryBudget = arguments.newtonMemoryBudget;
	lrCostModel = arguments.lrCostModel;
	modelSpecifics.setLrCostModel(lrCostModel);
	// (a negative budget: "gap" given for these fits, e.g. cross-validation folds with their own criterion, certifies)
	gapFromDefaults = convergenceType == GAP && algorthmType == AlgorithmType::AUTO &&
		arguments.fallbackConvergenceType >= 0 && arguments.certificationBudget >= 0.0;
	if (bounded && algorthmType == AlgorithmType::AUTO) {
		algorthmType = AlgorithmType::CCD; // no Newton steps: they would need a projected (box-constrained) Newton
	}
	kktGuidedTolerance = arguments.kktGuidedTolerance;
	certificationBudget = arguments.certificationBudget;
	adaptiveIntercept = (convergenceType == KKT || kktGuided) && arguments.adaptiveIntercept; // its floor is a kkt tolerance
	minIterations = arguments.minIterations;
	shuffleCoordinates = (arguments.shuffleCoordinates || kktGuided) && (hXI.getModelType() == ModelType::LOGISTIC || hXI.getModelType() == ModelType::POOLED_LOGISTIC) && !usingGPU && !usingCUDA &&
		!syncCV && algorthmType != AlgorithmType::MM;
	if (shuffleCoordinates) { // every penalized free coordinate has a normal prior (and there is one), and there are many
		bool anyNormal = false;
		int free = 0;
		for (int j = 0; j < J; ++j) free += fixBeta[j] ? 0 : 1;
		// (with few free coordinates, e.g. refits on a small support, the cyclic order was as fast or faster: 52 against 112
		// cycles on a 20-column refit; the shuffled order pays off on wide designs with nested columns)
		shuffleCoordinates = free >= shuffleMinCovariates;
		for (int j = 0; j < J && shuffleCoordinates; ++j) {
			double precision = 0.0, lambda = 0.0;
			if (fixBeta[j]) continue;
			if (!jointPrior->getNewtonPenalty(j, &precision, &lambda)) { shuffleCoordinates = false; break; }
			if (lambda != 0.0) shuffleCoordinates = false;
			anyNormal = anyNormal || precision > 0.0;
		}
		shuffleCoordinates = shuffleCoordinates && anyNormal;
	}

	int count = 0;
	bool done = false;

	// Exact-duplicate columns (2.8, D6): each group fits as one coordinate, its total on the representative, through a
	// prior that is exact for the group; the members stay fixed at 0 until the write-back below
	aliasGroups.clear();
	priors::JointPriorPtr unmergedPrior = jointPrior;
	// (plr: columns equal in X and in their time-basis column, so equal on the person-interval rows, as lr on the
	// expanded rows finds them). Not under lower bounds: a group's prior and bound would have to combine its members'
	// (and coordinate descent does without the merge)
	if (arguments.mergeDuplicates && !bounded && !arguments.useKktSwindle && !syncCV && !usingGPU && !usingCUDA) {
		findAliasGroups();
		if (!aliasGroups.empty()) {
			std::vector<int> groupSize(J, 1);
			for (const auto& group : aliasGroups) {
				double total = 0.0;
				for (int j : group) {
					total += hBeta[j];
				}
				groupSize[group[0]] = static_cast<int>(group.size());
				hBeta[group[0]] = total; // the same x'beta: the columns are identical
				for (size_t m = 1; m < group.size(); ++m) {
					hBeta[group[m]] = 0.0;
					fixBeta[group[m]] = true;
				}
			}
			jointPrior = bsccs::make_shared<priors::AliasedJointPrior>(unmergedPrior, groupSize);
			if (aliasOnRowsInUse && (!heldOutRowsUnused || hXI.getModelType() == ModelType::POOLED_LOGISTIC)) {
				xBetaKnown = false; // the members differ on the rows of weight 0, which are kept up to date
			}
		}
	}

	findDivergentCoefficients(); // data-only: separated unpenalized coefficients (D5)

	// Divergent coefficients are pinned at their limit for the fit (2.7: "profiled out at their limit"): the
	// others are then estimated as the coefficient goes to +/-Inf, and none overflows
	for (int j : divergentCoefficients) {
		hBeta[j] = divergentDirection[j] * divergentLimit(j);
		fixBeta[j] = true;
		xBetaKnown = false;
	}

	if (syncCV) {
		donePool.resize(syncCVFolds);
		for (int i=0; i<syncCVFolds; i++) {
			donePool[i] = false;
		}
		if (usingGPU) modelSpecifics.updateDoneFolds(donePool);
	}
//	for (int i=0; i<J; i++) {
//		fixBeta[i] = false;
//	}


	while (!done) {
 	    if (arguments.useKktSwindle && jointPrior->getSupportsKktSwindle()) {
		    const std::vector<bool> givenFixBeta = fixBeta; // the swindle's rounds overwrite it, and a round can throw
		    try {
			    kktSwindle(arguments);
		    } catch (...) {
			    fixBeta = givenFixBeta;
			    throw;
		    }
	    } else {
		    findMode(maxIterations, convergenceType, epsilon, algorthmType, qnQ, doItAll);
	    }
	    ++count;

	    if (lastReturnFlag == ILLCONDITIONED && count < maxCount && divergentCoefficients.empty()) {
	        // Reset beta and shrink bounding box
	        initialBound /= 10.0;
            resetBeta();
            projectOntoBounds(); // (the start may be below a bound)
	    } else {
	        done = true;
	    }
	}
	minIterations = 0;
	for (int j : divergentCoefficients) {
		fixBeta[j] = false;
	}

	// Write the merged groups back: groups with a quadratic part (Normal, elastic net) split equally (the unique MAP),
	// Laplace and flat groups keep all mass on the representative. Groups found on the rows with positive weight split
	// equally whatever the prior: their columns differ on the rows of weight 0 (a fold's held-out rows), whose
	// predictions would otherwise depend on which column comes first; the fit's objective is the same for every split
	if (!aliasGroups.empty()) {
		jointPrior = unmergedPrior;
		if (aliasOnRowsInUse && (!heldOutRowsUnused || hXI.getModelType() == ModelType::POOLED_LOGISTIC)) {
			xBetaKnown = false; // (plr keeps every subject up to date)
		}
		for (const auto& group : aliasGroups) {
			double precision = 0.0, lambda = 0.0;
			const bool split = (jointPrior->getNewtonPenalty(group[0], &precision, &lambda) && precision > 0.0) ||
				aliasOnRowsInUse;
			const double total = hBeta[group[0]];
			for (size_t m = 0; m < group.size(); ++m) {
				if (m > 0) {
					fixBeta[group[m]] = false;
				}
				hBeta[group[m]] = split ? total / static_cast<double>(group.size()) : (m == 0 ? total : 0.0);
			}
		}
	}

	// D5: with a prior "none" on every free coefficient, a separated fit is ILLCONDITIONED; otherwise it has the flag of
	// the fit of the other coefficients.
	// Either way the divergent coefficients stay at their limit, so the state, the log likelihood, the other
	// coefficients' intervals and profiles are those of the limit, and the divergent coefficients are reported.
	// A fold fit of the cross-validation search is treated as one with a prior, so that it is scored at the limit: with
	// a prior on no free coefficient the rule would fail every separated fold, though the variance changes none of them
	if (!divergentCoefficients.empty() && !syncCV) {
		bool allNone = true;
		for (int j = 0; j < J && allNone; ++j) {
			double precision = 0.0;
			allNone = fixBeta[j] || (jointPrior->getNormalPrecision(j, &precision) && precision == 0.0);
		}
		if (allNone && !arguments.crossValidationFold) {
			lastReturnFlag = ILLCONDITIONED;
		}
	}
}

int CyclicCoordinateDescent::getDivergentSide(int j) const {
	// a fit sets a divergent coefficient to exactly its signed limit, and refits of other coefficients set it there again
	const double beta = hBeta[j];
	return (beta != 0.0 && std::abs(beta) == divergentLimit(j)) ? (beta > 0.0 ? 1 : -1) : 0;
}

double CyclicCoordinateDescent::divergentLimit(int j) const {
	// 40 over the column's smallest spacing between distinct values (0 included when it has zeros) puts the
	// likelihood at its limit to machine precision; |x beta| <= 600 keeps exp() finite
	auto fromValues = [](std::vector<double>& values) {
		double largest = 0.0;
		for (double value : values) {
			largest = std::max(largest, std::abs(value));
		}
		std::sort(values.begin(), values.end());
		values.erase(std::unique(values.begin(), values.end()), values.end());
		double spacing = std::numeric_limits<double>::infinity();
		for (size_t i = 1; i < values.size(); ++i) {
			spacing = std::min(spacing, values[i] - values[i - 1]);
		}
		if (!(largest > 0.0) || !std::isfinite(spacing)) {
			return 40.0;
		}
		return std::min(40.0 / spacing, 600.0 / largest);
	};
	auto limit = [&](const auto& X) {
		std::vector<double> values;
		size_t entries = 0;
		for (GenericIterator<typename std::decay<decltype(*X.getDataVector(j))>::type> it(X, j); it; ++it) {
			values.push_back(static_cast<double>(it.value()));
			++entries;
		}
		if (entries < X.getNumberOfRows()) {
			values.push_back(0.0);
		}
		return fromValues(values);
	};
	std::vector<double> values;
	if (modelSpecifics.likelihoodColumnValues(j, values)) {
		return fromValues(values);
	}
	if (const auto* data64 = dynamic_cast<const ModelData<double>*>(&hXI)) {
		return limit(data64->getX());
	} else if (const auto* data32 = dynamic_cast<const ModelData<float>*>(&hXI)) {
		return limit(data32->getX());
	}
	return 40.0;
}

void CyclicCoordinateDescent::findAliasGroups() {

	// A fit with weights (a cross-validation fold, or weights given by the user) of a model whose rows enter the
	// likelihood independently uses only the rows with positive weight: columns equal on those rows are duplicates for
	// it, though they differ on the rows of weight 0 (useCrossValidation means that weights are set). Not in stratified
	// and survival models, whose rows of weight 0 can still enter a stratum's or risk set's denominator. Other fits
	// compare whole columns, hashed once (the data do not change)
	std::vector<char> inUse;
	size_t rowsInUse = static_cast<size_t>(K);
	aliasOnRowsInUse = false;
	const ModelType model = hXI.getModelType();
	// (plr: a subject's weight is that of each of its person-interval rows, which enter independently)
	const bool independentRows = model == ModelType::LOGISTIC || model == ModelType::POISSON || model == ModelType::NORMAL ||
		model == ModelType::POOLED_LOGISTIC;
	if (useCrossValidation && independentRows && hWeights.size() >= static_cast<size_t>(K)) {
		inUse.assign(K, 0);
		rowsInUse = 0;
		for (int k = 0; k < K; ++k) {
			inUse[k] = hWeights[k] > 0.0;
			rowsInUse += inUse[k] ? 1 : 0;
		}
		aliasOnRowsInUse = rowsInUse < static_cast<size_t>(K);
		if (!aliasOnRowsInUse) inUse.clear(); // all rows: the same key as a fit without weights
	}
	const bool masked = aliasOnRowsInUse;
	auto used = [&](int k) { return !masked || inUse[k]; };
	// plr: the time-basis column each column multiplies (0: none); equal columns of X with different ones differ on the
	// person-interval rows
	std::vector<int> slot(J, 0);
	// plr with parents: a parent column's entry stands for its parent's subjects, so a parent column and a subject
	// column that are equal on the subjects are duplicates: parent columns are compared on those subjects
	const PooledRows* parentRows = nullptr;
	std::vector<char> parentColumn;
	if (model == ModelType::POOLED_LOGISTIC) {
		auto slots = [&](const auto& data) {
			for (const auto& column : data.getPooledRows().timeColumns) {
				slot[data.getColumnIndex(column.first)] = column.second + 1;
			}
			if (data.getPooledRows().hasParents()) {
				parentRows = &data.getPooledRows();
				parentColumn = data.pooledParentColumns();
			}
		};
		if (const auto* data64 = dynamic_cast<const ModelData<double>*>(&hXI)) {
			slots(*data64);
		} else if (const auto* data32 = dynamic_cast<const ModelData<float>*>(&hXI)) {
			slots(*data32);
		}
	}

	// Hash each column's (format, rows, values) on the rows in use, but only columns that share their format, number of
	// entries and first and last rows with another (a duplicate must); equal hashes are compared entry by entry
	auto parentsOf = [&](int j) { return (parentRows && parentColumn[j]) ? parentRows : nullptr; };
	auto hashColumns = [&](const auto& X, std::vector<uint64_t>& hashes) {
		using Real = typename std::decay<decltype(*X.getDataVector(0))>::type;
		hashes.assign(J, 0);
		typedef std::tuple<int, size_t, int, int> Shape;
		auto shape = [&](int j) {
			const FormatType format = X.getFormatType(j);
			if (format == DENSE || format == INTERCEPT) {
				return std::make_tuple(static_cast<int>(format), rowsInUse, -1, -1);
			}
			if (parentsOf(j)) { // on the subjects of its entries (in use)
				size_t n = 0;
				int first = -1, last = -1;
				if (!masked) { // from its stored entries: each stands for its parent's subjects
					const size_t count = X.getNumberOfEntries(j);
					const int* rows = X.getCompressedColumnVector(j);
					for (size_t e = 0; e < count; ++e) n += parentRows->parentEnd(rows[e]) - rows[e];
					return std::make_tuple(static_cast<int>(format), n, count ? rows[0] : -1,
					                       count ? static_cast<int>(parentRows->parentEnd(rows[count - 1])) - 1 : -1);
				}
				for (PieceIterator<Real> it(X, j, parentsOf(j)); it; ++it) {
					if (used(it.index())) {
						if (n++ == 0) first = it.index();
						last = it.index();
					}
				}
				return std::make_tuple(static_cast<int>(format), n, first, last);
			}
			const size_t count = X.getNumberOfEntries(j);
			const int* rows = X.getCompressedColumnVector(j);
			if (!masked) {
				return std::make_tuple(static_cast<int>(format), count, count ? rows[0] : -1, count ? rows[count - 1] : -1);
			}
			size_t n = 0;
			int first = -1, last = -1;
			for (size_t e = 0; e < count; ++e) {
				if (inUse[rows[e]]) {
					if (n++ == 0) first = rows[e];
					last = rows[e];
				}
			}
			return std::make_tuple(static_cast<int>(format), n, first, last);
		};
		// sorted, not a map: no allocation per column; by time-basis column too (duplicates share it)
		std::vector<std::pair<std::pair<int, Shape>, int>> shapes(J);
		for (int j = 0; j < J; ++j) {
			shapes[j] = std::make_pair(std::make_pair(slot[j], shape(j)), j);
		}
		std::sort(shapes.begin(), shapes.end());
		std::vector<char> shared(J, 0);
		for (int a = 0; a + 1 < J; ++a) { // a column without entries on the rows in use is no one's duplicate
			if (shapes[a].first == shapes[a + 1].first && std::get<1>(shapes[a].first.second) > 0) {
				shared[shapes[a].second] = shared[shapes[a + 1].second] = 1;
			}
		}
		for (int j = 0; j < J; ++j) {
			if (!shared[j]) {
				hashes[j] = static_cast<uint64_t>(j) + 1; // unique: no duplicate possible
				continue;
			}
			// raw arrays, not the generic iterator: the rows of sparse and indicator columns, the values of dense and
			// sparse ones (a multiply-xorshift per word)
			const FormatType format = X.getFormatType(j);
			uint64_t h = 1469598103934665603ULL ^ static_cast<uint64_t>(format);
			auto mix = [&h](uint64_t v) { h = (h ^ v) * 0x9E3779B97F4A7C15ULL; h ^= h >> 29; };
			auto mixValue = [&mix](double value) {
				uint64_t bits;
				std::memcpy(&bits, &value, sizeof(bits));
				mix(bits);
			};
			if (parentsOf(j)) { // sparse or indicator: the same two passes on the subjects of its entries
				for (PieceIterator<Real> it(X, j, parentsOf(j)); it; ++it) {
					if (used(it.index())) mix(static_cast<uint64_t>(it.index()));
				}
				if (format == SPARSE) {
					for (PieceIterator<Real> it(X, j, parentsOf(j)); it; ++it) {
						if (used(it.index())) mixValue(static_cast<double>(it.value()));
					}
				}
				hashes[j] = h | (1ULL << 63);
				continue;
			}
			if (format == SPARSE || format == INDICATOR) {
				const int* rows = X.getCompressedColumnVector(j);
				const size_t count = X.getNumberOfEntries(j);
				for (size_t e = 0; e < count; ++e) {
					if (used(rows[e])) mix(static_cast<uint64_t>(rows[e]));
				}
			}
			if (format == SPARSE || format == DENSE) {
				const auto* values = X.getDataVector(j);
				const size_t count = (format == DENSE) ? static_cast<size_t>(K) : X.getNumberOfEntries(j);
				const int* valueRows = (format == SPARSE) ? X.getCompressedColumnVector(j) : nullptr;
				for (size_t e = 0; e < count; ++e) {
					if (!used(valueRows ? valueRows[e] : static_cast<int>(e))) continue;
					mixValue(static_cast<double>(values[e]));
				}
			}
			hashes[j] = h | (1ULL << 63); // the top bit marks a hashed column, apart from the unique tags above
		}
	};
	auto same = [&](const auto& X, int a, int b) {
		using Real = typename std::decay<decltype(*X.getDataVector(a))>::type;
		PieceIterator<Real> i(X, a, parentsOf(a)), k(X, b, parentsOf(b));
		auto skip = [&](PieceIterator<Real>& it) { while (it && !used(it.index())) ++it; };
		for (skip(i), skip(k); i && k; ++i, ++k, skip(i), skip(k)) {
			if (i.index() != k.index() || i.value() != k.value()) {
				return false;
			}
		}
		return !i && !k;
	};
	auto samePrior = [&](int a, int b) { // the same Normal, Laplace, elastic-net or flat penalty
		double pa = 0.0, la = 0.0, pb = 0.0, lb = 0.0;
		return jointPrior->getNewtonPenalty(a, &pa, &la) && jointPrior->getNewtonPenalty(b, &pb, &lb) &&
			pa == pb && la == lb;
	};
	// Groups found on the rows with positive weight hold penalized columns only: a flat group's total can diverge
	// (separation), and its limit is set over all rows (divergentLimit), where the members differ
	auto penalized = [&](int j) {
		double p = 0.0, l = 0.0;
		return jointPrior->getNewtonPenalty(j, &p, &l) && (p > 0.0 || l > 0.0);
	};
	auto group = [&](const auto& X) {
		// hashed once per set of rows in use (the folds of a cross-validation repeat at every variance; all rows have
		// an empty inUse)
		auto hit = std::find_if(maskedColumnHashes.begin(), maskedColumnHashes.end(),
		                        [&](const std::pair<std::vector<char>, std::vector<uint64_t>>& e) { return e.first == inUse; });
		if (hit == maskedColumnHashes.end()) {
			if (maskedColumnHashes.size() >= 64) maskedColumnHashes.clear();
			maskedColumnHashes.emplace_back(inUse, std::vector<uint64_t>());
			hit = maskedColumnHashes.end() - 1;
			hashColumns(X, hit->second);
		}
		const std::vector<uint64_t>& hashes = hit->second;
		std::vector<std::pair<uint64_t, int>> candidates; // hashed (shared-shape) free columns, sorted by hash
		for (int j = 0; j < J; ++j) {
			if (!fixBeta[j] && (hashes[j] >> 63) && (!masked || penalized(j))) {
				candidates.emplace_back(hashes[j], j);
			}
		}
		std::sort(candidates.begin(), candidates.end());
		for (size_t begin = 0; begin < candidates.size(); ) {
			size_t end = begin + 1;
			while (end < candidates.size() && candidates[end].first == candidates[begin].first) ++end;
			std::vector<int> columns;
			for (size_t c = begin; c < end; ++c) columns.push_back(candidates[c].second);
			begin = end;
			if (columns.size() < 2) continue;
			std::vector<bool> used(columns.size(), false);
			for (size_t a = 0; a < columns.size(); ++a) {
				if (used[a]) continue;
				std::vector<int> members{columns[a]};
				for (size_t b = a + 1; b < columns.size(); ++b) {
					if (!used[b] && X.getFormatType(columns[a]) == X.getFormatType(columns[b]) &&
							slot[columns[a]] == slot[columns[b]] &&
							samePrior(columns[a], columns[b]) && same(X, columns[a], columns[b])) { // the cheap test first
						members.push_back(columns[b]);
						used[b] = true;
					}
				}
				if (members.size() > 1) {
					aliasGroups.push_back(members);
				}
			}
		}
		std::sort(aliasGroups.begin(), aliasGroups.end());
	};
	if (const auto* data64 = dynamic_cast<const ModelData<double>*>(&hXI)) {
		group(data64->getX());
	} else if (const auto* data32 = dynamic_cast<const ModelData<float>*>(&hXI)) {
		group(data32->getX());
	}
}

void CyclicCoordinateDescent::findDivergentCoefficients() {

	divergentDirection.assign(J, 0);
	divergentCoefficients.clear();
	std::vector<int> columns; // free coefficients without a prior
	for (int j = 0; j < J; ++j) {
		double precision = 0.0;
		if (!fixBeta[j] && jointPrior->getNormalPrecision(j, &precision) && precision == 0.0) {
			columns.push_back(j);
		}
	}
	if (columns.empty() || usingGPU || usingCUDA || syncCV) {
		return;
	}
	if (!validWeights) { // the event sums the engine compares with
		computeNEvents();
		computeFixedTermsInLogLikelihood();
		computeFixedTermsInGradientAndHessian();
		validWeights = true;
	}
	// Directions depend only on the data and the weights: cached per column until the weights change (profile
	// and confint refits fix one column at a time)
	if (separationCache.size() != static_cast<size_t>(J)) {
		separationCache.assign(J, 2);
	}
	std::vector<int> all;
	all.swap(columns);
	for (int j : all) {
		if (separationCache[j] == 2) {
			columns.push_back(j);
		}
	}
	std::vector<int> direction;
	if (columns.empty()) {
		// every column cached
	} else if (!modelSpecifics.separationDirections(columns, direction)) {
		direction.assign(columns.size(), 0);
		if (hXI.getModelType() == ModelType::LOGISTIC) {
			// d l / d beta_j = sum_k x_kj (y_k - p_k): one-signed when every row with x_kj != 0 has y_k = 1 exactly
			// where x_kj > 0 (+Inf), or y_k = 0 exactly where x_kj > 0 (-Inf)
			auto separation = [&](const auto& data) {
				const auto& y = data.getYVectorRef();
				for (size_t c = 0; c < columns.size(); ++c) {
					bool up = true, down = true, any = false;
					for (GenericIterator<typename std::decay<decltype(y[0])>::type> it(data.getX(), columns[c]); it && (up || down); ++it) {
						const int k = it.index();
						if (it.value() == 0 || (useCrossValidation && static_cast<size_t>(k) < hWeights.size() && hWeights[k] <= 0.0)) {
							continue;
						}
						any = true;
						const bool positive = it.value() > 0;
						const bool event = y[k] != 0;
						up = up && (positive == event);
						down = down && (positive != event);
					}
					direction[c] = !any ? 0 : (up ? 1 : (down ? -1 : 0));
				}
			};
			if (const auto* data64 = dynamic_cast<const ModelData<double>*>(&hXI)) {
				separation(*data64);
			} else if (const auto* data32 = dynamic_cast<const ModelData<float>*>(&hXI)) {
				separation(*data32);
			}
		}
	}
	for (size_t c = 0; c < columns.size(); ++c) {
		separationCache[columns[c]] = static_cast<signed char>(direction[c]);
	}
	for (int j : all) {
		// (a coefficient separated towards -Inf stops at its lower bound: not divergent)
		if (separationCache[j] != 0 && !(separationCache[j] < 0 && !lowerBound.empty() && std::isfinite(lowerBound[j]))) {
			divergentDirection[j] = separationCache[j];
			divergentCoefficients.push_back(j);
		}
	}
}

typedef std::tuple<
	int,    // index
	double, // gradient
	bool    // force active
> ScoreTuple;

template <typename Iterator>
void CyclicCoordinateDescent::findMode(Iterator begin, Iterator end,
		const int maxIterations, const int convergenceType, const double epsilon,
		const AlgorithmType algorithmType, const int qnQ, const bool doItAll) {

	std::fill(fixBeta.begin(), fixBeta.end(), true);
 	std::for_each(begin, end, [this] (ScoreTuple& tuple) {
 		fixBeta[std::get<0>(tuple)] = false;
 	});
	findMode(maxIterations, convergenceType, epsilon, algorithmType, qnQ, doItAll);
    // fixBeta is no longer valid
}

void CyclicCoordinateDescent::kktSwindle(const ModeFindingArguments& arguments) {

	const auto maxIterations = arguments.maxIterations;
	const auto convergenceType = arguments.convergenceType;
	const auto epsilon = arguments.tolerance;
	const auto algorithmType = arguments.algorithmType;
	const auto doItAll = arguments.doItAll;
	const int qnQ = 0;

	// Make sure internal state is up-to-date
	checkAllLazyFlags();


	std::list<ScoreTuple> activeSet;
	std::list<ScoreTuple> inactiveSet;
	std::list<int> excludeSet;

	// Initialize sets
	int intercept = -1;
	if (hXI.getHasInterceptCovariate()) {
		intercept = hXI.getHasOffsetCovariate() ? 1 : 0;
	}

	for (int index = 0; index < J; ++index) {
		if (fixBeta[index]) {
			excludeSet.push_back(index);
		} else {
			if (index == intercept || // Always place intercept into active set
                !jointPrior->getSupportsKktSwindle(index)) {
// 				activeSet.push_back(index);
				activeSet.push_back(std::make_tuple(index, 0.0, true));
			} else {
				inactiveSet.push_back(std::make_tuple(index, 0.0, false));
			}
		}
	}

	bool done = false;
	int swindleIterationCount = 1;

//	int initialActiveSize = activeSet.size();
	// int perPassSize = arguments.swindleMultipler;

	while (!done) {

		if (noiseLevel >= QUIET) {
			std::ostringstream stream;
			stream << "\nKKT Swindle count " << swindleIterationCount << ", activeSet size =  " << activeSet.size();
			logger->writeLine(stream);
		}

		// Enforce all beta[inactiveSet] = 0
		for (auto& inactive : inactiveSet) {
			if (getBeta(std::get<0>(inactive)) != 0.0) { // Touch only if necessary
				setBeta(std::get<0>(inactive), 0.0);
			}
		}

		double updateTime = 0.0;
		lastReturnFlag = SUCCESS;
		if (activeSet.size() > 0) { // find initial mode
			auto start = bsccs::chrono::steady_clock::now();

			findMode(begin(activeSet), end(activeSet), maxIterations, convergenceType, epsilon,
            algorithmType, qnQ, doItAll);

			auto end = bsccs::chrono::steady_clock::now();
			bsccs::chrono::duration<double> elapsed_seconds = end-start;
			updateTime = elapsed_seconds.count();
		}

		if (noiseLevel >= QUIET) {
			std::ostringstream stream;
			stream << "update time: " << updateTime << " in " << lastIterationCount << " iterations.";
			logger->writeLine(stream);
		}

		// POOR_BLR_STEP: a whole cycle left the criterion unchanged, as it does when the active set starts at its mode
		// (the intercept at the mean, say). Go on to the covariates held at 0: later rounds fit the active set again, and
		// if no round follows, the flag stands (and a fit of the "gradient" criterion is refit under "lange")
		const bool failed = lastReturnFlag != SUCCESS && lastReturnFlag != POOR_BLR_STEP;

		if (inactiveSet.size() == 0 || failed) { // Computed global mode, nothing more to do, or failed

			done = true;

		} else { // still inactive covariates


			if (swindleIterationCount == maxIterations) {
				lastReturnFlag = MAX_ITERATIONS;
				done = true;
				if (noiseLevel > SILENT) {
					std::ostringstream stream;
					stream << "Reached maximum swindle iterations";
					logger->writeLine(stream);
				}
			} else {

				auto checkConditions = [this] (const ScoreTuple& score) {
					return (std::get<1>(score) <= jointPrior->getKktBoundary(std::get<0>(score)));
				};

//				auto checkAlmostConditions = [this] (const ScoreTuple& score) {
//					return (std::get<1>(score) < 0.9 * jointPrior->getKktBoundary(std::get<0>(score)));
//				};

				// Check KKT conditions

				computeKktConditions(inactiveSet);

				bool satisfied = std::all_of(begin(inactiveSet), end(inactiveSet), checkConditions);

				if (satisfied) {
					done = true;
				} else {
//					auto newActiveSize = initialActiveSize + perPassSize;

					auto count1 = std::distance(begin(inactiveSet), end(inactiveSet));
					auto count2 = std::count_if(begin(inactiveSet), end(inactiveSet), checkConditions);


					// Remove elements from activeSet if less than 90% of boundary
// 					computeKktConditions(activeSet); // TODO Already computed in findMode
//
// // 					for (auto& active : activeSet) {
// // 						std::ostringstream stream;
// // 						stream << "Active: " << std::get<0>(active) << " : " << std::get<1>(active) << " : " << std::get<2>(active);
// // 						logger->writeLine(stream);
// // 					}
//
// 					int countActiveViolations = 0;
// 					while(activeSet.size() > 0 &&
// 						checkAlmostConditions(activeSet.back())
// 					) {
// 						auto& back = activeSet.back();
//
// // 						std::ostringstream stream;
// // 						stream << "Remove: " << std::get<0>(back) << ":" << std::get<1>(back)
// // 						       << " cut @ " << jointPrior->getKktBoundary(std::get<0>(back))
// // 						       << " diff = " << (std::get<1>(back) - jointPrior->getKktBoundary(std::get<0>(back)));
// // 						logger->writeLine(stream);
//
// 						inactiveSet.push_back(back);
// 						activeSet.pop_back();
// 						++countActiveViolations;
// 					}
					// end

					// Move inactive elements into active if KKT conditions are not met
					while (inactiveSet.size() > 0
							&& !checkConditions(inactiveSet.front())
//  							&& activeSet.size() < newActiveSize
					) {
						auto& front = inactiveSet.front();

// 						std::ostringstream stream;
// 						stream << std::get<0>(front) << ":" << std::get<1>(front);
// 						logger->writeLine(stream);

						activeSet.push_back(front);
						inactiveSet.pop_front();
					}

					if (noiseLevel >= QUIET) {
						std::ostringstream stream;
// 						stream << "  Active set violations: " << countActiveViolations << std::endl;
						stream << "Inactive set violations: " << (count1 - count2);
						logger->writeLine(stream);
					}
				}
			}
		}
		++swindleIterationCount;
		// perPassSize *= 2;

		logger->yield();			// This is not re-entrant safe
	}

	// restore fixBeta
	std::fill(fixBeta.begin(), fixBeta.end(), false);
	for (auto index : excludeSet) {
		fixBeta[index] = true;
	}
}

template <typename Container>
void CyclicCoordinateDescent::computeKktConditions(Container& scoreSet) {

    for (auto& score : scoreSet) {
        const auto index = std::get<0>(score);

		computeNumeratorForGradient(index);

		priors::GradientHessian gh;
		computeGradientAndHessian(index, &gh.first, &gh.second);

		// (NaN, as from a missing covariate value: coordinate descent leaves such a coefficient at 0)
		std::get<1>(score) = std::isnan(gh.first) ? 0.0 : std::abs(gh.first);
    }

    scoreSet.sort([] (ScoreTuple& lhs, ScoreTuple& rhs) -> bool {
    	if (std::get<2>(rhs) == std::get<2>(lhs)) {
			return (std::get<1>(rhs) < std::get<1>(lhs));
    	} else {
    		return(std::get<2>(lhs));
    	}
    });
}

bool CyclicCoordinateDescent::performCheckConvergence(int convergenceType,
                                                      double epsilon,
                                                      int maxIterations,
                                                      int iteration,
                                                      double* lastObjFunc) {
    bool done = false;
    double conv;
    bool illconditioned = false;
    bool poorBlr = false;
    if (convergenceType < ZHANG_OLES) {
        double thisObjFunc = getObjectiveFunction(convergenceType);
        if (thisObjFunc != thisObjFunc) {
            std::ostringstream stream;
            stream << "\nWarning: problem is ill-conditioned for this choice of\n"
                   << "\t prior (" << jointPrior->getDescription() << ") or\n"
                   << "\t initial bounding box (" << initialBound << ")\n"
                   << "Enforcing convergence!";
            logger->writeLine(stream);
            conv = 0.0;
            illconditioned = true;
        } else {
            conv = computeConvergenceCriterion(thisObjFunc, *lastObjFunc);
            // (under lower bounds, a first cycle that moves nothing because every coefficient is optimal where it
            // started — typically covariates at their bound and an intercept at its warm start — is the optimum; so
            // is one of a separated fit, whose divergent coefficients are pinned, when only they would have moved)
            if (conv == 0.0 && iteration == 1 && convergenceType != ONE_STEP &&
                !std::all_of(std::begin(fixBeta), std::end(fixBeta), [](bool fixed) { return fixed; }) &&
                !((anyLowerBound() || !divergentCoefficients.empty()) && isOptimalAtBounds())
            ) {
                std::ostringstream stream;
                stream << "\nWarning: BLR gradient is ill-conditioned\n"
                       << "Enforcing convergence!";
                logger->writeLine(stream);
                illconditioned = true;
                poorBlr = true;
            }
        }
        *lastObjFunc = thisObjFunc;
    } else if (convergenceType == KKT) {
        if (kktCycle.undefined) {
            std::ostringstream stream;
            stream << "\nWarning: problem is ill-conditioned for this choice of\n"
                   << "\t prior (" << jointPrior->getDescription() << ") or\n"
                   << "\t initial bounding box (" << initialBound << ")\n"
                   << "Enforcing convergence!";
            logger->writeLine(stream);
            conv = 0.0;
            illconditioned = true;
        } else {
            conv = getKktCriterion();
        }
    } else { // ZHANG_OLES
        conv = computeZhangOlesConvergenceCriterion();
        saveXBeta();
    } // Necessary to call getObjFxn or computeZO before getLogLikelihood,
    // since these copy over XBeta

    std::ostringstream stream;
    if (noiseLevel > QUIET) { // the log-likelihood and prior are only reported
        double thisLogLikelihood = getLogLikelihood();
        double thisLogPrior = getLogPrior();
        double thisLogPost = thisLogLikelihood + thisLogPrior;

        // stream << "\n";
        // printVector(&hBeta[0], J, stream);
        stream << "\n";
        stream << "log post: " << thisLogPost
               << " (" << thisLogLikelihood << " + " << thisLogPrior
               << ") (iter:" << iteration << ", conv: " << conv << ") ";
    }

    // A small change says nothing about convergence when steps were cut short by their bounds, as
    // in the first cycles after ILLCONDITIONED retries shrink the initial bound
    const bool stepsLimited = boundLimitedStep && convergenceType != ONE_STEP && !illconditioned;

    bool converged = epsilon > 0 && conv < epsilon && !stepsLimited;
    if (convergenceType == KKT && !illconditioned) { // several cycles in a row
        if (lastCycleFull) { // with active-set cycling, only full sweeps count
            kktConsecutive = converged ? kktConsecutive + 1 : 0;
        }
        converged = kktConsecutive >= kktConsecutiveNeeded && lastCycleFull;
        if (converged) {
            // The statistic was taken as each coordinate was visited, before its update; on correlated
            // designs it understates the residual at the end of the cycle, so check that point itself
            const double residual = computeKktResidual();
            if (!(residual < epsilon)) {
                converged = false;
                kktConsecutive = 0;
                if (noiseLevel > QUIET) {
                    stream << "(kkt residual at the end of the cycle: " << residual << ") ";
                }
            }
        }
    }
    converged = converged && (poorBlr || illconditioned || iteration >= minIterations);

    if (converged) {
        if (poorBlr) {
            lastReturnFlag = POOR_BLR_STEP;
        } else if (illconditioned) {
            lastReturnFlag = ILLCONDITIONED;
        } else {
            if (noiseLevel > SILENT) {
                stream << "Reached convergence criterion";
            }
            lastReturnFlag = SUCCESS;
        }
        done = true;
    } else if (iteration == maxIterations) {
        if (noiseLevel > SILENT) {
            stream << "Reached maximum iterations";
        }
        done = true;
        lastReturnFlag = MAX_ITERATIONS;
    }
    if (noiseLevel > QUIET) {
        logger->writeLine(stream);
    }

    logger->yield();

    return done;
}

bool allZeroWeights(std::vector<double>& weights) {
    if (weights.size() == 0) {
        return false;
    } else {
        for (size_t i = 0; i < weights.size(); ++i) {
            if (weights[i] > 0.0) {
                return false;
            }
        }
    }
    return true;
}

void CyclicCoordinateDescent::findMode(
		int maxIterations,
		int convergenceType,
		double epsilon,
		AlgorithmType algorithmType,
		int qnQ, bool doItAll
		) {

	if (convergenceType < GRADIENT || convergenceType > GAP) {
	    std::ostringstream stream;
		stream << "Unknown convergence criterion: " << convergenceType;
		error->throwError(stream);
	}

	if (convergenceType == KKT && (algorithmType == AlgorithmType::MM || usingGPU || usingCUDA || syncCV)) {
	    std::ostringstream stream;
		stream << "Convergence criterion kkt needs the CPU ccd algorithm";
		error->throwError(stream);
	}

	if (allZeroWeights(hWeights)) {
	    if (noiseLevel > SILENT) {
	        std::ostringstream stream;
	        stream << "All 0.0 weights";
	        logger->writeLine(stream);
	    }
	    lastReturnFlag = ILLCONDITIONED;
	    return;
	}

	if (!validWeights || hXI.getTouchedY() // || hXI.getTouchedX()
		) {
		computeNEvents();
		computeFixedTermsInLogLikelihood();
		computeFixedTermsInGradientAndHessian();
		validWeights = true;
		hXI.clean();
	}

	if (!xBetaKnown) {
		computeXBeta();
		xBetaKnown = true;
		sufficientStatisticsKnown = false;
	}

	if (!sufficientStatisticsKnown) {
		computeRemainingStatistics(true, 0); // TODO Check index?
		sufficientStatisticsKnown = true;
	}

	resetBounds();

	bool done = false;
	int iteration = 0;
	double lastObjFunc = 0.0;
	std::vector<double> lastObjFuncVec;

	if (convergenceType < ZHANG_OLES) {
		if (syncCV) {
			lastObjFuncVec = getObjectiveFunctions(convergenceType);
		} else {
			lastObjFunc = getObjectiveFunction(convergenceType);
		}
	} else if (convergenceType == ZHANG_OLES) {
		saveXBeta();
	}

	trackKkt = convergenceType == KKT || kktGuided;
	kktConsecutive = 0;
	// (the data do not change; plrCostModel = "lr" counts lr's entries on the person-interval rows, setUpColumnRows(), so
	// plr's kkt-guided decisions are lr's on its expanded rows; plr with parents counts a parent column's entries by the
	// subjects they stand for, columnPieces, as the copied pieces store them)
	if (columnWork.size() != static_cast<size_t>(J) || columnWorkLrCost != lrCostModel) {
		const bool parents = hXI.getPooledRows().hasParents();
		if (lrCostModel || parents) setUpColumnRows();
		columnWork.resize(J);
		for (int j = 0; j < J; ++j) {
			const FormatType format = hXI.getColumnType(j);
			columnWork[j] = lrCostModel ? columnRows[j] : parents ? columnPieces[j] :
				((format == DENSE || format == INTERCEPT) ? static_cast<double>(K) : static_cast<double>(hXI.getNumberOfEntries(j)));
		}
		columnWorkLrCost = lrCostModel;
	}
	nextCycleFull = true;
	lastCycleFull = true;
	cyclesSinceFull = 0;
	if (activeSetEvery != 0) {
		activeSetCandidate.resize(J);
		for (int j = 0; j < J; ++j) {
			activeSetCandidate[j] = jointPrior->getSupportsKktSwindle(j) ? 1 : 0;
		}
		lastStepSE.assign(J, std::numeric_limits<double>::infinity());
		activeSetTau = 0.0;
	}
	setUpAdaptiveIntercept(algorithmType, kktGuided ? kktGuidedTolerance : epsilon);
	// fitter = "super": intercept steps move a pending factor, applied to every row once per cycle (switched
	// off otherwise, which also applies a move left pending by an interrupted fit)
	const bool lazyIntercept = modelSpecifics.setLazyIntercept(
		interceptIndex >= 0 && (convergenceType == KKT || kktGuided) && noiseLevel <= QUIET);
	interceptIsFree = lazyIntercept && hXI.getModelType() == ModelType::NORMAL;
	setOutcomeScale();
	jointPrior->setOutcomeScale(priorOutcomeScale); // the prior may have been replaced since the last fit
	setUpZeroCertificates(algorithmType);

	const bool gapPath = convergenceType == GAP || algorithmType == AlgorithmType::AUTO ||
		algorithmType == AlgorithmType::NEWTON;
	shadowLog.clear();
	shadowDecreases.clear();
	shadowStepDecrease = 0.0;
	shadowMode = 0;
	if (const char* shadow = std::getenv("CYCLOPS_SHADOW")) {
		const int mode = std::atoi(shadow);
		if (mode > 0 && algorithmType != AlgorithmType::MM && !usingGPU && !usingCUDA && !syncCV &&
				!(threads > 1 && modelSpecifics.supportsConcurrentGradients()) &&
				modelSpecifics.supportsSecondOrder() && !hXI.getPooledRows().hasParents()) {
			shadowMode = mode;
		}
	}
	trackStepDecrease = shadowMode != 0 || gapPath;

	std::vector<double> allDelta;
    double lastLogPosterior; // = getLogLikelihood() + getLogPrior();

	if (algorithmType == AlgorithmType::MM) {
	    // Any further initialization necessary?
	    if (allDelta.size() < J) allDelta.resize(J);
	    lastLogPosterior = -10E10;
	}

	if (usingGPU || usingCUDA) {
		modelSpecifics.setBounds(initialBound);
		std::vector<int> priorList;
		std::vector<double> varianceList = jointPrior->getVariance();
		std::vector<double> temp;
		temp.resize(J, 0.0);

		for (int i=0; i<J; i++) {
			int type = jointPrior->getPriorType(i);
			if (type == priors::ELASTIC_NET) {
				std::ostringstream stream;
				stream << "The elastic net prior is not implemented on the GPU";
				error->throwError(stream);
			}
			priorList.push_back(type);
			if (type == 1) {
				temp[i] = convertVarianceToHyperparameter(varianceList[0]);
			}
			if (type == 2) {
				temp[i] = varianceList[0];
			}
		}
		modelSpecifics.setPriorTypes(priorList);
		modelSpecifics.setPriorParams(temp);
		//modelSpecifics.resetBeta();
	}

// <<<<<<< HEAD
	auto cycle = [this,&iteration,algorithmType,&allDelta,&doItAll] {
// =======
// 	auto cycle = [this,&lastObjFunc,&lastObjFuncVec,&iteration,algorithmType,&allDelta,&doItAll] {
// >>>>>>> jni
/*
		if (iteration%10==0) {
			std::cout<<"iteration " << iteration << " ";

			if (!syncCV) {
				std::cout << "lastObjFunc: " << lastObjFunc << " ";
			}

			if (syncCV) {
				for (int i=0; i<syncCVFolds; i++) {
					if (!donePool[i]) {
						std::cout << lastObjFuncVec[i] << " ";
					}
				}
			}

			std::cout << "\n";
		}
*/
	    auto log = [this](const int index) {
	        if ( (noiseLevel > QUIET) && ((index+1) % 100 == 0)) {
	            std::ostringstream stream;
	            stream << "Finished variable " << (index+1);
	            logger->writeLine(stream);
	        }
	    };

	    boundLimitedStep = false;
	    kktCycle = KktCycleStats();

	    if (algorithmType == AlgorithmType::MM) {
            // Do delta computation in parallel
            mmUpdateAllBeta(allDelta, fixBeta);

	        // for (auto x : allDelta) {
	        //     std::cerr << " " << x;
	        // }
	        // std::cerr << "\n";
	        //Rcpp::stop("A");

            for (int index = 0; index < J; ++index) {
                if (!fixBeta[index]) {
                    double delta = allDelta[index];
                   // delta = applyBounds(delta, index);
                    if (delta != 0.0) {
                        sufficientStatisticsKnown = false;
                        hBeta[index] += delta;
                        if (!lowerBound.empty() && hBeta[index] < lowerBound[index]) {
                            hBeta[index] = lowerBound[index]; // (rounding; X beta is recomputed below)
                        }

                        // std::cerr << " : " << index << " " << hBeta[index] << " " << delta;

                    // modelSpecifics.axpyXBeta(delta, index); // TODO Do single spMV
                    }
                }
            }
            // std::cerr << "\n";

            // sufficientStatisticsKnown = false;
            modelSpecifics.computeXBeta(hBeta.data(), useCrossValidation);
            computeRemainingStatistics(true, 0);
            sufficientStatisticsKnown = true;


	    } else {

	    	if (usingGPU) {
			//if (usingGPU && syncCV) {
	    		modelSpecifics.runCCD(useCrossValidation, doItAll);
	    		if (!syncCV) {
	    			hBeta = modelSpecifics.getBeta();
	    		}
	    	} else if (usingCUDA) {
	    		for(int index = 0; index < J; index++) {
	    			if (!fixBeta[index]) {
	    				modelSpecifics.updateBetaAndDelta(index, useCrossValidation);
	    			}
	    		}
	    		hBeta = modelSpecifics.getBeta();
	    	} else if (threads > 1 && modelSpecifics.supportsConcurrentGradients()) {
	    		// the steps of the serial cycle below, with its active set and extra intercept steps
	    		const bool fullSweep = activeSetEvery == 0 || nextCycleFull;
	    		cycleMaxStepSE = 0.0;
	    		cycleWork = 0.0; // the cycle's work, counted as the serial cycle counts it
	    		if (shuffleCoordinates) drawCoordinateOrder(iteration); // the serial cycle's order
	    		cycleWithConcurrentGradients(log, fullSweep);
	    		finishCycle(fullSweep);
	    	} else {

	    		// Do a complete cycle in serial
	    		const bool fullSweep = activeSetEvery == 0 || nextCycleFull;
	    		cycleMaxStepSE = 0.0;
	    		cycleWork = 0.0;
	    		if (shuffleCoordinates) drawCoordinateOrder(iteration);
	    		const int positions = shuffleCoordinates ? static_cast<int>(coordinateOrder.size()) : J; // (shuffled: free ones)
	    		for(int position = 0; position < positions; position++) {
	    			const int index = shuffleCoordinates ? coordinateOrder[position] : position;

	    			if (!fixBeta[index]) {
						if (!fullSweep && !inActiveSet(index)) {
							log(index);
							continue;
						}
						if (useZeroCertificates) {
							if (certifiedZero(index)) {
								countCertifiedZero(index);
								// the bookkeeping of a zero step; its kkt residual is 0, below every maximum
								applyBounds(0.0, index);
								if (activeSetEvery != 0) {
									lastStepSE[index] = 0.0;
								}
								if (interceptIndex >= 0) {
									trackInterceptGradient(index, 0.0, 0.0);
								}
								log(index);
								continue;
							}
						}
						double delta = ccdUpdateBeta(index);
						cycleWork += columnWork[index];
						if (useZeroCertificates) {
							recordZeroCertificate(index, delta);
						}
						if (trackKkt) {
							accumulateKkt(index, delta, lastGradientHessian);
						}
						delta = applyBounds(delta, index);
						if (trackStepDecrease && delta != 0.0) {
							double precision = 0.0;
							double rate = 0.0; // the L1 rate: quadratic part, plus the linear model decrease on bound-clamped steps
							jointPrior->getNewtonPenalty(index, &precision, &rate);
							double stepDecrease = 0.5 * (lastGradientHessian.second + precision) * delta * delta;
							if (!lowerBound.empty() && std::isfinite(lowerBound[index]) && hBeta[index] + delta <= lowerBound[index]) {
								const double b = hBeta[index];
								const double modelDecrease = -(lastGradientHessian.first + precision * b) * delta -
									stepDecrease + rate * (std::abs(b) - std::abs(b + delta));
								if (std::isfinite(modelDecrease) && modelDecrease > stepDecrease) {
									stepDecrease = modelDecrease;
								}
							}
							shadowStepDecrease += stepDecrease;
						}
						if (activeSetEvery != 0) {
							lastStepSE[index] = std::abs(delta) * std::sqrt(std::max(lastGradientHessian.second, 0.0));
							cycleMaxStepSE = std::max(cycleMaxStepSE, lastStepSE[index]);
						}
					//	std::cout << "index: " << index << " delta: " << delta << "\n";
						if (delta != 0.0) {
							sufficientStatisticsKnown = false;
							cycleWork += 0.5 * columnWork[index]; // a move updates the rows it reads, at about half a visit's cost
							updateSufficientStatistics(delta, index);
						}
						if (interceptIndex >= 0) {
							trackInterceptGradient(index, delta, lastGradientHessian.second);
						}
				}
	    			log(index);
	    		}
	    		finishCycle(fullSweep);
	    	}
	    }
	    iteration++;
	};

	auto check = [this,&iteration,&lastObjFunc,algorithmType,&lastLogPosterior,&lastObjFuncVec,
               convergenceType, epsilon,maxIterations] {
                   bool done = false;
                   //		bool checkConvergence = (iteration % J == 0 || iteration == maxIterations);
                   bool checkConvergence = true; // Check after each complete cycle


                   if (algorithmType == AlgorithmType::MM) {
                       double thisLogPosterior = getLogLikelihood() + getLogPrior();
                       if (iteration > 1) {
                           double change = thisLogPosterior - lastLogPosterior;
                           //Rcpp::Rcout << lastLogPosterior << " -> " << thisLogPosterior << " == " << change;

                           if (change < 0.0) {
                               std::ostringstream stream;
                               stream << "Non-increasing!";
                               error->throwError(stream);
                           }
                       }
                       lastLogPosterior = thisLogPosterior;
                   }

                   if (checkConvergence) {
                	   if (syncCV) {
                		   done = performCheckConvergence(convergenceType, epsilon, maxIterations, iteration, lastObjFuncVec);
                	   } else {
                		   done = performCheckConvergence(convergenceType, epsilon, maxIterations, iteration, &lastObjFunc);
                	   }
                   }

                   if (activeSetEvery != 0) {
                       cyclesSinceFull = lastCycleFull ? 0 : cyclesSinceFull + 1;
                       nextCycleFull = iteration < activeSetStart ||
                           cyclesSinceFull + 1 >= activeSetEvery ||
                           (epsilon > 0 && getKktCriterion() < epsilon); // possibly converged: check all
                   }

                   return done;
               };

	qnQ = 0;

	if (qnQ > 0) { // Use quasi-Newton
	    // using namespace Eigen;
	    //
	    // Eigen::MatrixXd secantsU(J, qnQ);
	    // Eigen::MatrixXd secantsV(J, qnQ);
	    //
	    // VectorXd x(J);
	    //
	    // // Fill initial secants
	    // int countU = 0;
	    // int countV = 0;
	    //
	    // for (int q = 0; q < qnQ; ++q) {
	    //     x = Map<const VectorXd>(hBeta.data(), J); // Make copy
	    //
	    //     cycle();
	    //     done = check();
	    //     if (done) break;
	    //
	    //     if (countU == 0) { // First time through
	    //         secantsU.col(countU) = Map<const VectorXd>(hBeta.data(), J) - x;
	    //         ++countU;
	    //     } else if (countU < qnQ - 1) { // Middle case
	    //         secantsU.col(countU) = Map<const VectorXd>(hBeta.data(), J) - x;
	    //         secantsV.col(countV) = secantsU.col(countU);
	    //         ++countU;
	    //         ++countV;
	    //     } else { // Last time through
	    //         secantsV.col(countV) = Map<const VectorXd>(hBeta.data(), J) - x;
	    //         ++countV;
	    //     }
	    // }
	    //
	    // // 	    std::cerr << secantsU << std::endl << std::endl;
	    // // 	    std::cerr << secantsV << std::endl;
	    //
	    // int newestSecant = qnQ - 1;
	    // int previousSecant = newestSecant - 1;
	    //
	    // while (!done) {
	    //
	    //     // 2 cycles for each QN step
	    //     x = Map<const VectorXd>(hBeta.data(), J); // Make copy
	    //     cycle();
	    //     // 	        done = check();
	    //     // 	        if (done) {
	    //     // 	            std::cerr << "break A" << std::endl;
	    //     // 	            break;
	    //     // 	        }
	    //
	    //     secantsU.col(newestSecant) = Map<const VectorXd>(hBeta.data(), J) - x;
	    //
	    //     VectorXd Fx = Map<const VectorXd>(hBeta.data(), J); // TODO Can remove?
	    //
	    //     x = Map<const VectorXd>(hBeta.data(), J);
	    //     cycle();
	    //     // 	        done = check();
	    //     // 	        if (done) {
	    //     // 	            std::cerr << "break B" << std::endl;
	    //     // 	            break;
	    //     // 	        }
	    //
	    //     secantsV.col(newestSecant) = Map<const VectorXd>(hBeta.data(), J) - x;
	    //
	    //     // Do QN step here
	    //
	    //     //             MatrixXd UtU = secantsU.transpose() * secantsU;
	    //     //             MatrixXd UtV = secantsU.transpose() * secantsV;
	    //     //             MatrixXd M = UtU - UtV;
	    //
	    //     auto M = secantsU.transpose() * (secantsU - secantsV);
	    //
	    //     auto Minv = M.inverse();
	    //
	    //     auto A = secantsU.transpose() * secantsU.col(newestSecant);
	    //     auto B = Minv * A;
	    //     auto C = secantsV * B;
	    //
	    //     // MatrixXd A = secantsV * Minv;
	    //     // MatrixXd B = A * secantsU.transpose();
	    //     // MatrixXd C = B * secantsV.col(newestSecant); // - (x - Fx)
	    //     // MatrixXd C = B * secantsU.col(newestSecant); // TODO Can remove?
	    //
	    //     //     VectorXd xqn = Map<const VectorXd>(hBeta.data(), J) + C;
	    //     VectorXd xqn = Fx + C; // TODO Can remove?
	    //
	    //     // Save CCD solution
	    //     x = Map<const VectorXd>(hBeta.data(), J);
	    //     double ccdObjective = getLogLikelihood() + getLogPrior();
	    //     // double savedLastObjFunc = lastObjFunc;
	    //
	    //     Map<VectorXd>(hBeta.data(), J) = xqn; // Set QN solution
	    //     //             for (int j = 0; j < J; ++j) {
	    //     //                 if (sign(hBeta[j]) == xqn(j)) {
	    //     //                     hBeta[j] = xqn(j);
	    //     //                 } else {
	    //     //                     hBeta[j] = 0.0;
	    //     //                 }
	    //     //             }
	    //
	    //     // xBetaKnown = false;
	    //     // checkAllLazyFlags();
	    //     modelSpecifics.computeXBeta(hBeta.data(), useCrossValidation);
	    //
	    //
	    //     //             done = check();
	    //     //             if (done) {
	    //     //                 std::cerr << "break B" << std::endl;
	    //     //                 break;
	    //     //             }
	    //
	    //     double qnObjective = getLogLikelihood() + getLogPrior();
	    //
	    //     if (ccdObjective > qnObjective) { // Revert
	    //         Map<VectorXd>(hBeta.data(), J) = x; // Set CCD solution
	    //         modelSpecifics.computeXBeta(hBeta.data(), useCrossValidation);
	    //         // xBetaKnown = false;
	    //         // checkAllLazyFlags();
	    //
	    //         double ccd2Objective = getLogLikelihood() + getLogPrior();
	    //
	    //         if (ccdObjective != ccd2Objective) {
	    //             std::cerr << "Poor revert: " << ccdObjective << " != " << ccd2Objective << " diff: "<< (ccdObjective - ccd2Objective) << std::endl;
	    //         }
	    //         // lastObjFunc = savedLastObjFunc;
	    //         std::cerr << "revert" << std::endl;
	    //     } else {
	    //         std::cerr << "accept" << std::endl;
	    //         //                 done = check();
	    //         //                 if (done) {
	    //         //                     std::cerr << "break C" << std::endl;
	    //         //                     break;
	    //         //                 }
	    //     }
	    //
	    //     done = check();
	    //
	    //     // lastObjFunc = getLogLikelihood() + getLogPrior();
	    //
	    //     // Get ready for next secant-pair
	    //     previousSecant = newestSecant;
	    //     newestSecant = (newestSecant + 1) % qnQ;
	    // }
    } else if (gapPath) { // certified stops and Newton moves (NewtonSolver.cpp)
        findModeGap(cycle, iteration, maxIterations, epsilon, algorithmType, convergenceType);
    } else { // No QN
        while (!done) {
            cycle();
            done = check();
            if (shadowMode != 0) {
                shadowObserve(iteration, done);
            }
        }
    }
	if (lazyIntercept) {
		modelSpecifics.setLazyIntercept(false); // applies the pending move
	}

	lastIterationCount = iteration;
	if (interceptIndex >= 0 && noiseLevel > QUIET) {
		std::ostringstream stream;
		stream << "Extra intercept steps: " << interceptState.extraSteps;
		logger->writeLine(stream);
	}
//	std::cout << "iterations: " << lastIterationCount << " lastObjFunc: " << lastObjFunc << '\n';

	updateCount += 1;

	modelSpecifics.printTiming();

	fisherInformationKnown = false;
	varianceKnown = false;
}

/**
 * Computationally heavy functions
 */

double CyclicCoordinateDescent::getLogPriorGradient(int index) {
    double gradient = 0.0;


    if (jointPrior->getPriorType(index) != priors::PriorType::NONE) {
        std::ostringstream stream;
        stream << "getLogPriorGradient is not yet implemented for non-flat priors";
        error->throwError(stream);
    }

    return gradient;
}

double CyclicCoordinateDescent::getLogLikelihoodGradient(int index) {

 	checkAllLazyFlags();

 	double gradient, hessian;
 	computeNumeratorForGradient(index);
 	modelSpecifics.computeGradientAndHessian(index, &gradient, &hessian, useCrossValidation);

 	return -gradient;
 }

double CyclicCoordinateDescent::getNullModelVariance(const ModeFindingArguments& arguments) {

	if (jointPrior->getVariance().size() != 1) {
		return -1.0;
	}
	const double saved = jointPrior->getVariance()[0];

	// each penalized coefficient's kink at 0 as a fraction of lambda: 1 for Laplace, laplaceFraction for an
	// elastic net (whose fraction 0 has no kink, so no null model)
	std::vector<double> kinkFraction(J, 0.0);
	bool anyPenalized = false;
	for (int j = 0; j < J; ++j) {
		if (j == 0 && hXI.getHasOffsetCovariate()) {
			continue; // an offset covariate has no prior (and does not move)
		}
		const auto type = jointPrior->getPriorType(j);
		if (hasZeroKink(j)) {
			kinkFraction[j] = jointPrior->getKktBoundary(j) / std::sqrt(2.0 / saved);
			if (!(kinkFraction[j] > 0.0)) {
				return -1.0;
			}
			anyPenalized = true;
		} else if (type != priors::NONE) {
			return -1.0;
		}
	}
	if (!anyPenalized) {
		return -1.0;
	}

	struct HyperpriorRestore {
		CyclicCoordinateDescent* self;
		double saved;
		~HyperpriorRestore() {
			self->setHyperprior(0, saved);
			self->resetBeta();
		}
	} restore{this, saved};

	setHyperprior(0, 1E-30); // lambda = sqrt(2E30): only the unpenalized coefficients move
	resetBeta();
	update(arguments);

	// a penalized coefficient stays at 0 while |gradient| <= its kink, fraction * lambda
	double lambdaMax = 0.0;
	for (int j = 0; j < J; ++j) {
		if (kinkFraction[j] > 0.0) {
			const double gradient = getLogLikelihoodGradient(j);
			// (at a lower bound of 0, only a log likelihood gradient upwards moves it)
			const double size = atLowerBound(j, 0.0) ? std::max(gradient, 0.0) : std::abs(gradient);
			lambdaMax = std::max(lambdaMax, size / kinkFraction[j]);
		}
	}

	return (lambdaMax > 0.0 && std::isfinite(lambdaMax)) ? 2.0 / (lambdaMax * lambdaMax) : -1.0;
}

void CyclicCoordinateDescent::computeGradientAndHessian(int index, double *ogradient,
		double *ohessian) {
	modelSpecifics.computeGradientAndHessian(index, ogradient, ohessian, useCrossValidation);
}

void CyclicCoordinateDescent::computeNumeratorForGradient(int index) {
	// Delegate
	modelSpecifics.computeNumeratorForGradient(index, useCrossValidation);
}

void CyclicCoordinateDescent::computeRatiosForGradientAndHessian(int index) {
    std::ostringstream stream;
	stream << "Error!";
	error->throwError(stream);
}

double CyclicCoordinateDescent::getHessianDiagonal(int index) {

	checkAllLazyFlags();
	double g_d1, g_d2;

	computeNumeratorForGradient(index);
	computeGradientAndHessian(index, &g_d1, &g_d2);

	return g_d2;
}

double CyclicCoordinateDescent::getJerkDiagonal(int index) {

    checkAllLazyFlags();

    double jerk;

    computeNumeratorForGradient(index); // TODO Is this necessary?
    modelSpecifics.computeThirdDerivative(index, &jerk, useCrossValidation);

    return jerk;
}

double CyclicCoordinateDescent::getAsymptoticVariance(int indexOne, int indexTwo) {
	checkAllLazyFlags();
	if (!fisherInformationKnown) {
		computeAsymptoticPrecisionMatrix();
		fisherInformationKnown = true;
	}

	if (!varianceKnown) {
		computeAsymptoticVarianceMatrix();
		varianceKnown = true;
	}

	IndexMap::iterator itOne = hessianIndexMap.find(indexOne);
	IndexMap::iterator itTwo = hessianIndexMap.find(indexTwo);

	if (itOne == hessianIndexMap.end() || itTwo == hessianIndexMap.end()) {
		return NAN;
	} else {
		return varianceMatrix(itOne->second, itTwo->second);
	}
}

// double CyclicCoordinateDescent::getAsymptoticPrecision(int indexOne, int indexTwo) {
// 	checkAllLazyFlags();
// 	if (!fisherInformationKnown) {
// 		computeAsymptoticPrecisionMatrix();
// 		fisherInformationKnown = true;
// 	}
//
// 	IndexMap::iterator itOne = hessianIndexMap.find(indexOne);
// 	IndexMap::iterator itTwo = hessianIndexMap.find(indexTwo);
//
// 	if (itOne == hessianIndexMap.end() || itTwo == hessianIndexMap.end()) {
// 		return NAN;
// 	} else {
// 		return hessianMatrix(itOne->second, itTwo->second);
// 	}
// }

CyclicCoordinateDescent::Matrix CyclicCoordinateDescent::computeFisherInformation(const std::vector<IdType>& indices) {
    checkAllLazyFlags(); // the linear predictor of the current coefficients (setBeta() leaves it stale until here)
    modelSpecifics.makeDirty(); // clear strata cross terms cached at earlier coefficients

    // One Hessian block where the engine has the second-order kernels, which carry the case weights. With
    // non-integer weights this is the weighted information (coxph's naive.var), the bread of the robust variance
    if (modelSpecifics.supportsSecondOrder()) {
        const std::vector<int> F(indices.begin(), indices.end());
        std::vector<double> H;
        if (modelSpecifics.hessianBlock(F, H)) {
            return Eigen::Map<Matrix>(H.data(), F.size(), F.size());
        }
    }

    Matrix fisherInformation(indices.size(), indices.size());
    for (size_t ii = 0; ii < indices.size(); ++ii) {
        const int i = indices[ii];
        for (size_t jj = ii; jj < indices.size(); ++jj) {
            const int j = indices[jj];
            double element = 0.0;
             modelSpecifics.computeFisherInformation(i, j, &element, useCrossValidation);
            fisherInformation(jj, ii) = fisherInformation(ii, jj) = element;
        }
    }
    return fisherInformation;
}

CyclicCoordinateDescent::Matrix CyclicCoordinateDescent::computeScoreCrossProduct(const std::vector<IdType>& indices) const {
    const IntVector& subject = hXI.getSubjectIndexVectorRef(); // empty: each row its own subject
    Matrix scores;
    std::vector<double> u;
    for (size_t p = 0; p < indices.size(); ++p) {
        if (!modelSpecifics.scoreContributions(static_cast<int>(indices[p]), u)) {
            throw std::logic_error("Score contributions are not implemented for this model type");
        }
        if (p == 0) {
            const size_t subjects = subject.empty() ? u.size() :
                static_cast<size_t>(*std::max_element(subject.begin(), subject.end())) + 1;
            scores = Matrix::Zero(subjects, indices.size());
        }
        for (size_t k = 0; k < u.size(); ++k) {
            scores(subject.empty() ? k : subject[k], p) += u[k];
        }
    }
    if (indices.empty()) {
        return Matrix::Zero(0, 0);
    }
    return scores.transpose() * scores;
}

void CyclicCoordinateDescent::computeAsymptoticPrecisionMatrix(void) {

	typedef std::vector<int> int_vec;
	int_vec indices;
	hessianIndexMap.clear();

	int index = 0;
	for (int j = 0; j < J; ++j) {
		if (!fixBeta[j] &&
				(priorType != priors::LAPLACE || getBeta(j) != 0.0)) {
			indices.push_back(j);
			hessianIndexMap[j] = index;
			index++;
		}
	}

	hessianMatrix = computeFisherInformation(std::vector<IdType>(indices.begin(), indices.end()));

//	sm.setFromTriplets(tripletList.begin(), tripletList.end());
//	cout << sm;
//	auto inv = sm.triangularView<Upper>().solve(dv1);
//	cout << sm.inverse();
//	cout << hessianMatrix << endl;

	// Take inverse
//	hessianMatrix = hessianMatrix.inverse();

//	cout << hessianMatrix << endl;
}

void CyclicCoordinateDescent::computeAsymptoticVarianceMatrix(void) {
	varianceMatrix = hessianMatrix.inverse();
// 	cout << varianceMatrix << endl;
}

void CyclicCoordinateDescent::mmUpdateAllBeta(std::vector<double>& delta,
                                                const std::vector<bool>& fixedBeta) {

    if (!sufficientStatisticsKnown) {
        std::ostringstream stream;
        stream << "Error in state synchronization.";
        error->throwError(stream);
    }

    std::vector<priors::GradientHessian> gh(J); // TODO make once

    // computeNumeratorForGradient(index);

    // priors::GradientHessian gh;
    // computeGradientAndHessian(index, &gh.first, &gh.second);

    modelSpecifics.computeMMGradientAndHessian(gh, fixedBeta,
                                               useCrossValidation);

    double scale = 1.0; // TODO Tune, somehow?

    for (int j = 0; j < J; ++j) {
        if (!fixedBeta[j]) {
            if (gh[j].second < 0.0) {
                gh[j].first = 0.0;
                gh[j].second = 0.0;
                //Rcpp::stop("Bad hessian");
            }

            gh[j].second /= scale;

            delta[j] = boundedDelta(gh[j], j); // a separable majorizer: projected coordinate by coordinate
            // TODO this is only correct when joints are independent across dimensions
        } else {
            delta[j] = 0.0;
        }
    }
}


void CyclicCoordinateDescent::setThreads(int threads) {
	this->threads = std::max(threads, 1);
	modelSpecifics.setThreads(this->threads);
}

void CyclicCoordinateDescent::cycleWithConcurrentGradients(const std::function<void(int)>& log, bool fullSweep) {

	// A coordinate at zero that did not move last cycle, or has a Laplace (or elastic net) prior, usually stays at
	// zero (delta == 0), and then the model state is unchanged. So the gradients of a run of such
	// coordinates are computed together, and the run is processed in order exactly as the serial
	// cycle, stopping at the first coordinate after which the state changed (the gradients after it are
	// stale): a coordinate that moves, or an extra intercept step. The cycle skips the coordinates the
	// serial cycle skips (active set), so both take the same steps.
	// Runs are only worth it when they are long, so the chance that a candidate moves is tracked,
	// and runs are cut to about twice the expected run length.
	// With zero certificates, the candidates of the span that certifiedZero() skips (as the serial cycle does)
	// take the bookkeeping of a zero step in their place in the span, and only the others are in the run. A
	// certificate depends only on the drift totals, which change only when the state does, so its value when
	// the span is built is its value at its turn.
	if (stayedAtZero.size() != static_cast<size_t>(J)) {
		stayedAtZero.assign(J, false);
	}
	const size_t maxRun = 1024;
	const size_t maxSpan = 8 * maxRun; // certified members included
	const size_t minRun = 8 * static_cast<size_t>(threads); // enough work per thread
	std::vector<int> run;
	struct SpanMember {
		int index;
		int position; // in the visiting order
		bool certified;
		bool candidate; // a candidate before its step (for moveRate)
	};
	std::vector<SpanMember> span;
	std::vector<GradientHessian> gh;

	auto skipped = [this, fullSweep](int j) {
		return fixBeta[j] || (!fullSweep && !inActiveSet(j));
	};
	auto isCandidate = [this, &skipped](int j) {
		return !skipped(j) && hBeta[j] == 0.0 &&
			(stayedAtZero[j] || hasZeroKink(j));
	};
	auto finish = [this, &log](int index, double delta, bool candidate, double curvature, double gradient, bool certified) {
		delta = applyBounds(delta, index);
		if (trackStepDecrease && delta != 0.0) { // as in the serial cycle, in the same coordinate order
			double precision = 0.0;
			double rate = 0.0;
			jointPrior->getNewtonPenalty(index, &precision, &rate);
			double stepDecrease = 0.5 * (curvature + precision) * delta * delta;
			if (!lowerBound.empty() && std::isfinite(lowerBound[index]) && hBeta[index] + delta <= lowerBound[index]) {
				const double b = hBeta[index];
				const double modelDecrease = -(gradient + precision * b) * delta -
					stepDecrease + rate * (std::abs(b) - std::abs(b + delta));
				if (std::isfinite(modelDecrease) && modelDecrease > stepDecrease) {
					stepDecrease = modelDecrease;
				}
			}
			shadowStepDecrease += stepDecrease;
		}
		if (activeSetEvery != 0) {
			lastStepSE[index] = std::abs(delta) * std::sqrt(std::max(curvature, 0.0));
			cycleMaxStepSE = std::max(cycleMaxStepSE, lastStepSE[index]);
		}
		if (delta != 0.0) {
			sufficientStatisticsKnown = false;
			updateSufficientStatistics(delta, index);
		}
		bool changed = delta != 0.0;
		if (interceptIndex >= 0) {
			const long steps = interceptState.extraSteps;
			trackInterceptGradient(index, delta, curvature);
			changed = changed || interceptState.extraSteps != steps;
		}
		stayedAtZero[index] = (delta == 0.0 && hBeta[index] == 0.0);
		if (!certified) {
			cycleWork += (delta != 0.0 ? 1.5 : 1.0) * columnWork[index]; // as the serial cycle counts it
		}
		if (candidate) {
			moveRate = 0.99 * moveRate + 0.01 * (delta != 0.0 ? 1.0 : 0.0);
		}
		log(index);
		return changed;
	};

	// the visiting order: the shuffled one when the serial cycle shuffles (its free coordinates), else 0 .. J - 1
	const int positions = shuffleCoordinates ? static_cast<int>(coordinateOrder.size()) : J;
	auto at = [this](int position) { return shuffleCoordinates ? coordinateOrder[position] : position; };
	for (int position = 0; position < positions; ) {
		const int index = at(position);
		if (skipped(index)) {
			log(index);
			++position;
			continue;
		}

		run.clear();
		span.clear();
		if (moveRate * minRun < 1.0) { // under one move expected in minRun candidates
			const size_t cap = (moveRate > 0.0) ?
				std::min(maxRun, std::max(minRun, static_cast<size_t>(2.0 / moveRate))) : maxRun;
			for (int p = position; p < positions && run.size() < cap && span.size() < maxSpan && isCandidate(at(p)); ++p) {
				const int j = at(p);
				const bool certified = useZeroCertificates && certifiedZero(j);
				span.push_back({j, p, certified, true});
				if (!certified) {
					run.push_back(j);
				}
			}
		}
		if (span.empty()) {
			span.push_back({index, position, useZeroCertificates && certifiedZero(index), isCandidate(index)});
		}

		// the span in order, stopping at the first member after which the state changed; the run's gradients
		// together when it is long enough, else one at a time
		const bool together = run.size() >= minRun &&
			modelSpecifics.computeGradientsAndHessians(run, gh, useCrossValidation);
		size_t r = 0;
		size_t q = 0;
		bool changed = false;
		while (q < span.size() && !changed) {
			const SpanMember& member = span[q++];
			if (member.certified) { // as in the serial cycle; not counted in moveRate or cycleWork
				countCertifiedZero(member.index);
				changed = finish(member.index, 0.0, false, 0.0, 0.0, true);
				continue;
			}
			double delta;
			if (together) {
				priors::GradientHessian g = gh[r++];
				if (g.second < 0.0) { // as in ccdUpdateBeta()
					g.first = 0.0;
					g.second = 0.0;
				}
				lastGradientHessian = g;
				delta = boundedDelta(g, member.index);
			} else {
				delta = ccdUpdateBeta(member.index);
			}
			if (useZeroCertificates) {
				recordZeroCertificate(member.index, delta);
			}
			if (trackKkt) {
				accumulateKkt(member.index, delta, lastGradientHessian);
			}
			changed = finish(member.index, delta, member.candidate, lastGradientHessian.second, lastGradientHessian.first, false);
		}
		position = span[q - 1].position + 1;
	}
}

void CyclicCoordinateDescent::finishCycle(bool fullSweep) {
	lastCycleFull = fullSweep;
	modelSpecifics.flushIntercept();
	if (fullSweep) {
		activeSetTau = activeSetThreshold * cycleMaxStepSE;
	}
	if (interceptIndex >= 0) { // the reference gain per row of work for the next cycle
		interceptState.rate = (interceptState.cost > 0.0) ? interceptState.gain / interceptState.cost : 0.0;
		interceptState.gain = 0.0;
		interceptState.boundedExtra = false;
		interceptState.cost = 0.0;
	}
}

double CyclicCoordinateDescent::ccdUpdateBeta(int index) {

	if (!sufficientStatisticsKnown) {
	    std::ostringstream stream;
		stream << "Error in state synchronization.";
		error->throwError(stream);
	}

	computeNumeratorForGradient(index);

	priors::GradientHessian gh;
	computeGradientAndHessian(index, &gh.first, &gh.second);

//	std::cout << "index: " << index << " grad: " << gh.first << " hess: " << gh.second << "\n";

	if (gh.second < 0.0) {
	    gh.first = 0.0;
	    gh.second = 0.0;
	}
	lastGradientHessian = gh;

	return boundedDelta(gh, index);
}

double CyclicCoordinateDescent::scaledKktResidual(int index, double rawDelta,
                                                  const priors::GradientHessian& gh) const {
	const auto residual = kktResidual(index, gh.first, hBeta[index]);
	double size = residual.first;
	double curvature = gh.second + residual.second;
	if (std::isnan(size)) { // prior without a residual: its Newton step in units of curvature
		size = std::abs(rawDelta) * gh.second;
		curvature = gh.second;
	}
	return (curvature > 0.0 ? size / std::sqrt(curvature) : size) / kktOutcomeScale; // in standard-error units; NaN if undefined
}

// A coefficient at 0 that its prior keeps there although its gradient is undefined (a column with NaN values: the Laplace
// step of a NaN gradient is 0): it never moves, as under the objective-change criterion, which never reads its gradient.
// Any other NaN gradient (a diverged fit, an unpenalized coordinate) leaves the kkt criterion undefined
bool CyclicCoordinateDescent::heldAtZero(int index, double rawDelta) const {
	return rawDelta == 0.0 && hBeta[index] == 0.0;
}

void CyclicCoordinateDescent::accumulateKkt(int index, double rawDelta, const priors::GradientHessian& gh) {
	const double scaled = scaledKktResidual(index, rawDelta, gh);
	if (std::isnan(scaled)) {
		if (heldAtZero(index, rawDelta)) return;
		kktCycle.undefined = true;
		return;
	}
	kktCycle.maxScaled = std::max(kktCycle.maxScaled, scaled);
}

double CyclicCoordinateDescent::computeKktResidual() {
	double maxScaled = 0.0;
	for (int index = 0; index < J; ++index) {
		if (!fixBeta[index]) {
			if (useZeroCertificates && certifiedZero(index)) {
				countCertifiedZero(index);
				continue; // |g| <= lambda at beta = 0: its residual is exactly 0
			}
			const double rawDelta = ccdUpdateBeta(index); // no update: the step and its gradient only
			const double scaled = scaledKktResidual(index, rawDelta, lastGradientHessian);
			if (std::isnan(scaled)) {
				if (heldAtZero(index, rawDelta)) continue;
				return scaled;
			}
			maxScaled = std::max(maxScaled, scaled);
		}
	}
	return maxScaled;
}

void CyclicCoordinateDescent::setUpAdaptiveIntercept(AlgorithmType algorithmType, double epsilon) {
	interceptIndex = -1;
	if (!adaptiveIntercept || (algorithmType != AlgorithmType::CCD && !kktGuided) || usingGPU || usingCUDA || syncCV ||
		(hXI.getModelType() != ModelType::LOGISTIC && hXI.getModelType() != ModelType::NORMAL &&
		 hXI.getModelType() != ModelType::POOLED_LOGISTIC)) {
		return;
	}
	// plr: the intercept is a subject column without a time-basis column. The moment ratios and rows of work
	// count the person-interval rows, as lr on the expanded rows (setUpColumnRows()), so both take the same steps
	for (int j = 0; j < J; ++j) {
		if (hXI.getColumnType(j) == INTERCEPT) {
			if (!fixBeta[j] && !jointPrior->getIsRegularized(j)) {
				interceptIndex = j;
			}
			break;
		}
	}
	if (interceptIndex < 0) {
		return;
	}
	setUpColumnRows();
	interceptState = AdaptiveInterceptState();
	interceptFloor = epsilon;
}

void CyclicCoordinateDescent::setUpColumnRows() {
	if (columnRows.size() == static_cast<size_t>(J)) { // the data do not change
		return;
	}
	interceptMomentRatio.resize(J);
	columnRows.resize(J);
	columnPieces.resize(J);
	const auto* data64 = dynamic_cast<const ModelData<double>*>(&hXI);
	const auto* data32 = dynamic_cast<const ModelData<float>*>(&hXI);
	const bool pooled = hXI.getModelType() == ModelType::POOLED_LOGISTIC && (data64 || data32);
	std::vector<int> basisColumn(pooled ? J : 0, -1); // each column's time-basis column, -1 for none
	std::vector<char> parentColumn(pooled ? J : 0, 0);
	if (pooled) {
		const PooledRows& p = data64 ? data64->getPooledRows() : data32->getPooledRows();
		for (const auto& column : p.timeColumns) {
			basisColumn[data64 ? data64->getColumnIndex(column.first) : data32->getColumnIndex(column.first)] = column.second;
		}
		parentColumn = data64 ? data64->pooledParentColumns() : data32->pooledParentColumns();
	}
	for (int j = 0; j < J; ++j) {
		if (pooled) {
			const PooledRows* parents = parentColumn[j] ? &hXI.getPooledRows() : nullptr;
			if (data64) {
				pooledColumnMoments(*data64, j, basisColumn[j], parents, &columnRows[j], &interceptMomentRatio[j],
				                    &columnPieces[j]);
			} else {
				pooledColumnMoments(*data32, j, basisColumn[j], parents, &columnRows[j], &interceptMomentRatio[j],
				                    &columnPieces[j]);
			}
			continue;
		}
		interceptMomentRatio[j] = data64 ? columnFirstOverSecondMoment(data64->getX(), j) :
			(data32 ? columnFirstOverSecondMoment(data32->getX(), j) : 1.0);
		const FormatType format = hXI.getColumnType(j);
		columnRows[j] = (format == DENSE || format == INTERCEPT) ? static_cast<double>(K) :
			static_cast<double>(hXI.getNumberOfEntries(j));
		columnPieces[j] = columnRows[j];
	}
	subjectRows.clear();
	totalRows = static_cast<double>(K);
	if (pooled) {
		const PooledRows& p = data64 ? data64->getPooledRows() : data32->getPooledRows();
		subjectRows.resize(K);
		for (size_t i = 0; i < K; ++i) {
			subjectRows[i] = static_cast<double>(p.rowStart[i + 1] - p.rowStart[i]);
		}
		totalRows = static_cast<double>(p.rows());
	}
}

void CyclicCoordinateDescent::setUpZeroCertificates(AlgorithmType algorithmType) {
	// CYCLOPS_NOCERT (tests): no certificates; CYCLOPS_ZVERIFY (debugging): every certified visit also computes
	// its step, and stops with an error unless it is 0
	verifyZeroCertificates = std::getenv("CYCLOPS_ZVERIFY") != nullptr;
	// (also on the coordinate-descent cycles of "auto" and "newton": a second-order commit starts a new drift epoch,
	// which voids every certificate)
	useZeroCertificates = !usingGPU && !usingCUDA && !syncCV &&
		((algorithmType != AlgorithmType::MM && hXI.getModelType() == ModelType::LOGISTIC) ||
		 (algorithmType == AlgorithmType::CCD && hXI.getModelType() == ModelType::POOLED_LOGISTIC)) &&
		std::getenv("CYCLOPS_NOCERT") == nullptr;
	bool certifiable = false; // a column the drift bounds cover, with a Laplace or elastic net prior
	for (int j = 0; j < J && useZeroCertificates && !certifiable; ++j) {
		certifiable = hasZeroKink(j) && modelSpecifics.getCertifiableRows(j) > 0.0;
	}
	// the model keeps the drift totals only while certificates can use them (restarted when switched on)
	modelSpecifics.setDriftTracking(useZeroCertificates && certifiable);
	useZeroCertificates = useZeroCertificates && certifiable && modelSpecifics.getGradientDrift().valid;
	if (!useZeroCertificates) {
		modelSpecifics.setDriftTracking(false); // e.g. single precision or weights other than 0/1
		return;
	}
	certifiedRows.resize(J);
	for (int j = 0; j < J; ++j) {
		certifiedRows[j] = modelSpecifics.getCertifiableRows(j);
	}
	zeroCertificates.assign(J, ZeroCertificate());
}

void CyclicCoordinateDescent::countCertifiedZero(int index) {
	if (verifyZeroCertificates) {
		++certifiedVisits;
		const double delta = ccdUpdateBeta(index); // no update: the step only
		if (delta != 0.0) {
			std::ostringstream stream;
			stream << "CYCLOPS_ZVERIFY: certified zero step of coordinate " << index << " is " << delta;
			error->throwError(stream);
		}
	}
}

bool CyclicCoordinateDescent::certifiedZero(int index) const {
	const ZeroCertificate& c = zeroCertificates[index];
	if (c.epoch < 0 || hBeta[index] != 0.0) {
		return false;
	}
	const auto drift = modelSpecifics.getGradientDrift();
	if (!drift.valid || drift.epoch != c.epoch) {
		return false;
	}
	const double rows = certifiedRows[index];
	const double eps = std::numeric_limits<double>::epsilon();
	// Every total is an upper bound rounded outward at each addition, so a difference bounds the drift
	// since; the differences, products and sums below round with a relative error of at most eps / 2
	// each (an absolute one below the smallest normal), which the factors 1 + 1E-12 and 1 + 1E-9 and the
	// margin cover. No libm call here: this runs at every certified visit.
	// (a) every update charged with its own drift: the column's rows have risen by at most the sum of all
	// rises since, and each of them by at most the sum over updates of the largest rise; likewise down
	double up = std::min(drift.up - c.up, rows * (drift.maxUp - c.maxUp));
	double down = std::min(drift.down - c.down, rows * (drift.maxDown - c.maxDown));
	if (drift.lowUp) {
		// (b) charged from this column's side: an update with growth G moves every row by at most
		// p (1 - p) G, the way of its step, so this column's rows by at most G (h + X), with h its Hessian
		// then and X the drift of its rows since; updates of columns with a smaller Hessian count with
		// their own drift instead. X <= prod (1 + G) (D + h) - h <= exp(A) D + h (exp(A) - 1), A = the
		// growth of the larger movers, D = the drift of the smaller, and exp(A) <= 1 / (1 - A) for A < 1;
		// then the rises are at most A_up (h + X) + D_up, the falls A_down (h + X) + D_down, and either
		// at most X. Plus the rounding of p in each update since (8 eps per row), of p read at both ends
		// (endReadEps per row) and of the Hessian sum.
		const double lowUp = drift.lowUp[c.split] - c.lowUp;
		const double lowDown = drift.lowDown[c.split] - c.lowDown;
		const double highUp = (drift.highUp[c.split] - c.highUp) * (1.0 + 4.0 * eps);
		const double highDown = (drift.highDown[c.split] - c.highDown) * (1.0 + 4.0 * eps);
		const double growth = highUp + highDown;
		if (growth < 1.0) {
			// p(1 - p) as computed from B e (B: a pending lazy intercept move) is within 4 eps of the exact
			// one in each row
			const double hessian = c.hessian * (1.0 + (rows + 4.0) * eps) + 4.0 * eps * rows;
			const double expGrowth = 1.0 / (1.0 - growth);
			// p in each update since (8 eps per row), and p read at both ends (drift.endReadEps per row)
			const double rounding = 8.0 * eps * rows * (drift.updates - c.updates) + drift.endReadEps * eps * rows;
			const double all = (expGrowth * (lowUp + lowDown) + hessian * (expGrowth - 1.0)) * (1.0 + 1E-12) + rounding;
			const double sidedUp = (highUp * (hessian + all) + lowUp) * (1.0 + 1E-12) + rounding;
			const double sidedDown = (highDown * (hessian + all) + lowDown) * (1.0 + 1E-12) + rounding;
			up = std::min(up, std::min(sidedUp, all));
			down = std::min(down, std::min(sidedDown, all));
		}
	}
	// plus the rounding of the two gradient sums (at most rows terms in [-1, 1], each)
	const double rounding = 4.0 * eps * rows * rows;
	if (atLowerBound(index, 0.0)) { // one-sided: the gradient stays at or above -lambda
		const double low = c.gradient - down - rounding;
		const double lower = low - std::abs(low) * 1E-9;
		return std::isfinite(lower) && kktResidual(index, lower, 0.0).first == 0.0;
	}
	const double bound = std::max(c.gradient + up + rounding, -(c.gradient - down - rounding)) * (1.0 + 1E-9);
	return std::isfinite(bound) && jointPrior->getKktResidual(index, bound, 0.0).first == 0.0; // bound <= lambda
}

void CyclicCoordinateDescent::recordZeroCertificate(int index, double delta) {
	ZeroCertificate& c = zeroCertificates[index];
	c.epoch = -1;
	if (delta != 0.0 || hBeta[index] != 0.0 || certifiedRows[index] == 0.0 ||
		!(lastGradientHessian.second > 0.0) || !hasZeroKink(index)) {
		return;
	}
	const auto drift = modelSpecifics.getGradientDrift();
	const double gradient = lastGradientHessian.first;
	if (!drift.valid || !std::isfinite(gradient)) {
		return;
	}
	c.gradient = gradient;
	c.hessian = lastGradientHessian.second;
	c.up = drift.up;
	c.down = drift.down;
	c.maxUp = drift.maxUp;
	c.maxDown = drift.maxDown;
	c.updates = drift.updates;
	if (drift.lowUp) {
		c.split = AbstractModelSpecifics::GradientDrift::bucketOf(c.hessian);
		c.lowUp = drift.lowUp[c.split];
		c.lowDown = drift.lowDown[c.split];
		c.highUp = drift.highUp[c.split];
		c.highDown = drift.highDown[c.split];
	}
	c.epoch = drift.epoch;
}

void CyclicCoordinateDescent::trackInterceptGradient(int index, double delta, double hessian) {
	AdaptiveInterceptState& s = interceptState;
	if (index == interceptIndex) {
		s.gradient = 0.0;
		s.hessian = hessian;
		return;
	}
	// first-order change of the intercept gradient: sum_i w_i x_ij delta ~ h_j delta sum_i x_ij / sum_i x_ij^2
	s.gradient += interceptMomentRatio[index] * hessian * delta;
	s.gain += 0.5 * hessian * delta * delta;
	s.cost += (delta != 0.0) ? 2.0 * columnRows[index] : columnRows[index]; // gradient (+ update) rows
	const double rate = (s.rate > 0.0) ? s.rate : s.gain / s.cost;
	if (s.boundedExtra) { // an extra step of this cycle was cut short by the bound: none more until the next cycle
		return;
	}
	if (atLowerBound(interceptIndex, hBeta[interceptIndex]) && s.gradient >= 0.0) {
		return; // intercept is pinned at its lower bound and gradient pushes further below it
	}
	if (interceptIsFree ? (delta != 0.0) : (s.hessian > 0.0 &&
		std::abs(s.gradient) >= interceptFloor * std::sqrt(s.hessian) && // else within the tolerance already
		s.gradient * s.gradient / (2.0 * s.hessian) >= adaptiveInterceptRatio * rate * 2.0 * totalRows)) {
		// an extra Newton step on the intercept; its update takes one exp() for logistic regression
		double interceptDelta = ccdUpdateBeta(interceptIndex);
		if (trackKkt) {
			accumulateKkt(interceptIndex, interceptDelta, lastGradientHessian);
		}
		// Extra steps keep within the intercept's bound but do not widen it (its own visit adapts it, once per cycle):
		// from a saturated start every intercept step is bound-limited, and each widening doubled the bound, several
		// times a cycle, until the fit ran away (NaN)
		if (hXI.getModelType() != ModelType::NORMAL && std::abs(interceptDelta) > hDelta[interceptIndex]) {
			interceptDelta = (interceptDelta < 0.0) ? -hDelta[interceptIndex] : hDelta[interceptIndex];
			boundLimitedStep = true;
			s.boundedExtra = true;
		}
		cycleWork += columnWork[interceptIndex]; // an extra step reads every row
		if (interceptDelta != 0.0) {
			sufficientStatisticsKnown = false;
			updateSufficientStatistics(interceptDelta, interceptIndex);
			++s.extraSteps;
		}
		s.gradient = 0.0;
	}
}

void CyclicCoordinateDescent::drawCoordinateOrder(int cycleNumber) {
	// the free coordinates only: refits that fix most coefficients (IHT, BAR) would otherwise pay for a permutation of all J
	coordinateOrder.clear();
	for (int j = 0; j < J; ++j) if (!fixBeta[j]) coordinateOrder.push_back(j);
	const int count = static_cast<int>(coordinateOrder.size());
	const int first = (count > 0 && hXI.getColumnType(coordinateOrder[0]) == INTERCEPT) ? 1 : 0; // the intercept stays first
	uint64_t state = 0x9E3779B97F4A7C15ULL * (static_cast<uint64_t>(cycleNumber) + 1); // splitmix64: the same on every platform
	auto next = [&state]() {
		state += 0x9E3779B97F4A7C15ULL;
		uint64_t z = state;
		z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
		z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
		return z ^ (z >> 31);
	};
	for (int i = count - 1; i > first; --i) { // Fisher-Yates over positions first..count-1
		const int k = first + static_cast<int>(next() % static_cast<uint64_t>(i - first + 1));
		std::swap(coordinateOrder[i], coordinateOrder[k]);
	}
}

double CyclicCoordinateDescent::getKktCriterion() const {
	return kktCycle.maxScaled; // in standard-error units
}

void CyclicCoordinateDescent::axpyXBeta(const double beta, const int j) {
    modelSpecifics.axpyXBeta(beta, j);
}

// template <class IteratorType>
// void CyclicCoordinateDescent::axpy(double* y, const double alpha, const int index) {
// 	IteratorType it(hXI, index);
// 	for (; it; ++it) {
// 		const int k = it.index();
// 		y[k] += alpha * it.value();
// 	}
// }
//
// void CyclicCoordinateDescent::axpyXBeta(const double beta, const int j) {
// 	if (beta != static_cast<double>(0.0)) {
// 		switch (hXI.getFormatType(j)) {
// 		case INDICATOR:
// 			axpy < IndicatorIterator > (hXBeta.data(), beta, j);
// 			break;
// 		case INTERCEPT:
// 		    axpy < InterceptIterator > (hXBeta.data(), beta, j);
// 		    break;
// 		case DENSE:
// 			axpy < DenseIterator > (hXBeta.data(), beta, j);
// 			break;
// 		case SPARSE:
// 			axpy < SparseIterator > (hXBeta.data(), beta, j);
// 			break;
// 		default:
// 			// throw error
// 			std::ostringstream stream;
// 			stream << "Unknown vector type.";
// 			error->throwError(stream);
// 		}
// 	}
// }

void CyclicCoordinateDescent::computeXBeta(void) {
	// Note: X is current stored in (sparse) column-major format, which is
	// inefficient for forming X\beta.
	// TODO Make row-major version of X

	if (setBetaList.empty()) { // Update all
		// clear X\beta
		modelSpecifics.zeroXBeta();
		for (int j = 0; j < J; ++j) {
			axpyXBeta(hBeta[j], j);
		}
	} else {
		while (!setBetaList.empty()) {
			SetBetaEntry entry = setBetaList.front();
			axpyXBeta(hBeta[entry.first] - entry.second, entry.first);
			setBetaList.pop_front();
		}
	}
}

void CyclicCoordinateDescent::updateXBeta(double delta, int index) {
	// Update beta (called directly by setBeta() during profiling, so no lower-bound clamp here). xBeta moves by the change
	// beta actually took (the sum rounds, to no change at all for a step below half an ulp of beta), so it stays X beta
	const double oldBeta = hBeta[index];
	hBeta[index] += delta;
	const double realDelta = hBeta[index] - oldBeta;

	// Delegate
	modelSpecifics.updateXBeta(realDelta, index, useCrossValidation);
}

void CyclicCoordinateDescent::updateSufficientStatistics(double delta, int index) {
	// Optimization step: clamp 1-ulp rounding below a finite lower bound, then move xBeta by the change beta actually took
	// (the sum rounds, to no change at all for a step below half an ulp of beta), so that it stays X beta
	const double oldBeta = hBeta[index];
	hBeta[index] += delta;
	if (!lowerBound.empty() && std::isfinite(lowerBound[index]) && hBeta[index] < lowerBound[index]) {
		hBeta[index] = lowerBound[index];
	}
	const double realDelta = hBeta[index] - oldBeta;
	if (realDelta != 0.0) {
		modelSpecifics.updateXBeta(realDelta, index, useCrossValidation);
	}
	sufficientStatisticsKnown = true;
}

void CyclicCoordinateDescent::computeRemainingStatistics(bool allStats, int index) { // TODO Rename
	// Separate function for benchmarking
	if (allStats) {
		// Delegate
		modelSpecifics.computeRemainingStatistics(useCrossValidation);
	}
}

/**
 * Updating and convergence functions
 */

double CyclicCoordinateDescent::computeConvergenceCriterion(double newObjFxn, double oldObjFxn) {
	// This is the stopping criterion that Ken Lange generally uses
	setOutcomeScale();
	return abs(newObjFxn - oldObjFxn) / (abs(newObjFxn) + objectiveFloor);
}

void CyclicCoordinateDescent::setOutcomeScale() {
	if (outcomeScaleKnown) { // y does not change
		return;
	}
	kktOutcomeScale = (hXI.getModelType() == ModelType::NORMAL) ? leastSquaresKktScale(hXI) : 1.0;
	objectiveFloor = (hXI.getModelType() == ModelType::NORMAL) ? kktOutcomeScale * kktOutcomeScale / 2.0 : 1.0;
	priorOutcomeScale = (hXI.getModelType() == ModelType::NORMAL) ? leastSquaresOutcomeSd(hXI) : 1.0;
	outcomeScaleKnown = true;
}

double CyclicCoordinateDescent::applyBounds(double delta, int index) {

    // least squares: the Newton step is the exact minimum along the coordinate, and a bound in units of beta
    // would depend on the units of y
    auto doBound = hXI.getModelType() != ModelType::NORMAL;
    if (doBound) {
	    if (delta < -hDelta[index]) {
		    delta = -hDelta[index];
		    boundLimitedStep = true;
	    } else if (delta > hDelta[index]) {
		    delta = hDelta[index];
		    boundLimitedStep = true;
	    }

	    // A step of at least 1 that reverses the previous one without shrinking, three times in a row, is a
	    // period-2 oscillation (seen on nearly saturated rows), not convergence: shrink the bound. Steps near
	    // convergence also reverse at random, at rounding level, so small steps are left alone.
	    if (lastStep.size() == hDelta.size()) {
	        if (delta * lastStep[index] < 0.0 && std::abs(lastStep[index]) >= 1.0 &&
	            std::abs(delta) >= std::abs(lastStep[index])) {
	            if (++flipCount[index] >= 3) {
	                flipCount[index] = 0;
	                hDelta[index] = std::abs(lastStep[index]) / 4;
	                delta = (delta < 0.0) ? -hDelta[index] : hDelta[index];
	                boundLimitedStep = true;
	                lastStep[index] = delta;
	                return delta;
	            }
	        } else {
	            flipCount[index] = 0;
	        }
	        lastStep[index] = delta;
	    }

	    // TODO Remove magic numbers
	    auto intermediate = std::max(std::abs(delta) * 2, hDelta[index] / 2);
	    intermediate = std::max(intermediate, 1E-3);
	    hDelta[index] = intermediate;
    }

	return delta;
}

/**
 * Utility functions
 */

void CyclicCoordinateDescent::computeFixedTermsInLogLikelihood(void) {
	modelSpecifics.computeFixedTermsInLogLikelihood(useCrossValidation);
}

void CyclicCoordinateDescent::computeFixedTermsInGradientAndHessian(void) {
	// Delegate
	modelSpecifics.computeFixedTermsInGradientAndHessian(useCrossValidation);
}

template <class T>
void CyclicCoordinateDescent::printVector(T* vector, int length, ostream &os) {
	os << "(" << vector[0];
	for (int i = 1; i < length; i++) {
		os << ", " << vector[i];
	}
	os << ")";
}

template <class T>
T* CyclicCoordinateDescent::readVector(
		const char *fileName,
		int *length) {

	ifstream fin(fileName);
	T d;
	std::vector<T> v;

	while (fin >> d) {
		v.push_back(d);
	}

	T* ptr = (T*) malloc(sizeof(T) * v.size());
	for (int i = 0; i < v.size(); i++) {
		ptr[i] = v[i];
	}

	*length = v.size();
	return ptr;
}

void CyclicCoordinateDescent::testDimension(int givenValue, int trueValue, const char *parameterName) {
	if (givenValue != trueValue) {
	    std::ostringstream stream;
		stream << "Wrong dimension in " << parameterName << " vector.";
		error->throwError(stream);
	}
}

inline int CyclicCoordinateDescent::sign(double x) {
	if (x == 0) {
		return 0;
	}
	if (x < 0) {
		return -1;
	}
	return 1;
}

void CyclicCoordinateDescent::getFold(int fold) {
	modelSpecifics.setFold(fold);
}

void CyclicCoordinateDescent::turnOnStreamCV(int foldToCompute) {

	streamCV = true;
	streamCVFolds = foldToCompute;
//	std::cout << "foldToCompute: " << foldToCompute << "\n";
	modelSpecifics.turnOnStreamCV(foldToCompute);

}

void CyclicCoordinateDescent::turnOnSyncCV(int foldToCompute) {

	syncCV = true;
	syncCVFolds = foldToCompute;
//	std::cout << "foldToCompute: " << foldToCompute << "\n";
	modelSpecifics.turnOnSyncCV(foldToCompute);
	for(int i=0; i<foldToCompute; ++i) {
		hBetaPool.push_back(hBeta);
		hDeltaPool.push_back(hDelta);
		hWeightsPool.push_back(hWeights);
	}

	fixBetaPool.resize(foldToCompute);
	donePool.resize(foldToCompute, false);
	for (int i=0; i<foldToCompute; i++) {
		fixBetaPool[i].resize(J, false);
	}

	modelSpecifics.setBounds(initialBound);
	std::vector<int> priorList;
	std::vector<double> varianceList = jointPrior->getVariance();
	std::vector<double> temp;
	temp.resize(J, 0.0);

	for (int i=0; i<J; i++) {
		int type = jointPrior->getPriorType(i);
		if (type == priors::ELASTIC_NET) {
			std::ostringstream stream;
			stream << "The elastic net prior is not implemented with syncCV";
			error->throwError(stream);
		}
		priorList.push_back(type);
		if (type == 1) {
			temp[i] = convertVarianceToHyperparameter(varianceList[0]);
		}
		if (type == 2) {
			temp[i] = varianceList[0];
		}
	}
	modelSpecifics.setPriorTypes(priorList);
	modelSpecifics.setPriorParams(temp);
	modelSpecifics.resetBeta();

}

void CyclicCoordinateDescent::turnOffSyncCV() {
	syncCV = false;
	modelSpecifics.turnOffSyncCV();
}

void CyclicCoordinateDescent::getSchoenfeldResiduals(const IdType index,
                                                     std::vector<double>* residuals,
                                                     std::vector<double>* times,
                                                     std::vector<int>* strata,
                                                     std::vector<double>* covariate,
                                                     double* score
                                                     ) {

    checkAllLazyFlags();

    // double* ptrCovariate = nullptr;
    // if (covariate != nullptr) {
    //     ptrCovariate = &(*covariate)[0];
    // }

    modelSpecifics.computeSchoenfeldResiduals(index,
                                              residuals, times,
                                              strata,
                                              covariate != nullptr ? &(*covariate)[0] : nullptr,
                                              score,
                                              false);
}

std::vector<double> CyclicCoordinateDescent::getPredictiveLogLikelihood(std::vector<std::vector<double>>& weightsPool) {
	xBetaKnown = false;
	if (usingGPU && syncCV) xBetaKnown = true;

	if (!xBetaKnown) {
		computeXBeta();
		xBetaKnown = true;
		sufficientStatisticsKnown = false;
	}

	if (!sufficientStatisticsKnown) {
		computeRemainingStatistics(true, 0); // TODO Remove index????
		sufficientStatisticsKnown = true;
	}

	getDenominators();

	std::vector<double> result;
	result.resize(syncCVFolds);
	for (int cvIndex = 0; cvIndex < syncCVFolds; cvIndex++) {
		if (donePool[cvIndex]) {
			result[cvIndex] = modelSpecifics.getPredictiveLogLikelihood(&weightsPool[cvIndex][0], cvIndex); // TODO Pass double
		} else {
			result[cvIndex] = std::numeric_limits<double>::quiet_NaN();
		}
	}

//	std::cout << "iterations: " << lastIterationCount << " ";
	return result;
}

double getPredictiveLogLikelihood(double* weights, int cvIndex) {
	return 0;
}


void CyclicCoordinateDescent::setWeights(double* iWeights, int syncCVIndex) {
	if (hWeightsPool[syncCVIndex].size() != static_cast<size_t>(K)) {
		hWeightsPool[syncCVIndex].resize(K); // = (double*) malloc(sizeof(double) * K);
	}
	for (int i = 0; i < K; ++i) {
		hWeightsPool[syncCVIndex][i] = iWeights[i];
	}
	useCrossValidation = true;
	validWeights = false;
	separationCache.clear();
	profilePool.clear();
	sufficientStatisticsKnown = false;
}

std::vector<double> CyclicCoordinateDescent::getObjectiveFunctions(int convergenceType) {
	if (convergenceType == GRADIENT) {
		//std::cout << "grad obj \n";
	    return modelSpecifics.getGradientObjectives();
	} else
	if (convergenceType == MITTAL) {
		//std::cout << "mittal obj \n";
		return getLogLikelihoods();
	} else
	if (convergenceType == LANGE) {
		//std::cout << "lange obj: ";
	    std::vector<double> logLikelihoods = getLogLikelihoods();
	    std::vector<double> logPriors = getLogPriors();
	    for (int i = 0; i < syncCVFolds; i++) {
	        logLikelihoods[i] = logLikelihoods[i] + logPriors[i];
	    }
		return logLikelihoods;
	} else {
    	std::ostringstream stream;
    	stream << "Invalid convergence type: " << convergenceType;
    	error->throwError(stream);
    }
	std::vector<double> result;
    return result;
}

std::vector<double> CyclicCoordinateDescent::getLogLikelihoods(void) {

	checkAllLazyFlags();

	getDenominators();
	likelihoodCount += 1;

	std::vector<double> result;
	return result;

	//return modelSpecifics.getLogLikelihoods(useCrossValidation);
}
std::vector<double> CyclicCoordinateDescent::getLogPriors(void) {
	std::vector<double> result;
	for (int index = 0; index < syncCVFolds; index++) {
		result.push_back(jointPrior->logDensity(hBetaPool[index], *this));
	}
	return result;
}


void CyclicCoordinateDescent::shadowObserve(int cycle, bool last) {

	ShadowRow row;
	row.cycle = cycle;
	row.stepDecrease = shadowStepDecrease;
	shadowStepDecrease = 0.0;
	shadowDecreases.push_back(row.stepDecrease);

	// Trigger statistics (plan 2.4): the rate of the last min(t, 20) step decreases on a log scale
	const int m = std::min<int>(static_cast<int>(shadowDecreases.size()), 20);
	if (m >= 2) {
		bool positive = true;
		double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
		for (int i = 0; i < m; ++i) {
			const double value = shadowDecreases[shadowDecreases.size() - m + i];
			positive = positive && value > 0.0;
			const double y = positive ? std::log(value) : 0.0;
			sx += i; sy += y; sxx += static_cast<double>(i) * i; sxy += i * y;
		}
		if (positive) {
			const double slope = (m * sxy - sx * sy) / (m * sxx - sx * sx);
			row.rhoHat = std::exp(slope);
			if (row.rhoHat < 1.0) {
				row.gHat = row.stepDecrease * row.rhoHat / (1.0 - row.rhoHat);
			}
		}
	}

	// Read-only: the engine's log likelihood at its current state (no lazy recomputation)
	row.f = -(modelSpecifics.getLogLikelihood(useCrossValidation) + getLogPrior());

	// Free coordinates and their priors: Normal (precision > 0), None (precision 0) or Laplace
	std::vector<int> columns;
	std::vector<double> precision, rate;
	bool supported = true, anyNone = false, anyNormal = false, anyLaplace = false;
	for (int j = 0; j < J; ++j) {
		if (fixBeta[j]) {
			continue;
		}
		double value = 0.0;
		if (jointPrior->getNormalPrecision(j, &value)) {
			columns.push_back(j); precision.push_back(value); rate.push_back(0.0);
			(value == 0.0 ? anyNone : anyNormal) = true;
		} else if (jointPrior->getLaplaceLambda(j, &value)) {
			columns.push_back(j); precision.push_back(0.0); rate.push_back(value);
			anyLaplace = true;
		} else {
			supported = false;
		}
	}
	std::vector<double> gradient;
	if (!supported || columns.empty() || !modelSpecifics.fullGradient(columns, gradient)) {
		shadowLog.push_back(row);
		return;
	}

	// Minimum-norm subgradient s of f; S = free coordinates except Laplace zeros within the penalty
	const int n = static_cast<int>(columns.size());
	Eigen::VectorXd s(n);
	std::vector<int> S;
	for (int i = 0; i < n; ++i) {
		const double b = hBeta[columns[i]];
		const double g = gradient[i];
		if (rate[i] == 0.0) {
			s(i) = g + precision[i] * b;
			S.push_back(i);
		} else if (b != 0.0) {
			s(i) = g + (b > 0.0 ? rate[i] : -rate[i]);
			S.push_back(i);
		} else {
			s(i) = (std::abs(g) > rate[i]) ? (g > 0.0 ? g - rate[i] : g + rate[i]) : 0.0;
			if (std::abs(g) > rate[i]) {
				S.push_back(i);
			}
		}
	}
	const bool allNormal = anyNormal && !anyNone && !anyLaplace;
	if (allNormal) {
		double sum = 0.0;
		for (int i = 0; i < n; ++i) {
			sum += s(i) * s(i) / precision[i];
		}
		row.R = 0.5 * sum;
	}

	const bool curvature = shadowMode >= 2 || last || cycle <= 5 ||
		((cycle & (cycle - 1)) == 0) || (cycle % 3 == 0 && ((cycle / 3) & (cycle / 3 - 1)) == 0);
	std::vector<double> block;
	if (!curvature || !modelSpecifics.hessianBlock(columns, block)) {
		shadowLog.push_back(row);
		return;
	}
	row.curvature = true;
	Eigen::MatrixXd H = Eigen::Map<Eigen::MatrixXd>(block.data(), n, n); // likelihood part
	Eigen::MatrixXd Hp = H;
	for (int i = 0; i < n; ++i) {
		Hp(i, i) += precision[i];
	}

	double kkt = 0.0;
	for (int i = 0; i < n; ++i) {
		if (Hp(i, i) > 0.0) {
			kkt = std::max(kkt, std::abs(s(i)) / std::sqrt(Hp(i, i)));
		}
	}
	row.kktMaxR = kkt;

	const int q = static_cast<int>(S.size());
	Eigen::MatrixXd HS(q, q);
	Eigen::VectorXd sS(q);
	double largest = 0.0;
	for (int a = 0; a < q; ++a) {
		sS(a) = s(S[a]);
		for (int b = 0; b < q; ++b) {
			HS(a, b) = Hp(S[a], S[b]);
		}
		if (HS(a, a) > 0.0) {
			largest = std::max(largest, sS(a) * sS(a) / HS(a, a));
		}
	}
	double lambda2 = 0.0;
	if (q > 0) {
		const newton::SymmetricSolve solve(HS, sS);
		row.rankDeficit = solve.dropped;
		lambda2 = sS.dot(solve.x);
	}
	row.lambda2Half = 0.5 * lambda2;
	row.consistency = (largest > 0.0) ? lambda2 / largest : NAN;

	const auto* data = dynamic_cast<const ModelData<double>*>(&hXI);
	auto positiveRow = [this](int k) {
		return !useCrossValidation || static_cast<size_t>(k) >= hWeights.size() || hWeights[k] > 0.0;
	};

	// gsc on smooth fits with a positive-definite H; c = 2 nu for the Cox engine (the only one with the API)
	if (!anyLaplace && row.rankDeficit == 0 && data != nullptr) {
		const Eigen::MatrixXd inverse = Hp.llt().solve(Eigen::MatrixXd::Identity(n, n));
		std::vector<double> normal(K, 0.0), diagonal(K, 0.0);
		for (int i = 0; i < n; ++i) {
			const double root = std::sqrt(std::max(inverse(i, i), 0.0));
			for (GenericIterator<double> it(data->getX(), columns[i]); it; ++it) {
				const double x = it.value();
				if (allNormal) {
					normal[it.index()] += x * x / precision[i];
				}
				diagonal[it.index()] += std::abs(x) * root;
			}
		}
		double nuNormal = 0.0, nuDiagonal = 0.0;
		for (int k = 0; k < K; ++k) {
			if (positiveRow(k)) {
				nuNormal = std::max(nuNormal, normal[k]);
				nuDiagonal = std::max(nuDiagonal, diagonal[k]);
			}
		}
		row.nu = allNormal ? std::min(std::sqrt(nuNormal), nuDiagonal) : nuDiagonal;
		row.gsc = newton::gsc(2.0 * row.nu, std::sqrt(lambda2));
	}

	// U (None) and P (Normal) free sets: Lambda-bar from the U block and the P precisions (plan 3.1, R_U)
	if (anyNone && !anyLaplace && data != nullptr) {
		std::vector<int> U, P;
		for (int i = 0; i < n; ++i) {
			(precision[i] == 0.0 ? U : P).push_back(i);
		}
		const int u = static_cast<int>(U.size()), r = static_cast<int>(P.size());
		Eigen::MatrixXd HUU(u, u), HPU(r, u);
		Eigen::VectorXd sU(u), sP(r);
		for (int a = 0; a < u; ++a) {
			sU(a) = s(U[a]);
			for (int b = 0; b < u; ++b) HUU(a, b) = H(U[a], U[b]);
			for (int b = 0; b < r; ++b) HPU(b, a) = H(P[b], U[a]);
		}
		for (int b = 0; b < r; ++b) sP(b) = s(P[b]);
		Eigen::LLT<Eigen::MatrixXd> llt(HUU);
		const Eigen::VectorXd d = llt.matrixLLT().diagonal().array().square();
		if (u <= 200 && llt.info() == Eigen::Success && d.minCoeff() >= 1e-10 * d.maxCoeff()) {
			const Eigen::VectorXd y = llt.solve(sU);
			const Eigen::VectorXd gP = sP - HPU * y;
			double sum = sU.dot(y);
			for (int b = 0; b < r; ++b) {
				sum += gP(b) * gP(b) / precision[P[b]];
			}
			row.RU = 0.5 * sum;

			// nu_U^2 = max_k x_kU' HUU^-1 x_kU + sum_P sigma^2 (x_kP - M x_kU)^2, M = HPU HUU^-1
			const Eigen::MatrixXd Q = llt.solve(Eigen::MatrixXd::Identity(u, u));
			const Eigen::MatrixXd M = HPU * Q;
			Eigen::MatrixXd W = Eigen::MatrixXd::Zero(u, u); // M' diag(sigma^2) M
			for (int b = 0; b < r; ++b) {
				W += (M.row(b).transpose() * M.row(b)) / precision[P[b]];
			}
			Eigen::MatrixXd XU = Eigen::MatrixXd::Zero(K, u);
			for (int a = 0; a < u; ++a) {
				for (GenericIterator<double> it(data->getX(), columns[U[a]]); it; ++it) {
					XU(it.index(), a) = it.value();
				}
			}
			std::vector<double> total(K, 0.0);
			for (int b = 0; b < r; ++b) {
				const double sigma2 = 1.0 / precision[P[b]];
				for (GenericIterator<double> it(data->getX(), columns[P[b]]); it; ++it) {
					const int k = it.index();
					const double x = it.value();
					total[k] += sigma2 * x * (x - 2.0 * M.row(b).dot(XU.row(k)));
				}
			}
			double nu2 = 0.0;
			for (int k = 0; k < K; ++k) {
				if (positiveRow(k)) {
					const Eigen::VectorXd xk = XU.row(k).transpose();
					nu2 = std::max(nu2, total[k] + xk.dot((Q + W) * xk));
				}
			}
			row.nuU = std::sqrt(std::max(nu2, 0.0));
			row.gscU = newton::gsc(2.0 * row.nuU, std::sqrt(2.0 * row.RU));
		}
	}

	// Bracket on Lambda^2 from 5 conjugate-gradient iterations on H_pen d = s (all Normal)
	if (allNormal) {
		Eigen::VectorXd d = Eigen::VectorXd::Zero(n), residual = s, direction = s;
		double rr = residual.squaredNorm();
		for (int it = 0; it < std::min(5, n) && rr > 0.0; ++it) {
			const Eigen::VectorXd Hd = Hp * direction;
			const double alpha = rr / direction.dot(Hd);
			d += alpha * direction;
			residual -= alpha * Hd;
			const double next = residual.squaredNorm();
			direction = residual + (next / rr) * direction;
			rr = next;
		}
		const Eigen::VectorXd Hd = Hp * d; // explicit, never the recurrence residual
		const double low = 2.0 * s.dot(d) - d.dot(Hd);
		const Eigen::VectorXd explicitResidual = s - Hd;
		double high = low;
		for (int i = 0; i < n; ++i) {
			high += explicitResidual(i) * explicitResidual(i) / precision[i];
		}
		row.bracketLow = 0.5 * low;
		row.bracketHigh = 0.5 * high;
	}

	shadowLog.push_back(row);
}

bool CyclicCoordinateDescent::performCheckConvergence(int convergenceType,
                                                      double epsilon,
                                                      int maxIterations,
                                                      int iteration,
                                                      std::vector<double>& lastObjFuncVec) {

    std::ostringstream stream;

    bool done = true;
    std::vector<double> conv;
    conv.resize(syncCVFolds);
    //std::vector<bool> illconditioned;
    //illconditioned.resize(syncCVFolds, false);
    bool illconditioned = true;
    //bool allIllconditioned = true;

    if (convergenceType < ZHANG_OLES) {
    	std::vector<double> thisObjFuncVec = getObjectiveFunctions(convergenceType);

//    	std::cout << "thisObjFunc " << iteration << ": ";
//        for (auto x : thisObjFuncVec) {
//            std::cout << " " << x;
//        }
//        std::cout << '\n';

    	//std::cout << "ObjFunc" << convergenceType << ": " << thisObjFunc << '\n';
    	bool needsUpdate = false;
    	for (int cvIndex = 0; cvIndex < syncCVFolds; cvIndex++) {
    		if (thisObjFuncVec[cvIndex] != thisObjFuncVec[cvIndex]) {
    			std::ostringstream stream;
    			stream << "\nWarning: problem is ill-conditioned for this choice of\n"
    					<< "\t prior (" << jointPrior->getDescription() << ") or\n"
						<< "\t initial bounding box (" << initialBound << ")\n"
						<< "Enforcing convergence!";
    			logger->writeLine(stream);
    			conv[cvIndex] = 0.0;
    			//illconditioned[cvIndex] = true;
    			//illconditioned = true;
    			//done = false;
    		} else {
    			illconditioned = false;
    			conv[cvIndex] = computeConvergenceCriterion(thisObjFuncVec[cvIndex], lastObjFuncVec[cvIndex]);
    			if (!donePool[cvIndex] && epsilon > 0 && conv[cvIndex] >= epsilon) {
    				done = false;
    			}
    			if (!donePool[cvIndex] && epsilon > 0 && conv[cvIndex] < epsilon) {
    				donePool[cvIndex] = true;
    				needsUpdate = true;
    				//if (usingGPU) modelSpecifics.updateDoneFolds(donePool);
    				/*
    				for (int j = 0; j < J; j++) {
    					fixBetaPool[cvIndex][j] = true;
    				}
    				syncCVIterator.fix(cvIndex);
    				*/
    			}
    		}
    		lastObjFuncVec[cvIndex] = thisObjFuncVec[cvIndex];
    	}
    	if (usingGPU && needsUpdate) modelSpecifics.updateDoneFolds(donePool);
    } else { // TODO ZHANG_OLES
        //conv = computeZhangOlesConvergenceCriterion();
        //saveXBeta();
    } // Necessary to call getObjFxn or computeZO before getLogLikelihood,
    // since these copy over XBeta

    if (illconditioned) {
    	done = true;
		lastReturnFlag = ILLCONDITIONED;
    } else if (done) {
    	if (noiseLevel > SILENT) {
    		stream << "Reached convergence criterion";
    	}
    	lastReturnFlag = SUCCESS;
    } else if (iteration > maxIterations) {
    	if (noiseLevel > SILENT) {
    		stream << "Reached maximum iterations";
    	}
    	done = true;
    	lastReturnFlag = MAX_ITERATIONS;
    }

    if (noiseLevel > QUIET) {
        logger->writeLine(stream);
    }

    logger->yield();

    return done;
}

} // namespace
