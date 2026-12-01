/*
 * RcppCcdInterface.cpp
 *
 * @author Marc Suchard
 */

#include <cmath>
#include <sstream>
#include <vector>
#include <map>
#include <chrono>
#include <functional>
#include <thread>
#include "Timing.h"

#include "Rcpp.h"
#include "RcppCyclopsInterface.h"
#include "FitterPresets.h"
#include "RcppModelData.h"
//#include "engine/ModelSpecifics.h"
#include "priors/JointPrior.h"
#include "CyclicCoordinateDescent.h"
#include "io/OutputWriter.h"
#include "RcppOutputHelper.h"
#include "RcppProgressLogger.h"
#include "priors/NewCovariatePrior.h"

// Rcpp export code

using namespace Rcpp;

// // [[Rcpp::export("test")]]
// size_t ccdTest(SEXP exp) {
// 	if (Rf_isNull(exp)) {
// 		return 0;
// 	}
// 	std::vector<std::string> strings = as<std::vector<std::string> >(exp);
// 	return strings.size();
// }


namespace bsccs {

 static std::map<ModelType, std::string> modelTypeNames = {
 	{ModelType::NORMAL, "ls"},
 	{ModelType::POISSON, "pr"},
 	{ModelType::LOGISTIC, "lr"},
 	{ModelType::CONDITIONAL_LOGISTIC, "clr"},
 	{ModelType::EFRON_CONDITIONAL_LOGISTIC, "clr_efron"},
 	{ModelType::TIED_CONDITIONAL_LOGISTIC, "clr_exact"},
 	{ModelType::CONDITIONAL_POISSON, "cpr"},
 	{ModelType::SELF_CONTROLLED_MODEL, "sccs"},
 	{ModelType::COX, "cox"},
 	{ModelType::COX_RAW, "cox_raw"},
	{ModelType::TIME_VARYING_COX, "cox_time"},
 	{ModelType::FINE_GRAY, "fgr"},
 	{ModelType::COX_COUNTING, "cox_counting"},
 	{ModelType::POOLED_LOGISTIC, "plr"},
 };

void RcppCcdInterface::logResultsToFile(const std::string& fileName, bool withASE) {
    ccd->logResults(fileName.c_str(), withASE);
}

} // namespace bsccs

// [[Rcpp::export(".cyclopsGetModelTypeNames")]]
std::vector<std::string> cyclopsGetModelTypeNames() {
	std::vector<std::string> names;
	for (auto& model : bsccs::modelTypeNames) {
		names.push_back(model.second);
	}
	return names;
}

// [[Rcpp::export(".cyclopsGetRemoveInterceptNames")]]
std::vector<std::string> cyclopsGetRemoveInterceptNames() {
	using namespace bsccs;
	std::vector<std::string> names = {
		modelTypeNames[ModelType::CONDITIONAL_LOGISTIC],
        modelTypeNames[ModelType::EFRON_CONDITIONAL_LOGISTIC],
		modelTypeNames[ModelType::TIED_CONDITIONAL_LOGISTIC],
		modelTypeNames[ModelType::CONDITIONAL_POISSON],
		modelTypeNames[ModelType::SELF_CONTROLLED_MODEL],
		modelTypeNames[ModelType::COX],
		modelTypeNames[ModelType::COX_RAW],
		modelTypeNames[ModelType::TIME_VARYING_COX],
        modelTypeNames[ModelType::FINE_GRAY],
        modelTypeNames[ModelType::COX_COUNTING]
	};
	return names;
}

// [[Rcpp::export(".cyclopsGetIsSurvivalNames")]]
std::vector<std::string> cyclopsGetIsSurvivalNames() {
	using namespace bsccs;
	std::vector<std::string> names = {
		modelTypeNames[ModelType::COX],
		modelTypeNames[ModelType::COX_RAW],
		modelTypeNames[ModelType::TIME_VARYING_COX],
        modelTypeNames[ModelType::FINE_GRAY],
        modelTypeNames[ModelType::COX_COUNTING]
	};
	return names;
}

// [[Rcpp::export(".cyclopsGetUseOffsetNames")]]
std::vector<std::string> cyclopsGetUseOffsetNames() {
	using namespace bsccs;
	std::vector<std::string> names = {
		modelTypeNames[ModelType::SELF_CONTROLLED_MODEL],
		modelTypeNames[ModelType::COX],
		modelTypeNames[ModelType::COX_RAW],
		modelTypeNames[ModelType::TIME_VARYING_COX],
        modelTypeNames[ModelType::FINE_GRAY],
        modelTypeNames[ModelType::COX_COUNTING]
	};
	return names;
}

// [[Rcpp::export(.cyclopsGetComputeDevice)]]
std::string cyclopsGetComputeDevice(SEXP inRcppCcdInterface) {
    using namespace bsccs;
    XPtr<RcppCcdInterface> interface(inRcppCcdInterface);
    return interface->getArguments().computeDevice.name;
}

// [[Rcpp::export(.cyclopsSetBeta)]]
void cyclopsSetBeta(SEXP inRcppCcdInterface, const std::vector<double>& beta) {
    using namespace bsccs;
    XPtr<RcppCcdInterface> interface(inRcppCcdInterface);
    interface->getCcd().setBeta(beta);
}

// [[Rcpp::export(.cyclopsSetThreads)]]
void cyclopsSetThreads(SEXP inRcppCcdInterface, int threads) { // until the next fit, which sets its own
    using namespace bsccs;
    XPtr<RcppCcdInterface> interface(inRcppCcdInterface);
    interface->getCcd().setThreads(threads == -1 ? static_cast<int>(std::thread::hardware_concurrency()) : threads);
}

// [[Rcpp::export(.cyclopsGetBeta)]]
double cyclopsGetBeta(SEXP inRcppCcdInterface, const int index) {
	using namespace bsccs;
	XPtr<RcppCcdInterface> interface(inRcppCcdInterface);
	return interface->getCcd().getBeta(index);
}

// [[Rcpp::export(.cyclopsSetStartingBeta)]]
void cyclopsSetStartingBeta(SEXP inRcppCcdInterface, const std::vector<double>& inStartingBeta) {
	using namespace bsccs;
	XPtr<RcppCcdInterface> interface(inRcppCcdInterface);
	interface->getCcd().setStartingBeta(inStartingBeta);
}

// [[Rcpp::export(.cyclopsSetFixedBeta)]]
void cyclopsSetFixedBeta(SEXP inRcppCcdInterface, int beta, bool fixed) {
    using namespace bsccs;
    XPtr<RcppCcdInterface> interface(inRcppCcdInterface);

    interface->getCcd().setFixedBeta(beta - 1, fixed);
}

// [[Rcpp::export(.cyclopsSetFixedBetas)]]
void cyclopsSetFixedBetas(SEXP inRcppCcdInterface, int first, const std::vector<bool>& fixed) {
    // fixed[i] for coefficient first + i (0-based): one call for all, not one per coefficient from R
    using namespace bsccs;
    XPtr<RcppCcdInterface> interface(inRcppCcdInterface);
    auto& ccd = interface->getCcd();
    if (first < 0 || first + static_cast<int>(fixed.size()) > ccd.getBetaSize()) {
        Rcpp::stop("fixed coefficients out of range");
    }
    for (size_t i = 0; i < fixed.size(); ++i) {
        ccd.setFixedBeta(first + static_cast<int>(i), fixed[i]);
    }
}

// [[Rcpp::export(.cyclopsSetLowerBounds)]]
void cyclopsSetLowerBounds(SEXP inRcppCcdInterface, const std::vector<double>& bounds) {
    // one per coefficient (the offset's included), or none
    using namespace bsccs;
    XPtr<RcppCcdInterface> interface(inRcppCcdInterface);
    interface->getCcd().setLowerBounds(bounds);
}

// [[Rcpp::export(.cyclopsGetFixedBeta)]]
bool cyclopsGetFixedBeta(SEXP inRcppCcdInterface, const int index){
	using namespace bsccs;
	XPtr<RcppCcdInterface> interface(inRcppCcdInterface);
	return interface->getCcd().getFixedBeta(index);
}


// [[Rcpp::export(".cyclopsGetIsRegularized")]]
bool cyclopsGetIsRegularized(SEXP inRcppCcdInterface, const int index) {
    using namespace bsccs;
    XPtr<RcppCcdInterface> interface(inRcppCcdInterface);
    return interface->getCcd().getIsRegularized(index);
}

// [[Rcpp::export(".cyclopsSetWeights")]]
void cyclopsSetWeights(SEXP inRcppCcdInterface,
    Rcpp::Nullable<NumericVector> weights) { // NULL: no weights (every row counts once)
    using namespace bsccs;
    XPtr<RcppCcdInterface> interface(inRcppCcdInterface);

    if (weights.isNull()) {
        interface->getCcd().setWeights(NULL);
    } else {
        NumericVector values(weights);
        interface->getCcd().setWeights(&values[0]);
    }
}

// [[Rcpp::export(".cyclopsGetWeights")]]
std::vector<double> cyclopsGetWeights(SEXP inRcppCcdInterface) {
    using namespace bsccs;
    XPtr<RcppCcdInterface> interface(inRcppCcdInterface);

    return interface->getCcd().getWeights(); // empty when every row has weight 1
}

// [[Rcpp::export(".cyclopsSetCensorWeights")]]
void cyclopsSetCensorWeights(SEXP inRcppCcdInterface,
                       NumericVector& weights) {
    using namespace bsccs;
    XPtr<RcppCcdInterface> interface(inRcppCcdInterface);

    interface->getCcd().setCensorWeights(&weights[0]);
}

// // [[Rcpp::export(".cyclopsGetPredictiveLogLikelihood")]]
// double cyclopsGetPredictiveLogLikelihood(SEXP inRcppCcdInterface,
//     NumericVector& weights) {
//     using namespace bsccs;
//     XPtr<RcppCcdInterface> interface(inRcppCcdInterface);
//
//     // return interface->getCcd().getPredictiveLogLikelihood(&weights[0]);
//     Rcpp::stop("No longer implemented");
//     return 0.0;
// }

// [[Rcpp::export(".cyclopsGetNewPredictiveLogLikelihood")]]
double cyclopsGetNewPredictiveLogLikelihood(SEXP inRcppCcdInterface,
                                         NumericVector& weights) {
    using namespace bsccs;
    XPtr<RcppCcdInterface> interface(inRcppCcdInterface);

    return interface->getCcd().getNewPredictiveLogLikelihood(&weights[0]);
}

// [[Rcpp::export(".cyclopsGetLogLikelihood")]]
double cyclopsGetLogLikelihood(SEXP inRcppCcdInterface) {
	using namespace bsccs;
	XPtr<RcppCcdInterface> interface(inRcppCcdInterface);

	return interface->getCcd().getLogLikelihood();
}

// [[Rcpp::export(".cyclopsMakeDirty")]]
void cyclopsMakeDirty(SEXP inRcppCcdInterface) {
    using namespace bsccs;
    XPtr<RcppCcdInterface> interface(inRcppCcdInterface);

    interface->getCcd().makeDirty();
}


// [[Rcpp::export(".cyclopsLogResults")]]
void cyclopsLogResult(SEXP inRcppCcdInterface, const std::string& fileName, bool withASE) {
    using namespace bsccs;
    XPtr<RcppCcdInterface> interface(inRcppCcdInterface);

    interface->logResultsToFile(fileName, withASE);
}

std::vector<bsccs::IdType> getIndices(XPtr<bsccs::RcppCcdInterface>& interface, const SEXP sexpBitCovariates) {

    using namespace bsccs;
    std::vector<IdType> indices;
    if (!Rf_isNull(sexpBitCovariates)) {
        const std::vector<double>& bitCovariates = as<std::vector<double>>(sexpBitCovariates);
        ProfileVector covariates =  reinterpret_cast<const std::vector<int64_t>&>(bitCovariates); // as<ProfileVector>(sexpCovariates);
        for (auto it = covariates.begin(); it != covariates.end(); ++it) {
            size_t index = interface->getModelData().getColumnIndex(*it);
            indices.push_back(index);
        }
    } else {
        indices.push_back(0);
    }
    if (indices.size() != 1) {
        Rcpp::stop("Not yet implemented");
    }

    return indices;
}

// [[Rcpp::export(".cyclopsTestProportionality")]]
Rcpp::List cyclopsTestProportionality(SEXP inRcppCcdInterface,
                                      const SEXP sexpBitCovariates,
                                      std::vector<double>& covariate) {
    using namespace bsccs;
    XPtr<RcppCcdInterface> interface(inRcppCcdInterface);

    std::vector<IdType> indices = getIndices(interface, sexpBitCovariates);
    std::vector<double> residuals;
    std::vector<double> times;
    std::vector<int> strata;

    const int nCovariates = 1; // TODO generalize for multiple covariates
    const int dim = nCovariates + 1;
    std::vector<double> score(dim * (dim + 1));

    interface->getCcd().getSchoenfeldResiduals(indices[0],
                      &residuals, &times, &strata, &covariate, &score[0]);

    std::vector<double> gradient(dim);
    std::vector<double> hessian(dim * dim);

    for (int i = 0; i < dim; ++i) {
        gradient[i] = score[i];
        for (int j = 0; j < dim; ++j) {
            hessian[i * dim + j] = score[dim + i * dim + j];
        }
    }

    return List::create(
        Named("weights") = covariate,
        Named("gradient") = gradient,
        Named("hessian") = hessian,
        Named("residuals") = residuals,
        Named("times") = times
    );
}

// [[Rcpp::export(".cyclopsGetSchoenfeldResiduals")]]
Rcpp::DataFrame cyclopsGetSchoenfeldResiduals(SEXP inRcppCcdInterface,
                                              const SEXP sexpBitCovariates) {
    using namespace bsccs;
    XPtr<RcppCcdInterface> interface(inRcppCcdInterface);

    std::vector<IdType> indices = getIndices(interface, sexpBitCovariates);
    std::vector<double> residuals;
    std::vector<double> times;
    std::vector<int> strata;

    interface->getCcd().getSchoenfeldResiduals(indices[0],
                      &residuals, &times, &strata, nullptr, nullptr);

    return DataFrame::create(
        Named("residuals") = residuals,
        Named("times") = times,
        Named("strata") = strata
    );
}

// [[Rcpp::export(".cyclopsGetFisherInformation")]]
Eigen::MatrixXd cyclopsGetFisherInformation(SEXP inRcppCcdInterface, const SEXP sexpBitCovariates) {
	using namespace bsccs;
	XPtr<RcppCcdInterface> interface(inRcppCcdInterface);

// 	const int p = interface->getCcd().getBetaSize();
// 	std::vector<size_t> indices;
// 	for (int i = 0; i < p; ++i) indices.push_back(i);

    std::vector<IdType> indices;
    if (!Rf_isNull(sexpBitCovariates)) {

        const std::vector<double>& bitCovariates = as<std::vector<double>>(sexpBitCovariates);
    	ProfileVector covariates =  reinterpret_cast<const std::vector<int64_t>&>(bitCovariates); // as<ProfileVector>(sexpCovariates);
    	for (auto it = covariates.begin(); it != covariates.end(); ++it) {
	        size_t index = interface->getModelData().getColumnIndex(*it);
	        indices.push_back(index);
	    }
	} else {
		for (size_t index = 0; index < interface->getModelData().getNumberOfCovariates(); ++index) {
			indices.push_back(index);
		}
	}

    return interface->getCcd().computeFisherInformation(indices);
}

// U'U, U the score contributions of the given covariates summed by subject (by row without subjects)
// [[Rcpp::export(".cyclopsGetScoreCrossProduct")]]
Eigen::MatrixXd cyclopsGetScoreCrossProduct(SEXP inRcppCcdInterface, const std::vector<double>& bitCovariates) {
	using namespace bsccs;
	XPtr<RcppCcdInterface> interface(inRcppCcdInterface);

	ProfileVector covariates = reinterpret_cast<const std::vector<int64_t>&>(bitCovariates);
	std::vector<IdType> indices;
	for (auto it = covariates.begin(); it != covariates.end(); ++it) {
		indices.push_back(interface->getModelData().getColumnIndex(*it));
	}
	return interface->getCcd().computeScoreCrossProduct(indices);
}

// Internal (tests and timing): the second-order kernels over the given columns (all when NULL) at the
// current coefficients. trial = log likelihood at beta + t v without changing the state; committed = log
// likelihood after commitStep(t), after which the state is recomputed from beta. seconds per call
// (gradient, hessian, hv, trial, commit), each kernel run reps times.
// [[Rcpp::export(".cyclopsSecondOrder")]]
List cyclopsSecondOrder(SEXP inRcppCcdInterface, const SEXP sexpBitCovariates, const std::vector<double>& v,
                        double t, int reps) {
    using namespace bsccs;
    XPtr<RcppCcdInterface> interface(inRcppCcdInterface);
    CyclicCoordinateDescent& ccd = interface->getCcd();
    AbstractModelSpecifics& model = ccd.getModelSpecifics();

    std::vector<int> F;
    if (!Rf_isNull(sexpBitCovariates)) {
        const std::vector<double>& bitCovariates = as<std::vector<double>>(sexpBitCovariates);
        ProfileVector covariates = reinterpret_cast<const std::vector<int64_t>&>(bitCovariates);
        for (auto it = covariates.begin(); it != covariates.end(); ++it) {
            F.push_back(static_cast<int>(interface->getModelData().getColumnIndex(*it)));
        }
    } else {
        for (size_t index = 0; index < interface->getModelData().getNumberOfCovariates(); ++index) {
            F.push_back(static_cast<int>(index));
        }
    }
    if (v.size() != F.size()) {
        Rcpp::stop("v must have one value per covariate");
    }

    const double logLikelihood = ccd.getLogLikelihood(); // brings the state up to date
    if (!model.supportsSecondOrder() || !model.secondOrderPrepare(F)) {
        return List::create(_["supported"] = false);
    }

    const int times = std::max(1, reps);
    auto timed = [times](const std::function<void()>& f) {
        const auto start = std::chrono::steady_clock::now();
        for (int r = 0; r < times; ++r) {
            f();
        }
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / times;
    };
    std::vector<double> g, H, Hv;
    std::vector<double> seconds(5, 0.0);
    bool ok = true;
    seconds[0] = timed([&]() { ok = model.fullGradient(F, g) && ok; });
    seconds[1] = timed([&]() { ok = model.hessianBlock(F, H) && ok; });
    seconds[2] = timed([&]() { ok = model.hessianVector(F, v, Hv) && ok; });
    std::vector<double> diagonal; // (empty where the engine has no diagonal kernel)
    if (!model.hessianDiagonal(F, diagonal)) diagonal.clear();
    ok = model.setDirection(F, v) && ok;
    const double trial0 = model.trialLogLikelihood(0.0);
    double trial = 0.0;
    seconds[3] = timed([&]() { trial = model.trialLogLikelihood(t); });
    seconds[4] = timed([&]() { ok = model.commitStep(0.0) && ok; }); // a move of zero does the same work
    ok = model.commitStep(t) && ok;
    const double committed = model.getLogLikelihood(true); // weights are 1 when the fit has none
    ccd.makeDirty(); // recompute the state from beta
    ccd.getLogLikelihood();
    if (!ok) {
        return List::create(_["supported"] = false);
    }

    NumericMatrix hessian(F.size(), F.size());
    std::copy(H.begin(), H.end(), hessian.begin()); // both column-major
    return List::create(_["supported"] = ok, _["logLikelihood"] = logLikelihood,
                        _["gradient"] = g, _["hessian"] = hessian, _["hv"] = Hv, _["diagonal"] = diagonal,
                        _["trial0"] = trial0, _["trial"] = trial, _["committed"] = committed,
                        _["seconds"] = seconds);
}

// // [[Rcpp::export("test")]]
// void cyclopsTest(std::vector<int> map, std::vector<std::vector<int> > list) {
//     for(auto it = begin(map); it != end(map); ++it) {
//         std::cout << *it << std::endl;
//     }
//
//     for (auto it = begin(list); it != end(list); ++it) {
//         auto& vec = *it;
//         for (auto in = begin(vec); in != end(vec); ++in) {
//             std::cout << " " << *in;
//         }
//         std::cout << std::endl;
//     }
// }

// [[Rcpp::export(".cyclopsSetPrior")]]
void cyclopsSetPrior(SEXP inRcppCcdInterface, const std::vector<std::string>& priorTypeName,
        const std::vector<double>& variance, const std::vector<double>& laplaceFraction,
        SEXP excludeNumeric, SEXP sexpGraph,
        Rcpp::List sexpNeighborhood) {
	using namespace bsccs;

	XPtr<RcppCcdInterface> interface(inRcppCcdInterface);

//	priors::PriorType priorType = RcppCcdInterface::parsePriorType(priorTypeName);
 	ProfileVector exclude;
 	if (!Rf_isNull(excludeNumeric)) {

 	    const std::vector<double>& bitExcludeNumeric = as<std::vector<double>>(excludeNumeric);
 	    exclude = reinterpret_cast<const std::vector<int64_t>&>(bitExcludeNumeric);
 		//exclude = as<ProfileVector>(excludeNumeric);
 	}

 	HierarchicalChildMap map;
 	if (!Rf_isNull(sexpGraph)) {
 		map = as<HierarchicalChildMap>(sexpGraph);
 	}

 	NeighborhoodMap neighborhood;
 	if (!Rf_isNull(sexpNeighborhood)) {
 		for (int i = 0; i < sexpNeighborhood.size(); ++i) {
 			Rcpp::List element = sexpNeighborhood[i];

 		    const std::vector<double>& bitElement1 = as<std::vector<double>>(element[1]);
 		    double bitElement0 = element[0];
 		    IdType element0;
 		    std::memcpy(&element0, &bitElement0, sizeof(double));

 			neighborhood[
 			    // as<IdType>(element[0])
 			    element0
 			    ] = reinterpret_cast<const std::vector<IdType>&>(bitElement1); // as<ProfileVector>(element[1]);
 		}
 	}

    interface->setPrior(priorTypeName, variance, laplaceFraction, exclude, map, neighborhood);
}

#include "priors/PriorFunction.h"

class RcppPriorFunction : public bsccs::priors::PriorFunction {
public:
    using bsccs::priors::PriorFunction::ResultSet;
    using bsccs::priors::PriorFunction::Evaluation;

    RcppPriorFunction(Rcpp::Function function, const std::vector<double>& startingParameters) :
        PriorFunction(startingParameters), function(function) {
        // Do nothing
    }

protected:

    ResultSet execute(const Arguments& arguments) const {
        // std::cerr << "execute()" << std::endl;
        ResultSet results;

        lock.lock();
        const auto list = as<List>(function(arguments));
        lock.unlock();

        for (int i = 0; i < list.size(); ++i) {
            results.emplace_back(as<Evaluation>(list[i]));
        }

        return results;
    }

private:
    Rcpp::Function function;
    mutable bsccs::mutex lock;
};

// [[Rcpp::export(".cyclopsTestParameterizedPrior")]]
Rcpp::List cyclopsTestParameterizedPrior(Rcpp::Function& priorFunction,
                                   const std::vector<double>& startingParameters,
                                   const std::vector<int>& indices,
                                   const std::vector<double>& values) {
    RcppPriorFunction func(priorFunction, startingParameters);

    std::ostringstream stream;

    std::vector<int> valid;
    std::vector<std::vector<double>> evaluation;

    if (indices.size() != values.size()) {
        Rcpp::stop("Noncomforming test vectors");
    }

    auto parameter = func.getVarianceParameters();

    for (int i = 0;i < indices.size(); ++i) {

        if (indices[i] > 0) {
           parameter[indices[i] - 1].set(values[i]);
        }

        valid.push_back(func.isValid());
        evaluation.push_back(func(0));
    }

    return List::create(
        Rcpp::Named("valid") = valid,
        Rcpp::Named("evaluation") = evaluation
    );
}

// [[Rcpp::export(".cyclopsSetParameterizedPrior")]]
void cyclopsSetParameterizedPrior(SEXP inRcppCcdInterface,
                                  const std::vector<std::string>& priorTypeName,
                                  Rcpp::Function& priorFunction,
                                  const std::vector<double>& startingParameters,
                                  SEXP excludeNumeric) {
    using namespace bsccs;
    using namespace bsccs::priors;

    XPtr<RcppCcdInterface> interface(inRcppCcdInterface);

    ProfileVector exclude;
    if (!Rf_isNull(excludeNumeric)) {
        exclude = as<ProfileVector>(excludeNumeric);
    }

    PriorFunctionPtr abstractFunc = bsccs::make_shared<RcppPriorFunction>(
        as<Function>(priorFunction), startingParameters);

    interface->setParameterizedPrior(priorTypeName, abstractFunc, exclude);
}

// [[Rcpp::export(".cyclopsGetProfileLikelihood")]]
DataFrame cyclopsGetProfileLikelihood(SEXP inRcppCcdInterface,
                                 SEXP inCovariate,
                                 const std::vector<double> points,
                                 int threads, bool includePenalty,
                                 bool returnDerivatives,
                                 const std::vector<double>& startPoints,
                                 const std::vector<double>& startBetas,
                                 bool returnBetas,
                                 bool chain) {
    using namespace bsccs;
    XPtr<RcppCcdInterface> interface(inRcppCcdInterface);

    double bitCovariate = as<double>(inCovariate);
    IdType covariate;
    std::memcpy(&covariate, &bitCovariate, sizeof(double));
    //const IdType covariate = as<IdType>(inCovariate);

    const int J = interface->getCcd().getBetaSize();
    if (startBetas.size() != startPoints.size() * J) {
        interface->handleError("Starting solutions do not match the starting points");
    }

    std::vector<double> values(points.size());
    std::vector<double> derivatives(returnDerivatives ? points.size() : 0);
    std::vector<double> betas;

    interface->evaluateProfileModel(covariate, points, values,
                                    returnDerivatives ? &derivatives : nullptr,
                                    threads, includePenalty, startPoints, startBetas,
                                    returnBetas ? &betas : nullptr, chain);

    DataFrame result = returnDerivatives ?
        DataFrame::create(
            Rcpp::Named("point") = points,
            Rcpp::Named("value") = values,
            Rcpp::Named("derivative") = derivatives) :
        DataFrame::create(
            Rcpp::Named("point") = points,
            Rcpp::Named("value") = values);

    if (returnBetas) {
        NumericMatrix solutions(J, points.size());
        std::copy(betas.begin(), betas.end(), solutions.begin());
        result.attr("betas") = solutions;
    }
    return result;
}

// [[Rcpp::export(".cyclopsProfileModel")]]
List cyclopsProfileModel(SEXP inRcppCcdInterface, SEXP sexpCovariates, int threads, double threshold,
		bool override, bool includePenalty) {
	using namespace bsccs;
	XPtr<RcppCcdInterface> interface(inRcppCcdInterface);

	if (!Rf_isNull(sexpCovariates)) {

	    const std::vector<double>& bitCovariates = as<std::vector<double>>(sexpCovariates);
        ProfileVector covariates = reinterpret_cast<const std::vector<int64_t>&>(bitCovariates);
		//ProfileVector covariates = as<ProfileVector>(sexpCovariates);

		ProfileInformationMap profileMap;
        interface->profileModel(covariates, profileMap, threads, threshold, override, includePenalty);

        std::vector<double> lower;
        std::vector<double> upper;
        std::vector<int> evals;

        for (ProfileVector::const_iterator it = covariates.begin();
        		it != covariates.end(); ++it) {
            ProfileInformation info = profileMap[*it];
            lower.push_back(info.lower95Bound);
            upper.push_back(info.upper95Bound);
            evals.push_back(info.evaluations);
        }
        return List::create(
            Rcpp::Named("covariate") = covariates,
            Rcpp::Named("lower") = lower,
            Rcpp::Named("upper") = upper,
            Rcpp::Named("evaluations") = evals
        );
	}

	return List::create();
}

// [[Rcpp::export(".cyclopsPredictModel")]]
List cyclopsPredictModel(SEXP inRcppCcdInterface) {
	using namespace bsccs;
	XPtr<RcppCcdInterface> interface(inRcppCcdInterface);
	double timePredict = interface->predictModel();

	List list = List::create(
			Rcpp::Named("timePredict") = timePredict
		);
	RcppCcdInterface::appendRList(list, interface->getResult());
	return list;
}

// [[Rcpp::export(".cyclopsSetConvergenceType")]]
void cyclopsSetConvergenceType(SEXP inRcppCcdInterface, const std::string& convergenceType) {
    using namespace bsccs;
    XPtr<RcppCcdInterface> interface(inRcppCcdInterface);
    // Convergence control
    CCDArguments& args = interface->getArguments();
    args.modeFinding.convergenceType = RcppCcdInterface::parseConvergenceType(convergenceType);
}


// [[Rcpp::export(".cyclopsGetConvergenceType")]]
int cyclopsGetConvergenceType(SEXP inRcppCcdInterface) {
    using namespace bsccs;
    XPtr<RcppCcdInterface> interface(inRcppCcdInterface);
    // Convergence control
    CCDArguments& args = interface->getArguments();
    return args.modeFinding.convergenceType;
}


// [[Rcpp::export(".cyclopsSetControl")]]
void cyclopsSetControl(SEXP inRcppCcdInterface,
		int maxIterations, double tolerance, const std::string& convergenceType,
		bool useAutoSearch, int fold, int foldToCompute, double lowerLimit, double upperLimit, int gridSteps,
		const std::string& noiseLevel, int threads, int seed, bool resetCoefficients, double startingVariance,
        bool useKKTSwindle, int swindleMultipler, const std::string& selectorType, double initialBound,
        int maxBoundCount, const std::string& algorithm, bool doItAll, bool syncCV
		) {
	using namespace bsccs;
	XPtr<RcppCcdInterface> interface(inRcppCcdInterface);
	// Convergence control
	CCDArguments& args = interface->getArguments();
	args.modeFinding.maxIterations = maxIterations;
	args.modeFinding.tolerance = tolerance;
	args.modeFinding.convergenceType = RcppCcdInterface::parseConvergenceType(convergenceType);
    args.modeFinding.useKktSwindle = useKKTSwindle;
    args.modeFinding.swindleMultipler = swindleMultipler;
    args.modeFinding.initialBound = initialBound;
    args.modeFinding.maxBoundCount = maxBoundCount;
    args.modeFinding.doItAll = doItAll;

    // Set on every call: a "ccd" fit after an "mm" fit on the same data object runs CCD
    if (algorithm == "mm") {
        args.modeFinding.algorithmType = AlgorithmType::MM;
    } else if (algorithm == "auto") {
        args.modeFinding.algorithmType = AlgorithmType::AUTO;
    } else if (algorithm == "newton") {
        args.modeFinding.algorithmType = AlgorithmType::NEWTON;
    } else {
        args.modeFinding.algorithmType = AlgorithmType::CCD;
    }

	// Cross validation control
	args.crossValidation.useAutoSearchCV = useAutoSearch;
	args.crossValidation.fold = fold;
	args.crossValidation.foldToCompute = foldToCompute;
	args.crossValidation.lowerLimit = lowerLimit;
	args.crossValidation.upperLimit = upperLimit;
	args.crossValidation.gridSteps = gridSteps;
	args.crossValidation.startingVariance = startingVariance;
	args.crossValidation.selectorType = RcppCcdInterface::parseSelectorType(selectorType);
	args.crossValidation.syncCV = syncCV;

	NoiseLevels noise = RcppCcdInterface::parseNoiseLevel(noiseLevel);
	args.noiseLevel = noise;
	interface->setNoiseLevel(noise);
	args.threads = threads;
	args.seed = seed;
	args.resetCoefficients = resetCoefficients;
}

// Mode-finding options added after .cyclopsSetControl(); an option missing from the list keeps its value
// [[Rcpp::export(".cyclopsSetModeControl")]]
void cyclopsSetModeControl(SEXP inRcppCcdInterface, const List& options) {
	using namespace bsccs;
	XPtr<RcppCcdInterface> interface(inRcppCcdInterface);
	ModeFindingArguments& modeFinding = interface->getArguments().modeFinding;

	if (options.containsElementNamed("activeSetEvery")) {
		modeFinding.activeSetEvery = as<int>(options["activeSetEvery"]);
	}
	if (options.containsElementNamed("activeSetThreshold")) {
		modeFinding.activeSetThreshold = as<double>(options["activeSetThreshold"]);
	}
	if (options.containsElementNamed("adaptiveIntercept")) {
		modeFinding.adaptiveIntercept = as<bool>(options["adaptiveIntercept"]);
	}
	if (options.containsElementNamed("fallbackConvergenceType")) { // "": none
		const std::string type = as<std::string>(options["fallbackConvergenceType"]);
		modeFinding.fallbackConvergenceType = type.empty() ? -1 : RcppCcdInterface::parseConvergenceType(type);
	}
	if (options.containsElementNamed("fallbackTolerance")) {
		modeFinding.fallbackTolerance = as<double>(options["fallbackTolerance"]);
	}
	if (options.containsElementNamed("fallbackMaxIterations")) {
		modeFinding.fallbackMaxIterations = as<int>(options["fallbackMaxIterations"]);
	}
	if (options.containsElementNamed("mergeDuplicates")) {
		modeFinding.mergeDuplicates = as<bool>(options["mergeDuplicates"]);
	}
	if (options.containsElementNamed("newtonMemoryBudget")) { // MB
		modeFinding.newtonMemoryBudget = as<double>(options["newtonMemoryBudget"]) * 1024 * 1024;
	}
	if (options.containsElementNamed("plrCostModel")) {
		modeFinding.lrCostModel = as<std::string>(options["plrCostModel"]) == "lr";
	}
}

// Cross-validation options; an option missing from the list keeps its value
// [[Rcpp::export(".cyclopsSetCvControl")]]
void cyclopsSetCvControl(SEXP inRcppCcdInterface, const List& options) {
	using namespace bsccs;
	XPtr<RcppCcdInterface> interface(inRcppCcdInterface);
	CrossValidationArguments& cv = interface->getArguments().crossValidation;

	if (options.containsElementNamed("searchDirection")) {
		const std::string direction = as<std::string>(options["searchDirection"]);
		if (direction == "auto") {
			cv.searchDirection = 0;
		} else if (direction == "up") {
			cv.searchDirection = 1;
		} else if (direction == "down") {
			cv.searchDirection = -1;
		} else {
			Rcpp::stop("Unknown cross-validation search direction: " + direction);
		}
	}
	if (options.containsElementNamed("upStep")) {
		const double step = as<double>(options["upStep"]);
		if (!(step > 1.0 && std::isfinite(step))) {
			Rcpp::stop("Cross-validation upStep must be finite and greater than 1");
		}
		cv.upStep = step;
	}
	if (options.containsElementNamed("convergenceType")) {
		const std::string type = as<std::string>(options["convergenceType"]);
		cv.foldConvergenceType = type.empty() ? -1 : RcppCcdInterface::parseConvergenceType(type);
	}
	if (options.containsElementNamed("tolerance")) {
		cv.foldTolerance = as<double>(options["tolerance"]);
	}
	if (options.containsElementNamed("foldsFromDefaults")) {
		cv.foldsFromDefaults = as<bool>(options["foldsFromDefaults"]);
	}
	if (options.containsElementNamed("maxIterations")) {
		cv.foldMaxIterations = as<int>(options["maxIterations"]);
	}
	if (options.containsElementNamed("minIterations")) {
		cv.foldMinIterations = as<int>(options["minIterations"]);
	}
	if (options.containsElementNamed("warmStart")) {
		cv.warmStart = as<bool>(options["warmStart"]);
	}
	if (options.containsElementNamed("refine")) {
		cv.refineSearch = as<bool>(options["refine"]);
	}
	if (options.containsElementNamed("nullModelBound")) {
		cv.nullModelBound = as<bool>(options["nullModelBound"]);
	}
	if (options.containsElementNamed("keepPredictions")) {
		cv.keepPredictions = as<bool>(options["keepPredictions"]);
	}
	if (options.containsElementNamed("foldOfRow")) { // fold (0, 1, ...) of each row in data order; empty: random folds
		cv.foldOfRow = as<std::vector<int>>(options["foldOfRow"]);
	}
}

// Separation (D5) and the "gap" / "auto" / "newton" report of the last fit (Newton plan 2.7, 2.10)
static void appendNewtonReports(Rcpp::List& list, bsccs::RcppCcdInterface& rcppInterface) {
	using namespace Rcpp;
	bsccs::RcppCcdInterface* interface = &rcppInterface;
	// Columns are reported by covariate label, as in estimation$column_label (engine indices count an offset column)
	auto& data = interface->getModelData();
	auto label = [&data](int column) { return static_cast<double>(data.getColumnNumericalLabel(column)); };

	// Separated unpenalized coefficients (Newton plan 2.7, D5)
	const auto& divergent = interface->getCcd().getDivergentCoefficients();
	if (!divergent.empty()) {
		NumericVector labels(divergent.size());
		for (size_t i = 0; i < divergent.size(); ++i) {
			labels[i] = label(divergent[i]);
		}
		list["divergentCoefficients"] = labels;
	}

	// Merged exact-duplicate columns (Newton plan 2.8), representative first
	const auto& aliased = interface->getCcd().getAliasedColumns();
	if (!aliased.empty()) {
		List groups(aliased.size());
		for (size_t g = 0; g < aliased.size(); ++g) {
			NumericVector members(aliased[g].size());
			for (size_t m = 0; m < aliased[g].size(); ++m) {
				members[m] = label(aliased[g][m]);
			}
			groups[g] = members;
		}
		list["aliasedColumns"] = groups;
	}

	// What a "gap" / "auto" / "newton" fit did (Newton plan 2.10); replaces the shadow log's summary
	const auto& report = interface->getCcd().getConvergenceReport();
	if (report.present) {
		list["algorithm"] = report.algorithm;
		List convergence = List::create(_["gapEstimate"] = report.gapEstimate, _["certified"] = report.certified,
			_["certificate"] = report.certificate, _["tauEff"] = report.tauEff, _["R"] = report.R, _["gsc"] = report.gsc,
			_["lambda2Half"] = report.lambda2Half, _["cycles"] = report.cycles,
			_["newtonIterations"] = report.newtonIterations, _["newtonStart"] = report.newtonStart,
			_["hessians"] = report.hessians, _["fallbacks"] = report.fallbacks, _["costRatio"] = report.costRatio,
			_["droppedDirections"] = report.droppedDirections, _["ineligible"] = report.ineligible);
		convergence.push_back(report.solver, "solver"); // List::create takes at most 20 elements
		convergence.push_back(report.preconditioner, "preconditioner");
		convergence.push_back(report.hessianVectorProducts, "hessianVectorProducts");
		convergence.push_back(report.certificationProducts, "certificationProducts");
		convergence.push_back(report.rankDeficientFaceRounds, "rankDeficientFaceRounds");
		convergence.push_back(report.faceRounds, "faceRounds");
		convergence.push_back(report.dualChecks, "dualChecks");
		convergence.push_back(report.eigenFaceRounds, "eigenFaceRounds");
		convergence.push_back(report.budgetBytes, "budgetBytes");
		list["convergence"] = convergence;
	}
}

// CYCLOPS_ZVERIFY (debugging): the certified zero steps of the fit (its cross-validation folds included), each checked
static void appendZeroCertificates(List& list, const bsccs::CyclicCoordinateDescent& ccd, int64_t checkedBefore) {
	if (ccd.getVerifyZeroCertificates()) {
		list["zeroCertificates"] = static_cast<double>(ccd.getCheckedCertifiedVisits() - checkedBefore);
	}
}

// [[Rcpp::export(".cyclopsRunCrossValidation")]]
List cyclopsRunCrossValidationl(SEXP inRcppCcdInterface) {
	using namespace bsccs;

	XPtr<RcppCcdInterface> interface(inRcppCcdInterface);
	interface->getArguments().crossValidation.doFitAtOptimal = true;
	const int64_t checkedBefore = interface->getCcd().getCheckedCertifiedVisits();
	double timeUpdate = interface->runCrossValidation();

	interface->diagnoseModel(0.0, 0.0);

	List list = List::create(
			Rcpp::Named("interface")=interface,
			Rcpp::Named("timeFit")=timeUpdate
		);
	RcppCcdInterface::appendRList(list, interface->getResult());
	appendNewtonReports(list, *interface);
	appendZeroCertificates(list, interface->getCcd(), checkedBefore);

	// Out-of-fold predictions in data order, with the fold (0, 1, ...) that held each row out
	const auto& predictions = interface->getCcd().getCrossValidationPredictions();
	if (!predictions.empty()) {
		list["cvPredictions"] = List::create(
			Rcpp::Named("prediction") = predictions,
			Rcpp::Named("fold") = interface->getCcd().getCrossValidationPredictionFolds());
	}
	return list;
}

std::vector<XPtr<bsccs::RcppCcdInterface>> instances;

void checkInstanceNumber(int instance) {
    if (instance < 0 || instance >= instances.size()) {
        Rcpp::stop("Unknown instance number");
    }
}

bsccs::RcppCcdInterface* getInterface(int instance) {
    checkInstanceNumber(instance);
    return instances[instance];
}

// [[Rcpp::export(".cyclopsCacheForJava")]]
int cyclopsCacheForJava(SEXP inRcppCcdInterface) {
	using namespace bsccs;

	// TODO check to see if already cached
	instances.push_back(XPtr<RcppCcdInterface>(inRcppCcdInterface));

	return instances.size() - 1;
}

// [[Rcpp::export(".cyclopsClearCacheForJava")]]
void cyclopsClearCacheForJava() {
    using namespace bsccs;

    Rcpp::stop("Not yet implemented");
}

// [[Rcpp::export(".cyclopsFitModel")]]
List cyclopsFitModel(SEXP inRcppCcdInterface) {
	using namespace bsccs;

	XPtr<RcppCcdInterface> interface(inRcppCcdInterface);
	const int64_t checkedBefore = interface->getCcd().getCheckedCertifiedVisits();
	double timeUpdate = interface->fitModel();

	interface->diagnoseModel(0.0, 0.0);

	List list = List::create(
			Rcpp::Named("interface")=interface,
			Rcpp::Named("timeFit")=timeUpdate
		);
	RcppCcdInterface::appendRList(list, interface->getResult());

	appendZeroCertificates(list, interface->getCcd(), checkedBefore);

	// Observe-only stopping statistics (CYCLOPS_SHADOW; Newton plan, Phase 2)
	const auto& shadow = interface->getCcd().getShadowLog();
	if (!shadow.empty()) {
		const size_t n = shadow.size();
		IntegerVector cycle(n), rankDeficit(n);
		LogicalVector curvature(n);
		NumericVector f(n), stepDecrease(n), rhoHat(n), gHat(n), R(n), kktMaxR(n), lambda2Half(n), nu(n), gsc(n),
			RU(n), nuU(n), gscU(n), bracketLow(n), bracketHigh(n), consistency(n);
		for (size_t i = 0; i < n; ++i) {
			const auto& r = shadow[i];
			cycle[i] = r.cycle; curvature[i] = r.curvature; rankDeficit[i] = r.rankDeficit;
			f[i] = r.f; stepDecrease[i] = r.stepDecrease; rhoHat[i] = r.rhoHat; gHat[i] = r.gHat; R[i] = r.R;
			kktMaxR[i] = r.kktMaxR; lambda2Half[i] = r.lambda2Half; nu[i] = r.nu; gsc[i] = r.gsc; RU[i] = r.RU;
			nuU[i] = r.nuU; gscU[i] = r.gscU; bracketLow[i] = r.bracketLow; bracketHigh[i] = r.bracketHigh;
			consistency[i] = r.consistency;
		}
		list["shadow"] = DataFrame::create(_["cycle"] = cycle, _["curvature"] = curvature, _["f"] = f,
			_["stepDecrease"] = stepDecrease, _["rhoHat"] = rhoHat, _["gHat"] = gHat, _["R"] = R,
			_["kktMaxR"] = kktMaxR, _["lambda2Half"] = lambda2Half, _["nu"] = nu, _["gsc"] = gsc, _["RU"] = RU,
			_["nuU"] = nuU, _["gscU"] = gscU, _["bracketLow"] = bracketLow, _["bracketHigh"] = bracketHigh,
			_["consistency"] = consistency, _["rankDeficit"] = rankDeficit);

		// At the returned point: the smallest certified bound (R, gsc or the U-form gsc), else the Lambda^2 / 2
		// estimate, uncertified
		const auto& last = shadow.back();
		std::string certificate = "none";
		double estimate = NAN;
		const std::pair<const char*, double> bounds[] = {{"R", last.R}, {"gsc", last.gsc}, {"gscU", last.gscU}};
		for (const auto& bound : bounds) {
			if (std::isfinite(bound.second) && !(bound.second >= estimate)) {
				certificate = bound.first;
				estimate = bound.second;
			}
		}
		const bool certified = certificate != "none";
		if (!certified) {
			estimate = last.lambda2Half;
		}
		list["convergence"] = List::create(_["gapEstimate"] = estimate, _["certified"] = certified,
			_["certificate"] = certificate, _["R"] = last.R, _["gsc"] = last.gsc, _["gscU"] = last.gscU,
			_["lambda2Half"] = last.lambda2Half, _["kktMaxR"] = last.kktMaxR, _["cycles"] = last.cycle);
	}

	appendNewtonReports(list, *interface);
	return list;
}

// [[Rcpp::export(".cyclopsRunBootstrap")]]
List cyclopsRunBootstrap(SEXP inRcppCcdInterface, const std::string& outFileName, std::string& treatmentId, int replicates) {
    using namespace bsccs;

    XPtr<RcppCcdInterface> interface(inRcppCcdInterface);
    interface->getArguments().doBootstrap = true;
    interface->getArguments().outFileName = outFileName;
    interface->getArguments().replicates = replicates;

    // Save parameter point-estimates
    std::vector<double> savedBeta;
    for (int j = 0; j < interface->getCcd().getBetaSize(); ++j) {
        savedBeta.push_back(interface->getCcd().getBeta(j));
    } // TODO Handle above work in interface.runBootstrap
    double timeUpdate = interface->runBoostrap(savedBeta, treatmentId);

    interface->diagnoseModel(0.0, 0.0);

    List list = List::create(
        Rcpp::Named("interface")=interface,
        Rcpp::Named("timeFit")=timeUpdate,
        Rcpp::Named("samples")=interface->getCcd().getBootStrapInfo()
    );
    RcppCcdInterface::appendRList(list, interface->getResult());
    return list;
}

// // [[Rcpp::export(".cyclopsGetLogLikelihoodGradient")]]
// NumericVector cyclopsGetLogLikelihoodGradient(SEXP inRcppCcdInterface, int index) {
//     using namespace bsccs;
//
//     XPtr<RcppCcdInterface> interface(inRcppCcdInterface);
//
//     auto& ccd = interface->getCcd();
//     // auto& data = interface->getModelData();
//
//     // const auto offset = data.getHasOffsetCovariate();
//     const int offset = 0;
//
//     return ccd.getLogLikelihoodGradient(index + offset);
// }

// [[Rcpp::export(".cyclopsGetLogLikelihoodGradient")]]
NumericVector cyclopsGetLogLikelihoodGradient(SEXP inRcppCcdInterface) {
    using namespace bsccs;

    XPtr<RcppCcdInterface> interface(inRcppCcdInterface);

    auto& ccd = interface->getCcd();
    auto& data = interface->getModelData();


    const auto offset = data.getHasOffsetCovariate();
    const auto length = ccd.getBetaSize() - offset;

    NumericVector gradient(length);

    for (int i = 0; i < length; ++i) {
        gradient[i] = ccd.getLogLikelihoodGradient(i + offset);
    }

    return gradient;
}

// [[Rcpp::export(".cyclopsLogModel")]]
List cyclopsLogModel(SEXP inRcppCcdInterface) {
	using namespace bsccs;

	XPtr<RcppCcdInterface> interface(inRcppCcdInterface);

#if 0
	bool withASE = false;
	double timeLogModel = interface->logModel(withASE);

    CharacterVector names;
	names.push_back("interface");
	names.push_back("timeLog");
	CharacterVector oldNames = interface->getResult().attr("names");
	List list = List::create(interface, timeLogModel);
	for (int i = 0; i < interface->getResult().size(); ++i) {
		list.push_back(interface->getResult()[i]);
		names.push_back(oldNames[i]);
	}
	list.attr("names") = names;
#else
    auto start = bsccs::chrono::steady_clock::now();

	auto& ccd = interface->getCcd();
	auto& data = interface->getModelData();

	std::vector<double> labels;
	std::vector<double> values;
    auto index = data.getHasOffsetCovariate() ? 1 : 0;
    for ( ; index < ccd.getBetaSize(); ++index) {
        labels.push_back(data.getColumnNumericalLabel(index));
        values.push_back(ccd.getBeta(index));
    }

	auto end = bsccs::chrono::steady_clock::now();
	bsccs::chrono::duration<double> elapsed_seconds = end-start;
	double timeLog = elapsed_seconds.count();

//	gettimeofday(&time2, NULL);
//	auto timeLog = CcdInterface::calculateSeconds(time1, time2);
//    double timeLog = 0.0;

    List estimates = List::create(
        Named("column_label") = labels,
        Named("estimate") = values);

    List list = List::create(
        Named("interface") = interface,
        Named("timeLog") = timeLog,
        Named("estimation") = estimates
    );
#endif



	return list;

	// TODO Rewrite as single loop over getBeta()

	// names(estimates) = c("interface", "timeLog", "estimation")
	// names(estimates$estimation) = c("column_label", "estimate")

//         if (rowInfo.currentRow > 0 || !data.getHasOffsetCovariate()) {
//             out.addValue(data.getColumn(rowInfo.currentRow).getNumericalLabel()).addDelimitor();
//             out.addValue(ccd.getBeta(rowInfo.currentRow));

}

// [[Rcpp::export(".cyclopsInitializeModel")]]
List cyclopsInitializeModel(SEXP inModelData, const std::string& modelType, const std::string& computeDevice,
                            bool computeMLE = false, const std::string& fitter = "default") {
	using namespace bsccs;

	XPtr<AbstractModelData> rcppModelData(inModelData);
	XPtr<RcppCcdInterface> interface(
		new RcppCcdInterface(*rcppModelData));

	interface->getArguments().modelName = modelType;
	interface->getArguments().computeDevice.name = computeDevice;
	interface->getArguments().fitter = fitter;
	// fitter "super" shuffles the visiting order of normal-prior logistic fits; "default" keeps the cyclic order of the 3.7 kernels
	interface->getArguments().modeFinding.shuffleCoordinates = fitter == "super";
	if (computeMLE) {
		interface->getArguments().computeMLE = true;
	}
	double timeInit = interface->initializeModel();

//	bsccs::ProfileInformationMap profileMap;
//	// TODO Profile
//	bool withASE = false; //arguments.fitMLEAtMode || arguments.computeMLE || arguments.reportASE;
//	double timeLogModel = interface->logModel(profileMap, withASE);
//	std::cout << "Done log model" << std::endl;

	List list = List::create(
			Rcpp::Named("interface") = interface,
			Rcpp::Named("data") = rcppModelData,
			Rcpp::Named("timeInit") = timeInit
		);
	return list;
}

// // [[Rcpp::export(".cyclopsGetLogLikelihoodGradient")]]
// NumericVector cyclopsGetLogLikelihoodGradient(SEXP inRcppCcdInterface, int index) {
//     using namespace bsccs;
//
//     XPtr<RcppCcdInterface> interface(inRcppCcdInterface);
//
//     auto& ccd = interface->getCcd();
//     auto& data = interface->getModelData();
//
//     // const auto offset = data.getHasOffsetCovariate();
//     const int offset = 0;
//
//     return ccd.getLogLikelihoodGradient(index + offset);
// }

// [[Rcpp::export(".cyclopsGetLogLikelihoodHessianDiagonal")]]
NumericVector cyclopsGetLogLikelihoodHessianDiagonal(SEXP inRcppCcdInterface, SEXP sexpCovariates) {
    using namespace bsccs;

    XPtr<RcppCcdInterface> interface(inRcppCcdInterface);

    if (Rf_isNull(sexpCovariates)) {
        return NumericVector(0);
    }

    auto& ccd = interface->getCcd();
    auto& data = interface->getModelData();

    const std::vector<double>& bitCovariates = as<std::vector<double>>(sexpCovariates);
    ProfileVector covariates = reinterpret_cast<const std::vector<int64_t>&>(bitCovariates);

    NumericVector diagonals(covariates.size()); // filled in place: growing it copied the whole vector per column
    for (size_t i = 0; i < covariates.size(); ++i) {
        const int index = data.getColumnIndexByName(covariates[i]);
        if (index == -1) {
            std::stringstream error;
            error << "Variable " << covariates[i] << " not found.";
            interface->handleError(error.str());
        } else {
            diagonals[i] = -ccd.getHessianDiagonal(index);
        }
    }
    return diagonals;
}

namespace bsccs {

void RcppCcdInterface::appendRList(Rcpp::List& list, const Rcpp::List& append) {
	if (append.size() > 0) {
		CharacterVector names = list.attr("names");
		CharacterVector appendNames = append.attr("names");
		for (int i = 0; i < append.size(); ++i) {
			list.push_back(append[i]);
			names.push_back(appendNames[i]);
		}
		list.attr("names") = names;
	}
}

void RcppCcdInterface::handleError(const std::string& str) {
    Rcpp::stop(str);
}

bsccs::ConvergenceType RcppCcdInterface::parseConvergenceType(const std::string& convergenceName) {
	ConvergenceType type = GRADIENT;
	if (convergenceName == "gradient") {
		type = GRADIENT;
	} else if (convergenceName == "lange") {
		type = LANGE;
	} else if (convergenceName == "mittal") {
		type = MITTAL;
	} else if (convergenceName == "zhang") {
		type = ZHANG_OLES;
	} else if (convergenceName == "onestep") {
	    type = ONE_STEP;
	} else if (convergenceName == "kkt") {
	    type = KKT;
	} else if (convergenceName == "gap") {
	    type = GAP;
	} else {
		handleError("Invalid convergence type.");
	}
	return type;
}

bsccs::NoiseLevels RcppCcdInterface::parseNoiseLevel(const std::string& noiseName) {
	using namespace bsccs;
	NoiseLevels level = SILENT;
	if (noiseName == "silent") {
		level = SILENT;
	} else if (noiseName == "quiet") {
		level = QUIET;
	} else if (noiseName == "noisy") {
		level = NOISY;
	} else {
		handleError("Invalid noise level.");
	}
	return level;
}

bsccs::priors::PriorType RcppCcdInterface::parsePriorType(const std::string& priorName) {
	using namespace bsccs::priors;
	bsccs::priors::PriorType priorType = NONE;
	if (priorName == "none") {
		priorType = NONE;
	} else if (priorName == "laplace") {
		priorType = LAPLACE;
	} else if (priorName == "normal") {
		priorType = NORMAL;
	} else if (priorName == "barupdate") {
	    priorType = BAR_UPDATE;
	} else if (priorName == "jeffreys") {
	    priorType = JEFFREYS;
	} else if (priorName == "elasticnet") {
	    priorType = ELASTIC_NET;
	} else {
 		handleError("Invalid prior type.");
 	}
 	return priorType;
}

bsccs::SelectorType RcppCcdInterface::parseSelectorType(const std::string& selectorName) {
    using namespace bsccs;
	SelectorType selectorType = SelectorType::DEFAULT;
	if (selectorName == "default") {
		selectorType = SelectorType::DEFAULT;
	} else if (selectorName == "byPid") {
		selectorType = SelectorType::BY_PID;
	} else if (selectorName == "byRow") {
		selectorType = SelectorType::BY_ROW;
	} else if (selectorName == "bySubject") {
		selectorType = SelectorType::BY_SUBJECT;
	} else {
		handleError("Invalid selector type.");
	}
	 return selectorType;
}

bsccs::NormalizationType RcppCcdInterface::parseNormalizationType(const std::string& normalizationName) {
    using namespace bsccs;
    NormalizationType normalizationType = NormalizationType::STANDARD_DEVIATION;
    if (normalizationName == "stdev") {
        normalizationType = NormalizationType::STANDARD_DEVIATION;
    } else if (normalizationName == "max") {
        normalizationType = NormalizationType::MAX;
    } else if (normalizationName == "median") {
        normalizationType = NormalizationType::MEDIAN;
    } else if (normalizationName == "q95") {
        normalizationType = NormalizationType::Q95;
    } else {
        handleError("Invalid normalization type.");
    }
    return normalizationType;
}

//  static std::map<ModelType, std::string> modelTypeNames = {
//  	{ModelType::NORMAL, "ls"},
//  	{ModelType::POISSON, "pr"},
//  	{ModelType::LOGISTIC, "lr"},
//  	{ModelType::CONDITIONAL_LOGISTIC, "clr"},
//  	{ModelType::TIED_CONDITIONAL_LOGISTIC, "clr_exact"},
//  	{ModelType::CONDITIONAL_POISSON, "cpr"},
//  	{ModelType::SELF_CONTROLLED_MODEL, "sccs"},
//  	{ModelType::COX, "cox"},
//  	{ModelType::COX_RAW, "cox_raw"}
//  };

bsccs::ModelType RcppCcdInterface::parseModelType(const std::string& modelName) {
	// Parse type of model
 	bsccs::ModelType modelType =  bsccs::ModelType::NONE;
 	auto model = begin(modelTypeNames);
 	for ( ; model != end(modelTypeNames); ++model) {
 		if (modelName == model->second) {
 			modelType = model->first;
 			break;
 		}
 	}
 	if (model == end(modelTypeNames)) {
 		handleError("Invalid model type.");
 	}
 	return modelType;
}

void RcppCcdInterface::setNoiseLevel(bsccs::NoiseLevels noiseLevel) {
    using namespace bsccs;
    ccd->setNoiseLevel(noiseLevel);
    logger->setSilent(noiseLevel == bsccs::NoiseLevels::SILENT);
}

void RcppCcdInterface::setParameterizedPrior(const std::vector<std::string>& priorName,
                             bsccs::priors::PriorFunctionPtr& priorFunctionPtr,
                             const ProfileVector& flatPrior) {
    auto prior = makePrior(priorName, priorFunctionPtr, flatPrior);
    ccd->setPrior(prior);
}

priors::JointPriorPtr RcppCcdInterface::makePrior(const std::vector<std::string>& priorName,
                                                  bsccs::priors::PriorFunctionPtr& priorFunctionPtr,
                                                  const ProfileVector& flatPrior) {

    const auto dataLength = modelData->getNumberOfCovariates();

    const auto resultsLength = priorFunctionPtr->getMaxIndex();

    if ((dataLength != resultsLength) ||
        (priorName.size() != 1 && priorName.size() != dataLength)) {
        Rcpp::stop("Wrong prior dimensions");
    }

    auto first = bsccs::priors::makePrior(parsePriorType(priorName[0]),
                                          priorFunctionPtr, 0);
    auto prior = bsccs::make_shared<bsccs::priors::MixtureJointPrior>(first, dataLength);

    for (size_t i = 1; i < dataLength; ++i) {
        auto columnPrior = bsccs::priors::makePrior(parsePriorType(priorName[i]),
                                                    priorFunctionPtr, i);
        prior->changePrior(columnPrior, i);
    }

    return prior;
}

void RcppCcdInterface::setPrior(const std::vector<std::string>& basePriorName, const std::vector<double>& baseVariance,
		const std::vector<double>& baseLaplaceFraction,
		const ProfileVector& flatPrior, const HierarchicalChildMap& map, const NeighborhoodMap& neighborhood) {
	using namespace bsccs::priors;

	JointPriorPtr prior = makePrior(basePriorName, baseVariance, baseLaplaceFraction, flatPrior, map, neighborhood);
	ccd->setPrior(prior);
}

priors::JointPriorPtr RcppCcdInterface::makePrior(const std::vector<std::string>& basePriorName, const std::vector<double>& baseVariance,
		const std::vector<double>& baseLaplaceFraction,
		const ProfileVector& flatPrior, const HierarchicalChildMap& hierarchyMap, const NeighborhoodMap& neighborhood) {
	using namespace bsccs::priors;

    const size_t length = modelData->getNumberOfCovariates();

    // prior i, with its variance and (for an elastic net) its Laplace fraction: one for all priors or one each
    auto makeCovariatePrior = [&](size_t i) {
        const PriorType type = parsePriorType(basePriorName[i]);
        double laplaceFraction = 1.0;
        if (type == ELASTIC_NET) {
            const size_t n = baseLaplaceFraction.size();
            if (n != 1 && n <= i) {
                handleError("An elastic net prior needs a Laplace fraction");
            }
            laplaceFraction = baseLaplaceFraction[n == 1 ? 0 : i];
            if (!(laplaceFraction >= 0.0 && laplaceFraction <= 1.0)) {
                handleError("The Laplace fraction must be between 0 and 1");
            }
        }
        return CovariatePrior::makePrior(type, baseVariance[i], laplaceFraction);
    };

 	if (   flatPrior.size() == 0
 	    && hierarchyMap.size() == 0
        && neighborhood.size() == 0
        && basePriorName.size() == length
        && baseVariance.size() == length) {

        auto first = makeCovariatePrior(0);
        auto prior = bsccs::make_shared<MixtureJointPrior>(first, length);

        for (size_t i = 1; i < length; ++i) {
            auto columnPrior = makeCovariatePrior(i);
            prior->changePrior(columnPrior, i);
        }

//         std::cerr << "Constructed variable prior per column" << std::endl;

        return prior;
    }

    PriorPtr singlePrior = makeCovariatePrior(0);
    // singlePrior->setVariance(0, baseVariance[0]);

    JointPriorPtr prior;

 	if (flatPrior.size() == 0 && neighborhood.size() == 0) {
 		if (hierarchyMap.size() == 0) {
	 		prior = bsccs::make_shared<FullyExchangeableJointPrior>(singlePrior);
	 	} else {
			bsccs::shared_ptr<HierarchicalJointPrior> hPrior =
                bsccs::make_shared<HierarchicalJointPrior>(singlePrior, 2); //Depth of hierarchy fixed at 2 right now
                // TODO Check normal at top of hierarchy!
            PriorPtr classPrior = makeCovariatePrior(1);
			hPrior->changePrior(classPrior, 1);

			HierarchicalParentMap parentMap;
			for (size_t parent = 0; parent < hierarchyMap.size(); ++parent) {
				auto& vec = hierarchyMap[parent];
				std::for_each(begin(vec), end(vec), [&](int child) {
					parentMap.push_back(parent);
				});
			}
   		    hPrior->setHierarchy(
                parentMap,
                hierarchyMap
            );
			//hPrior->setVariance(0, baseVariance[0]);
			//hPrior->setVariance(1, baseVariance[1]);
            prior = hPrior;
	 	}
 	} else {
 		const int length =  modelData->getNumberOfCovariates();
 		bsccs::shared_ptr<MixtureJointPrior> mixturePrior = bsccs::make_shared<MixtureJointPrior>(
 						singlePrior, length
 				);

		if (flatPrior.size() > 0) {
			PriorPtr noPrior = bsccs::make_shared<NoPrior>();
			for (ProfileVector::const_iterator it = flatPrior.begin();
					it != flatPrior.end(); ++it) {
				int index = modelData->getColumnIndexByName(*it);
				if (index == -1) {
					std::stringstream error;
					error << "Variable " << *it << " not found.";
					handleError(error.str());
				} else {
					mixturePrior->changePrior(noPrior, index);
				}
			}
		}

 		if (neighborhood.size() > 0) {

			// shared across all index covariates
 			// PriorPtr classPrior = bsccs::priors::CovariatePrior::makePrior(parsePriorType(basePriorName[1]), baseVariance[1]);

 			VariancePtr baseVariance0 = singlePrior->getVarianceParameters()[0];
 		    VariancePtr baseVariance1 = CovariatePrior::makeVariance(baseVariance[1]);
 		    mixturePrior->addVarianceParameter(baseVariance1);

 			for (const auto& element : neighborhood) {
 				int index = modelData->getColumnIndexByName(element.first);
 				if (index == -1) {
 					std::stringstream error;
 					error << "Variable " << element.first << " not found.";
 					handleError(error.str());
 				} else {
 					std::vector<int> neighbors;
 					for (const auto i : element.second) {
 						int which = modelData->getColumnIndexByName(i);
 						if (which == -1) {
							std::stringstream error;
							error << "Variable " << element.first << " not found.";
							handleError(error.str());
 						} else {
 							neighbors.push_back(which);
 						}
 					}

 					PriorPtr fusedPrior = bsccs::make_shared<FusedLaplacePrior>(
 					    baseVariance0, baseVariance1, neighbors
 					);
 					mixturePrior->changePrior(fusedPrior, index);
 				}
 			}
 		}

 		prior = mixturePrior;
 		if (hierarchyMap.size() != 0) {
 			handleError("Mixtures of flat and hierarchical priors are not yet implemented.");
 		}
 	}
 	return prior;
}
// TODO Massive code duplicate (to remove) with CmdLineCcdInterface
void RcppCcdInterface::initializeModelImpl(
		AbstractModelData** modelData,
		CyclicCoordinateDescent** ccd,
		AbstractModelSpecifics** model) {

	 *modelData = &rcppModelData;

	// Parse type of model
	ModelType modelType = parseModelType(arguments.modelName);

	const std::string& deviceName = arguments.computeDevice.name;
	DeviceType deviceType = (deviceName == "native")
	    ? DeviceType::CPU : DeviceType::GPU;

	*model = AbstractModelSpecifics::factory(modelType, **modelData,
                                          deviceType, deviceName,
                                          arguments.fitter == "legacy");
	if (*model == nullptr) {
		handleError("Invalid model type.");
	}

 // Hierarchy management
// 	HierarchyReader* hierarchyData;
// 	if (arguments.useHierarchy) {
// 		hierarchyData = new HierarchyReader(arguments.hierarchyFileName.c_str(), *modelData);
// 	}


 	using namespace bsccs::priors;
//  	PriorPtr singlePrior;
//  	if (arguments.useNormalPrior) {
//  		singlePrior = bsccs::make_shared<NormalPrior>();
//  	} else if (arguments.computeMLE) {
//  		if (arguments.fitMLEAtMode) {
//  			handleError("Unable to compute MLE at posterior mode, if mode is not first explored.");
//  		}
//  		singlePrior = bsccs::make_shared<NoPrior>();
//  	} else {
//  		singlePrior = bsccs::make_shared<LaplacePrior>();
//  	}
//  	singlePrior->setVariance(0, arguments.hyperprior);

 	JointPriorPtr prior = nullptr;
//  	if (arguments.flatPrior.size() == 0) {
//  		prior = bsccs::make_shared<FullyExchangeableJointPrior>(singlePrior);
//  	} else {
//  		const int length =  (*modelData)->getNumberOfColumns();
//  		bsccs::shared_ptr<MixtureJointPrior> mixturePrior = bsccs::make_shared<MixtureJointPrior>(
//  						singlePrior, length
//  				);
//
//  		PriorPtr noPrior = bsccs::make_shared<NoPrior>();
//  		for (ProfileVector::const_iterator it = arguments.flatPrior.begin();
//  				it != arguments.flatPrior.end(); ++it) {
//  			int index = (*modelData)->getColumnIndexByName(*it);
//  			if (index == -1) {
//  				std::stringstream error;
//  				error << "Variable " << *it << " not found.";
//  				handleError(error.str());
//  			} else {
//  				mixturePrior->changePrior(noPrior, index);
//  			}
//  		}
//  		prior = mixturePrior;
//  	}

 	//Hierarchy prior
// 	if (arguments.useHierarchy) {
// 		std::shared_ptr<HierarchicalJointPrior> hierarchicalPrior = std::make_shared<HierarchicalJointPrior>(singlePrior, 2); //Depth of hierarchy fixed at 2 right now
// 		PriorPtr classPrior = std::make_shared<NormalPrior>();
// 		hierarchicalPrior->changePrior(classPrior,1);
//         hierarchicalPrior->setHierarchy(
//                 hierarchyData->returnGetParentMap(),
//                 hierarchyData->returnGetChildMap()
//             );
// 		hierarchicalPrior->setVariance(0,arguments.hyperprior);
// 		hierarchicalPrior->setVariance(1,arguments.classHierarchyVariance);
// 		prior = hierarchicalPrior;
// 	}

  logger = bsccs::make_shared<loggers::RcppProgressLogger>();
  error = bsccs::make_shared<loggers::RcppErrorHandler>();

 	*ccd = new CyclicCoordinateDescent(
         **modelData /* TODO Change to ref */,
         //bsccs::shared_ptr<ModelData>(*modelData),
         **model, prior, logger, error);

 	(*ccd)->setNoiseLevel(arguments.noiseLevel);

}

void RcppCcdInterface::predictModelImpl(CyclicCoordinateDescent *ccd, AbstractModelData *modelData) {

// 	bsccs::PredictionOutputWriter predictor(*ccd, *modelData);
//
//     result = List::create();
//     OutputHelper::RcppOutputHelper test(result);
//     predictor.writeStream(test);

    NumericVector predictions(ccd->getPredictionSize());
    //std::vector<double> predictions(ccd->getPredictionSize());
    ccd->getPredictiveEstimates(&predictions[0], NULL);

    if (modelData->getHasRowLabels()) {
        size_t preds = ccd->getPredictionSize();
        CharacterVector labels(preds);
        for (size_t i = 0; i < preds; ++i) {
            labels[i] = modelData->getRowLabel(i);
        }
        predictions.names() = labels;
    }
    result = List::create(
        Rcpp::Named("prediction") = predictions
    );

//     predictions.resize(ccd.getPredictionSize());
// 		ccd.getPredictiveEstimates(&predictions[0], NULL);

}

void RcppCcdInterface::logModelImpl(CyclicCoordinateDescent *ccd, AbstractModelData *modelData,
	    ProfileInformationMap& profileMap, bool withASE) {

 		// TODO Move into super-class
  	EstimationOutputWriter estimates(*ccd, *modelData);
  	estimates.addBoundInformation(profileMap);
  	// End move

		result = List::create();
		OutputHelper::RcppOutputHelper out(result);
  	estimates.writeStream(out);
}

void RcppCcdInterface::diagnoseModelImpl(CyclicCoordinateDescent *ccd, AbstractModelData *modelData,
		double loadTime,
		double updateTime) {

		result = List::create();
 		DiagnosticsOutputWriter diagnostics(*ccd, *modelData);
		OutputHelper::RcppOutputHelper test(result);
  	diagnostics.writeStream(test);
}

RcppCcdInterface::RcppCcdInterface(AbstractModelData& _rcppModelData)
	: rcppModelData(_rcppModelData), modelData(NULL), ccd(NULL), modelSpecifics(NULL) {
	arguments.noiseLevel = SILENT; // Change default value from command-line version
}

//RcppCcdInterface::RcppCcdInterface() {
//    // Do nothing
//}

RcppCcdInterface::~RcppCcdInterface() {
//	std::cout << "~RcppCcdInterface() called." << std::endl;
	if (ccd) delete ccd;
	if (modelSpecifics) delete modelSpecifics;
	// Do not delete modelData
}

} // namespace


// The fitter's presets for the settings a control leaves unset (FitterPresets): R's .resolveControl() calls this.
// NULL is unset (R makes an NA algorithm NULL). Errors come back as text, for R to stop() without a call
// [[Rcpp::export(".cyclopsResolveControl")]]
List cyclopsResolveControl(List control, SEXP modelType, SEXP nCovariates) {
    using namespace bsccs;
    auto set = [&control](auto& setting, const char* name) { // NULL or empty leaves the optional unset
        SEXP value = control.containsElementNamed(name) ? static_cast<SEXP>(control[name]) : R_NilValue;
        if (Rf_length(value) > 0) setting = as<typename std::decay_t<decltype(setting)>::value_type>(value);
    };
    ControlRequest q;
    std::optional<std::string> fitter;
    std::optional<bool> resetCoefficients;
    set(fitter, "fitter");
    set(resetCoefficients, "resetCoefficients");
    if (fitter) q.fitter = *fitter;
    q.resetCoefficients = resetCoefficients.value_or(false);
    if (!Rf_isNull(modelType)) q.modelType = as<std::string>(modelType);
    if (!Rf_isNull(nCovariates)) q.nCovariates = as<int>(nCovariates);
    set(q.algorithm, "algorithm");
    set(q.convergenceType, "convergenceType");
    set(q.tolerance, "tolerance");
    set(q.maxIterations, "maxIterations");
    set(q.cvConvergenceType, "cvConvergenceType");
    set(q.cvTolerance, "cvTolerance");
    set(q.cvMaxIterations, "cvMaxIterations");
    set(q.cvMinIterations, "cvMinIterations");
    set(q.cvSearchDirection, "cvSearchDirection");
    set(q.cvRefine, "cvRefine");
    set(q.cvNullModelBound, "cvNullModelBound");
    set(q.cvWarmStart, "cvWarmStart");
    set(q.activeSetEvery, "activeSetEvery");
    set(q.activeSetThreshold, "activeSetThreshold");
    set(q.adaptiveIntercept, "adaptiveIntercept");
    const ResolvedControl r = resolveControl(q);
    auto orNull = [](const auto& value) -> SEXP { return value ? wrap(*value) : R_NilValue; };
    return List::create(
        Named("error") = r.error,
        Named("warnings") = wrap(r.warnings),
        Named("algorithm") = r.algorithm,
        Named("convergenceType") = r.convergenceType,
        Named("tolerance") = r.tolerance,
        Named("maxIterations") = r.maxIterations,
        Named("cvConvergenceType") = orNull(r.cvConvergenceType),
        Named("cvTolerance") = orNull(r.cvTolerance),
        Named("cvMaxIterations") = orNull(r.cvMaxIterations),
        Named("cvMinIterations") = r.cvMinIterations,
        Named("cvSearchDirection") = r.cvSearchDirection,
        Named("cvUpStep") = r.cvUpStep,
        Named("cvRefine") = r.cvRefine,
        Named("cvNullModelBound") = r.cvNullModelBound,
        Named("cvWarmStart") = r.cvWarmStart,
        Named("activeSetEvery") = r.activeSetEvery,
        Named("activeSetThreshold") = r.activeSetThreshold,
        Named("adaptiveIntercept") = r.adaptiveIntercept,
        Named("fallbackConvergenceType") = r.fallbackConvergenceType,
        Named("fallbackTolerance") = orNull(r.fallbackTolerance),
        Named("fallbackMaxIterations") = orNull(r.fallbackMaxIterations),
        Named("foldsFromDefaults") = r.foldsFromDefaults);
}
