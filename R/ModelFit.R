# @file ModelFit.R
#
# Copyright 2016 Observational Health Data Sciences and Informatics
#
# This file is part of cyclops
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

#' @title Fit a Cyclops model
#'
#' @description
#' \code{fitCyclopsModel} fits a Cyclops model data object
#'
#' @details
#' This function performs numerical optimization to fit a Cyclops model data object.
#'
#' @param cyclopsData			A Cyclops data object
#' @template prior
#' @param control  A \code{"cyclopsControl"} object constructed by \code{\link{createControl}}
#' @param weights Vector of 0/1 weights for each data row
#' @param forceNewObject Logical, forces the construction of a new Cyclops model fit object
#' @param returnEstimates Logical, return regression coefficient estimates in Cyclops model fit object
#' @param startingCoefficients Vector of starting values for optimization
#' @param fixedCoefficients Vector of booleans indicating if coefficient should be fix
#' @param warnings Logical, report regularization warnings. A prior's \code{fitHook} gets it if it names an argument
#'                \code{warnings}
#' @param computeDevice String: Name of compute device to employ; defaults to \code{"native"} C++ on CPU
#' @param cvFolds Cross-validation folds to use instead of random ones when the prior uses cross-validation, and
#'                the folds of \code{returnCvPredictions} without it:
#'                a data frame with columns \code{rowId} and \code{fold}, for data built with row ids
#'                (\code{\link{convertToCyclopsData}}); for data from \code{\link{createCyclopsData}}, a vector with
#'                the fold of each row, in the order of the data. Every row with positive weight needs a fold; rows
#'                with weight 0 may have none. Folds may have any labels; their number is the number of folds (a
#'                different \code{fold} given to \code{\link{createControl}} is an error), and \code{control$seed} no
#'                longer matters for them. The rows of one stratum (\code{selectorType = "byPid"}) or subject
#'                (\code{"bySubject"}) must share a fold. Needs \code{cvRepetitions = 1}.
#' @param returnCvPredictions Logical: return in \code{fit$cvPredictions} the prediction of each row from a fit
#'                without its fold, on the scale of \code{predict()}. With cross-validation, each fold is refit at
#'                the selected variance, to the convergence criterion and tolerance of the final fit (needs
#'                \code{cvRepetitions = 1}). Without it (a fixed prior, or a prior with a \code{fitHook}), each fold
#'                of \code{cvFolds} is fit with the same prior on its training rows; a \code{fitHook} that names
#'                arguments \code{cvFolds} and \code{returnCvPredictions} gets them and returns the predictions
#'                itself. For \code{modelType} \code{"lr"}, \code{"pr"} and \code{"ls"}.
#'
#' @return
#' A list that contains a Cyclops model fit object pointer and an operation duration. With
#' \code{returnCvPredictions = TRUE}, also \code{cvPredictions}: a data frame with the \code{rowId},
#' \code{fold} and out-of-fold \code{prediction} (on the scale of \code{predict()}) of each data row, in data
#' order; \code{NA} for rows with weight 0 and where the refit of a fold failed. The variance was chosen on the
#' same folds, so measures of performance from these predictions are optimistic. Also \code{control}, the
#' control as given, and \code{prior}, the prior as used (after cross-validation, at the selected variance and
#' with \code{useCrossValidation = FALSE}), so that \code{fitCyclopsModel(cyclopsData, prior = fit$prior,
#' control = fit$control)} refits under the same settings without repeating the cross-validation.
#'
#' @references
#' Suchard MA, Simpson SE, Zorych I, Ryan P, Madigan D.
#' Massive parallelization of serial inference algorithms for complex generalized linear models.
#' ACM Transactions on Modeling and Computer Simulation, 23, 10, 2013.
#'
#' Simpson SE, Madigan D, Zorych I, Schuemie M, Ryan PB, Suchard MA.
#' Multiple self-controlled case series for large-scale longitudinal observational databases.
#' Biometrics, 69, 893-902, 2013.
#'
#' Mittal S, Madigan D, Burd RS, Suchard MA.
#' High-dimensional, massive sample-size Cox proportional hazards regression for survival analysis.
#' Biostatistics, 15, 207-221, 2014.
#'
#' @examples
#' ## Dobson (1990) Page 93: Randomized Controlled Trial :
#' counts <- c(18,17,15,20,10,20,25,13,12)
#' outcome <- gl(3,1,9)
#' treatment <- gl(3,3)
#' cyclopsData <- createCyclopsData(counts ~ outcome + treatment, modelType = "pr")
#' cyclopsFit <- fitCyclopsModel(cyclopsData, prior = createPrior("none"))
#' coef(cyclopsFit)
#' confint(cyclopsFit, c("outcome2","treatment3"))
#' predict(cyclopsFit)
#'
#' @export
fitCyclopsModel <- function(cyclopsData,
                            prior = createPrior("none"),
                            control = createControl(),
                            weights = NULL,
                            forceNewObject = FALSE,
                            returnEstimates = TRUE,
                            startingCoefficients = NULL,
                            fixedCoefficients = NULL,
                            warnings = TRUE,
							computeDevice = "native",
                            cvFolds = NULL,
                            returnCvPredictions = FALSE) {

    if ((!is.null(cvFolds) || returnCvPredictions) && !is.null(control$setHook)) {
        stop("cvFolds and returnCvPredictions are not available with control$setHook")
    }

    # Delegate to control$setHook if exists
    if (!is.null(control$setHook)) {
        return(control$setHook(cyclopsData, prior, control,
                               weights, forceNewObject, returnEstimates,
                               startingCoefficients, fixedCoefficients,
                               warnings = warnings, computeDevice = computeDevice))
    }

    # Delegate to prior$fitHook if exists; its loop of refits (BrokenAdaptiveRidge, IterativeHardThresholding,
    # createNonSeparablePrior) keeps coordinate descent unless an algorithm is given (Newton plan D1), or unless the
    # prior sets keepControl = TRUE: then the hook gets the control as given and chooses itself. A hook that names
    # arguments cvFolds and returnCvPredictions gets them and returns fit$cvPredictions itself; for any other hook
    # (... alone does not count: the hooks of BrokenAdaptiveRidge 1.0.2 and IterativeHardThresholding 1.0.3 pass ...
    # to functions without these arguments), out-of-fold predictions come from refitting it on each fold (below)
    if (!is.null(prior$fitHook)) {
        if (is.null(control$algorithm) && !isTRUE(prior$keepControl)) {
            control$algorithm <- "ccd"
        }
        hookArguments <- names(formals(prior$fitHook))
        takesFolds <- all(c("cvFolds", "returnCvPredictions") %in% hookArguments)
        runHook <- prior$fitHook
        if ("warnings" %in% hookArguments) { # likewise, only for a hook that names it
            runHook <- function(...) prior$fitHook(..., warnings = warnings)
        }
        if (takesFolds) {
            return(runHook(cyclopsData, prior, control,
                           weights, forceNewObject, returnEstimates,
                           startingCoefficients, fixedCoefficients,
                           cvFolds = cvFolds, returnCvPredictions = returnCvPredictions))
        }
        if (!returnCvPredictions) {
            if (!is.null(cvFolds)) {
                stop("This prior's fitHook does not take cvFolds; use returnCvPredictions = TRUE for ",
                     "out-of-fold predictions on these folds")
            }
            return(runHook(cyclopsData, prior, control,
                           weights, forceNewObject, returnEstimates,
                           startingCoefficients, fixedCoefficients))
        }
    }

    # Out-of-fold predictions without a hyperparameter search (a fixed prior, or a fitHook that does not take the
    # folds): the same fit on each fold's training rows predicts its held-out rows
    if (returnCvPredictions && (!is.null(prior$fitHook) || !prior$useCrossValidation)) {
        fit <- .fitWithFoldPredictions(cyclopsData, prior, control, weights, forceNewObject, returnEstimates,
                                       startingCoefficients, fixedCoefficients, warnings, computeDevice, cvFolds)
        fit$call <- match.call()
        return(fit)
    }

    cl <- match.call()

    # Check conditions
    .checkData(cyclopsData)

    if (getNumberOfRows(cyclopsData) < 1 ||
            getNumberOfStrata(cyclopsData) < 1 ||
            getNumberOfCovariates(cyclopsData) < 1) {
        stop("Data are incompletely loaded")
    }

    fitter <- .fitter(control)
    if (fitter == "legacy" && cyclopsData$modelType == "cox_counting") {
        stop("The legacy fitter does not handle start times; use createControl(fitter = \"default\")")
    }
    .checkInterface(cyclopsData, computeDevice =  computeDevice, forceNewObject = forceNewObject,
                    fitter = fitter)

    # Set up prior
    stopifnot(inherits(prior, "cyclopsPrior"))
    lowerBounds <- .lowerBounds(cyclopsData, prior$lowerBound)

    if (!is.null(prior$setHook)) {

        prior$setHook(cyclopsData, warnings, prior$variance) # Call-back

    } else {
        prior$exclude <- .checkCovariates(cyclopsData, prior$exclude)

        if (!is.null(prior$neighborhood)) {
            prior$neighborhood <- lapply(prior$neighborhood,
                                         function(element) {
                                             list(.checkCovariates(cyclopsData, element[[1]]),
                                                  .checkCovariates(cyclopsData, element[[2]]))
                                         })
        }

        if (prior$priorType[1] != "none" &&
            is.null(prior$graph) && # TODO Ignore hierarchical models for now
            .cyclopsGetHasIntercept(cyclopsData) &&
            !prior$forceIntercept) {
            interceptId <- bit64::as.integer64(.cyclopsGetInterceptLabel(cyclopsData))
            warn <- FALSE
            if (is.null(prior$exclude)) {
                prior$exclude <- c(interceptId)
                warn <- TRUE
            } else {
                if (!(interceptId %in% prior$exclude)) {
                    prior$exclude <- c(interceptId, prior$exclude)
                    warn <- TRUE
                }
            }
            if (warn && warnings) {
                warning("Excluding intercept from regularization")
            }
        }

        if (is.null(prior$graph)) {
            graph <- NULL
        } else {
            graph <- .makeHierarchyGraph(cyclopsData, prior$graph)
            if (length(prior$priorType) != length(prior$variance)) {
                stop("Prior types and variances have a dimensionality mismatch")
            }
            if (any(prior$priorType != "normal")) {
                stop("Only normal-normal hierarchies are currently supported")
            }
        }

        if (is.null(prior$neighborhood)) {
            neighborhood <- NULL
        } else {
            neighborhood <- prior$neighborhood
            if (length(prior$priorType) != length(prior$variance)) {
                stop("Prior types and variances have a dimensionality mismatch");
            }
            if (any(prior$priorType  != "laplace")) {
                stop("Only Laplace-Laplace fused neighborhoods are currently supported")
            }
        }

        if (is.null(graph) && is.null(neighborhood) && length(prior$priorType) > 1) {
            if (length(prior$priorType) != getNumberOfCovariates(cyclopsData)) {
                stop("Length of priors must equal the number of covariates")
            }
        }

        if (any(prior$priorType == "jeffreys")) {
            if (Cyclops::getNumberOfCovariates(cyclopsData) > 1) {
                stop("Jeffreys prior is currently only implemented for 1 covariate")
            }

            covariate <- Cyclops::getCovariateIds(cyclopsData)
            if (Cyclops::getCovariateTypes(cyclopsData, covariate) != "indicator") {
                count <- reduce(cyclopsData, covariate, power = 0)
                sum <- reduce(cyclopsData, covariate, power = 1)
                mean <- sum / count
                if (!(mean == 0.0 || mean == 1.0)) {
                    stop("Jeffreys prior is currently only implemented for indicator covariates")
                }
            }
        }

        .cyclopsSetPrior(cyclopsData$cyclopsInterfacePtr, prior$priorType, prior$variance,
                         as.numeric(prior$laplaceFraction), prior$exclude, graph, neighborhood)
    }
    # (always: clears the bounds an earlier fit on this interface set)
    .cyclopsSetLowerBounds(cyclopsData$cyclopsInterfacePtr, lowerBounds)

    if (control$selectorType == "auto") {
        if (cyclopsData$modelType %in% c("pr", "lr", "plr")) { # plr: a row is a subject
            control$selectorType <- "byRow"
        } else {
            rowsPerStratum <- (getNumberOfRows(cyclopsData) / getNumberOfStrata(cyclopsData))
            if (rowsPerStratum < getNumberOfStrata(cyclopsData)) {
                control$selectorType <- "byPid"
            } else {
                control$selectorType <- "byRow"
            }
        }
        # ls: rows are independent, as in lr and pr, so subjects go before strata (without strata, each row is one)
        if ((control$selectorType == "byRow" || cyclopsData$modelType == "ls") &&
            .cyclopsGetNumberOfSubjects(cyclopsData) > 0) {
            control$selectorType <- "bySubject"
        }
        if (prior$useCrossValidation && control$noiseLevel != "silent") {
            writeLines(paste("Using cross-validation selector type", control$selectorType))
        }
    }

    if (control$selectorType == "bySubject" && .cyclopsGetNumberOfSubjects(cyclopsData) == 0) {
        stop("selectorType = \"bySubject\" requires subjects from cluster() or outcomes$subjectId")
    }
    if (warnings && prior$useCrossValidation && control$selectorType == "byRow" &&
        cyclopsData$modelType %in% .conditionalModelTypes) {
        warning("In modelType = \"", cyclopsData$modelType, "\", a row of weight 0 still enters its stratum, so ",
                "folds by row do not hold out their rows; use selectorType = \"byPid\"")
    }

    if (control$cvRepetitions == "auto") { # plr: from its person-interval rows, as lr on the expanded rows
        rows <- if (cyclopsData$modelType == "plr") cyclopsData$numberOfPooledRows else getNumberOfRows(cyclopsData)
        control$cvRepetitions <- .getNumberOfRepetitions(rows)
    }

    folds <- NULL
    if (!is.null(cvFolds) || returnCvPredictions) {
        if (!prior$useCrossValidation) {
            stop("cvFolds without returnCvPredictions needs a prior with useCrossValidation = TRUE")
        }
        if (control$cvRepetitions != 1) {
            stop("cvFolds and returnCvPredictions need cvRepetitions = 1")
        }
        if (control$fold == -1) {
            stop("cvFolds and returnCvPredictions need fold > 0")
        }
    }
    if (returnCvPredictions && !(cyclopsData$modelType %in% c("lr", "pr", "ls"))) {
        stop("returnCvPredictions is available for modelType \"lr\", \"pr\" and \"ls\"")
    }
    if (!is.null(cvFolds)) {
        folds <- .foldOfRow(cyclopsData, cvFolds)
        if (isTRUE(control$foldGiven) && control$fold != length(folds$labels)) {
            stop("control$fold is ", control$fold, " but cvFolds has ", length(folds$labels), " folds")
        }
        control$fold <- length(folds$labels)
    }
    control$cvKeepPredictions <- returnCvPredictions
    # rows without a fold (-1) must have weight 0 (checked below); they take the fold of their stratum or subject
    control$cvFoldOfRow <- if (is.null(folds)) integer(0) else ifelse(is.na(folds$index), -1L, folds$index - 1L)

    # logistic "auto" with an L1 part in its prior (Laplace, or an elastic net with laplaceFraction > 0) keeps the
    # Newton-first path for final fits (and default duplicate merging); wide default CV search folds with active-set
    # cycling take the kkt-guided path on C++, while non-L1 priors run coordinate descent first throughout
    hasL1 <- any(prior$priorType == "laplace") ||
        (any(prior$priorType == "elasticnet") && any(as.numeric(prior$laplaceFraction) > 0))
    if (is.null(control$mergeDuplicates) && cyclopsData$modelType %in% c("lr", "plr") &&
        (is.null(control$algorithm) || identical(control$algorithm, "auto")) && hasL1) {
        control$mergeDuplicates <- TRUE
    }
    givenControl <- control # as given: a retry below resolves its own (the defaults filled in depend on the criterion)
    control <- .setControl(cyclopsData$cyclopsInterfacePtr, control, cyclopsData)
    threads <- control$threads

    if (!is.null(startingCoefficients)) {

        if (length(startingCoefficients) != getNumberOfCovariates(cyclopsData)) {
            stop("Must provide a value for each coefficient")
        }

        startingBeta <- startingCoefficients # the engine's, with the offset's 1 first; the refits below take the argument
        if (.cyclopsGetHasOffset(cyclopsData)) {
            startingBeta <- c(1.0, startingCoefficients)
        }

        .cyclopsSetBeta(cyclopsData$cyclopsInterfacePtr, startingBeta)
        .cyclopsSetStartingBeta(cyclopsData$cyclopsInterfacePtr, startingBeta)
    }

    if (!is.null(fixedCoefficients) || isTRUE(cyclopsData$hasFixedCoefficients)) {
        if (is.null(fixedCoefficients)) { # release the coefficients an earlier fit on this interface fixed
            fixedCoefficients <- rep(FALSE, getNumberOfCovariates(cyclopsData))
        }
        if (length(fixedCoefficients) != getNumberOfCovariates(cyclopsData)) {
            stop("Must provide a boolean for each coefficient")
        }

        offset <- ifelse(.cyclopsGetHasOffset(cyclopsData), 1, 0)
        .cyclopsSetFixedBetas(cyclopsData$cyclopsInterfacePtr, offset, fixedCoefficients %in% TRUE)
        assign("hasFixedCoefficients", any(fixedCoefficients), cyclopsData)
    }

    if (.cyclopsGetHasIntercept(cyclopsData) &&
        is.null(prior$fitHook) &&
        is.null(startingCoefficients)) {
        yMean <- mean(getYVector(cyclopsData))
        if (cyclopsData$modelType == "lr") {
            interceptValue <- log(yMean / (1 - yMean))
        } else if (cyclopsData$modelType == "plr") { # events per person-interval row, kept off 0 and 1
            rows <- cyclopsData$numberOfPooledRows
            yMean <- min(max(cyclopsData$numberOfPooledEvents / rows, 0.5 / rows), 1 - 0.5 / rows)
            interceptValue <- if (identical(cyclopsData$pooledLink, "cloglog")) log(-log(1 - yMean)) else
                log(yMean / (1 - yMean))
        } else if (cyclopsData$modelType == "pr") {
            interceptValue <- log(yMean)
        } else if (cyclopsData$modelType == "ls") {
            interceptValue <- yMean
        }
        betas <- c(interceptValue, rep(0.0, getNumberOfCovariates(cyclopsData) - 1))
        if (.cyclopsGetHasOffset(cyclopsData)) {
            betas <- c(1.0, betas)
        }
        .cyclopsSetBeta(cyclopsData$cyclopsInterfacePtr, betas)
        .cyclopsSetStartingBeta(cyclopsData$cyclopsInterfacePtr, betas)
    }

    # Handle weights

    weightsArgument <- weights # for a refit below: it sorts them again and leaves cyclopsData$weights to the data
    weightsUnsorted <- TRUE
    if (!is.null(cyclopsData$weights)) {
        if (!is.null(weights)) {
            warning("Using weights passed to fitCyclopsModel()")
        } else {
            weights <- cyclopsData$weights
            weightsUnsorted <- FALSE
        }
    }
    if (!is.null(weights)) {
        if (length(weights) != getNumberOfRows(cyclopsData)) {
            stop("Must provide a weight for each data row")
        }
        if (any(weights < 0)) {
            stop("Only non-negative weights are allowed")
        }

        if (weightsUnsorted) {
            if (!is.null(cyclopsData$sortOrder)) {
                weights <- weights[cyclopsData$sortOrder]
            }
            if (warnings && cyclopsData$modelType %in% .conditionalModelTypes) {
                mixed <- .mixedZeroWeightStrata(cyclopsData, weights)
                if (mixed > 0) {
                    warning(mixed, " strata have rows of weight 0 and rows of positive weight; in modelType = \"",
                            cyclopsData$modelType, "\", a row of weight 0 still enters its stratum")
                }
            }
        }

        .cyclopsSetWeights(cyclopsData$cyclopsInterfacePtr, weights)
    } else if (length(.cyclopsGetWeights(cyclopsData$cyclopsInterfacePtr)) > 0) {
        # this fit is unweighted: release the weights an earlier fit on this interface set
        .cyclopsSetWeights(cyclopsData$cyclopsInterfacePtr, NULL)
    }
    rowWeights <- if (is.null(weights)) rep(1, getNumberOfRows(cyclopsData)) else weights # data order
    if (!is.null(folds) && any(is.na(folds$index) & rowWeights > 0)) {
        stop(sum(is.na(folds$index) & rowWeights > 0), " data rows with positive weight have no fold in cvFolds")
    }

    # censorWeight check for the Fine-Gray model
    if (cyclopsData$modelType == "fgr" & is.null(cyclopsData$censorWeights)) {
        stop("Subject-specific censoring weights must be specified for modelType = 'fgr'.")
    }

    if (!is.null(cyclopsData$censorWeights)) {
        if (cyclopsData$modelType != 'fgr' && warnings) {
            warning(paste0("modelType = '", cyclopsData$modelType, "' does not use censorWeights. These weights will not be passed further."))
        }
        if (length(cyclopsData$censorWeights) != getNumberOfRows(cyclopsData)) {
            stop("Must provide a censorWeight for each data row")
        }
        if (any(cyclopsData$censorWeights < 0) || any(cyclopsData$censorWeights > 1)) {
            stop("Only weights between 0 and 1 are allowed for censorWeights")
        }
        .cyclopsSetCensorWeights(cyclopsData$cyclopsInterfacePtr, cyclopsData$censorWeights)
    }

    if (prior$useCrossValidation) {
        minCVData <- control$minCVData
        if (control$selectorType == "byRow" && minCVData > getNumberOfRows(cyclopsData)) {
            stop("Insufficient data count for cross validation")
        }
        if (control$selectorType == "byPid" && minCVData > getNumberOfStrata(cyclopsData)) {
            stop("Insufficient data count for cross validation")
        }
        if (control$selectorType == "bySubject" && minCVData > .cyclopsGetNumberOfSubjects(cyclopsData)) {
            stop("Insufficient data count for cross validation")
        }

        fit <- .cyclopsRunCrossValidation(cyclopsData$cyclopsInterfacePtr)
        if (warnings && !is.null(fit$cv_failed_folds) && fit$cv_failed_folds > 0) {
            warning(fit$cv_failed_folds, " cross-validation fold fits failed and were left out of the mean ",
                    "predictive log-likelihood at their variance")
        }
        if (!is.null(fit$cvPredictions)) {
            fit$cvPredictions <- .cvPredictionTable(cyclopsData, fit$cvPredictions, folds, rowWeights)
            failed <- is.na(fit$cvPredictions$prediction) & rowWeights > 0 # rows of weight 0 have none
            if (warnings && any(failed)) {
                warning("The refits of ", length(unique(fit$cvPredictions$fold[failed])),
                        " folds at the selected variance failed; their out-of-fold predictions are NA")
            }
        }
    } else {
        fit <- .cyclopsFitModel(cyclopsData$cyclopsInterfacePtr)
    }

    # POOR_BLR_STEP comes from the "gradient" criterion: explicit, the default, or the one a fit that could not take
    # Newton steps fell back to under "auto". Such a fit is refit under "lange" below, and the refit gives the warning
    # of separation
    usedType <- control$convergenceType
    if (isTRUE(nzchar(fit$convergence$ineligible)) && !is.null(control$fallbackConvergenceType)) {
        usedType <- control$fallbackConvergenceType
    }
    refit <- fit$return_flag == "POOR_BLR_STEP" && (is.null(usedType) || identical(usedType, "gradient"))

    if (!is.null(fit$aliasedColumns) || !is.null(fit$divergentCoefficients)) { # labels to names, one lookup
        ids <- as.character(getCovariateIds(cyclopsData))
        names <- .coefficientNames(cyclopsData)
        byLabel <- function(labels) names[match(as.character(bit64::as.integer64(labels)), ids)]
    }
    if (!is.null(fit$aliasedColumns)) { # merged exact duplicates (Newton plan 2.8), by name
        groups <- fit$aliasedColumns # one match() for all groups: each call hashes every covariate name
        members <- byLabel(unlist(groups, use.names = FALSE))
        fit$aliasedColumns <- unname(split(members, rep.int(seq_along(groups), lengths(groups))))
    }
    if (!is.null(fit$divergentCoefficients)) { # separation (D5): names, and a warning when the fit stands
        fit$divergentCoefficients <- byLabel(fit$divergentCoefficients)
        if (warnings && !refit) {
            warning("Separation: coefficient may be infinite (", paste(fit$divergentCoefficients, collapse = ", "), "); ",
                    "reported at its limit (fit$divergentCoefficients)")
        }
    }
    if (warnings && fit$return_flag == "MAX_ITERATIONS" && !is.null(fit$convergence) &&
        is.finite(fit$convergence$gapEstimate)) {
        warning("Reached maxIterations; the estimated gap to the optimum is ", signif(fit$convergence$gapEstimate, 3))
    }
    if (warnings && isTRUE(is.finite(fit$convergence$budgetBytes)) && isTRUE(fit$convergence$newtonIterations == 0)) {
        warning("Prox-Newton steps needed about ", signif(fit$convergence$budgetBytes / 2^20, 2), " MB, more than ",
                "newtonMemoryBudget = ", if (is.null(control$newtonMemoryBudget)) 1024 else control$newtonMemoryBudget, " MB, so the fit used coordinate ",
                "descent, which can be slow or stop short on correlated covariates; raise createControl(newtonMemoryBudget = )")
    }

    if (refit) {

        if (warnings) {
            warning("BLR convergence criterion failed; coefficient may be infinite")
        }

        cvRepetitions <- control$cvRepetitions
        control <- givenControl
        control$convergenceType <- "lange"
        if (prior$useCrossValidation) {
            # Refit only the final model at the selected variance; fold fits already fell back to "lange"
            cvFit <- fit
            prior$useCrossValidation <- FALSE
            prior$variance <- cvFit$variance
            fit <- .withoutRepeatedWarnings(fitCyclopsModel(cyclopsData = cyclopsData,
                                                            prior = prior,
                                                            control = control,
                                                            weights = weightsArgument,
                                                            forceNewObject = forceNewObject,
                                                            returnEstimates = returnEstimates,
                                                            startingCoefficients = startingCoefficients,
                                                            fixedCoefficients = fixedCoefficients,
                                                            warnings = warnings,
                                                            computeDevice = computeDevice))
            fit$cross_validation <- cvFit$cross_validation
            fit$cv_failed_folds <- cvFit$cv_failed_folds
            fit$cvPredictions <- cvFit$cvPredictions
            fit$cvRepetitions <- cvRepetitions
            return(fit)
        }
        return(.withoutRepeatedWarnings(fitCyclopsModel(cyclopsData = cyclopsData,
                                                        prior = prior,
                                                        control = control,
                                                        weights = weightsArgument,
                                                        forceNewObject = forceNewObject,
                                                        returnEstimates = returnEstimates,
                                                        startingCoefficients = startingCoefficients,
                                                        fixedCoefficients = fixedCoefficients,
                                                        warnings = warnings,
                                                        computeDevice = computeDevice)))
    }

    if (returnEstimates) {
        estimates <- .cyclopsLogModel(cyclopsData$cyclopsInterfacePtr)
        fit <- c(fit, estimates)
        fit$estimation <- as.data.frame(fit$estimation)
    }
    fit$call <- cl
    fit$cyclopsData <- cyclopsData
    fit$coefficientNames <- cyclopsData$coefficientNames
    if (!is.null(fixedCoefficients)) {
        fit$fixedCoefficients <- fixedCoefficients
    }
    fit$rowNames <- cyclopsData$rowNames
    fit$weights <- weights # data order; NULL when unweighted. For the Breslow baseline of Cox fits
    fit$outcomesVersion <- cyclopsData$outcomesVersion # NULL until updateOutcomes(); likewise
    fit$scale <- cyclopsData$scale
    fit$threads <- threads
    fit$seed <- control$seed
    fit$selectorType <- control$selectorType
    fit$hasLowerBounds <- length(lowerBounds) > 0 && any(is.finite(lowerBounds))
    # The settings of this fit, for a refit that keeps them (getCyclopsProfileLogLikelihood()): the control as given,
    # and the prior as used, at the variance cross-validation selected
    fit$control <- givenControl
    fit$prior <- prior

    if (prior$useCrossValidation) {
        fit$cvRepetitions <- control$cvRepetitions
        fit$prior$useCrossValidation <- FALSE
        fit$prior$variance <- fit$variance
    }

    class(fit) <- "cyclopsFit"
    return(fit)
}

#' @title Get full path to installed Cyclops library
#'
#' @description
#' \code{cyclopsLibraryFileName} returns the full path to the installed Cyclops .so/.dll file
#'
#' @return String
cyclopsLibraryFileName <- function() {
    normalizePath(system.file("libs", .Platform$r_arch,
                              paste0("Cyclops", .Platform$dynlib.ext),
                              package = "Cyclops"))
}

#' @title Place Cyclops model fit object in a persistent cache
#'
#' @description
#' \code{cacheCyclopsModelForJava} places a Cyclops model fit object into a persistent cache,
#' so that the object may be used across language-barriers.
#'
#' @param object    Cyclops model fit object
#'
#' @return Integer index of object in persistent cache
#'
#' @export
cacheCyclopsModelForJava <- function(object) {
    .checkInterface(object$cyclopsData, testOnly = TRUE)
    instance <- attr(object, "jniCache")

    if (is.null(instance)) {
        instance <- .cyclopsCacheForJava(object$cyclopsData$cyclopsInterfacePtr)
        bit::setattr(object, "jniCache", instance)
    }

    return(instance)
}

#' @title Clear the Cyclops persistent cache
#'
#' @description
#' \code{clearCyclopsModelCache} clears the persistent cache holding
#' Cyclops model fit objects that may be used across language-barriers.
#'
#' @export
clearCyclopsModelCache <- function() {
    stop("Not yet implemented")
}

.checkCovariates <- function(cyclopsData, covariates) {
    if (!is.null(covariates)) {
        saved <- covariates

        indices <- NULL

        if (inherits(covariates, "character")) {
            # Try to match names
            indices <- match(covariates, .coefficientNames(cyclopsData))
            covariates <- getCovariateIds(cyclopsData)[indices]
        }

        if (!bit64::is.integer64(covariates)) {
            covariates <- bit64::as.integer64(covariates)
        }

        if (any(is.na(covariates))) {
            stop("Unable to match all covariates: ", paste(saved, collapse = ", "))
        }

        attr(covariates, "indices") <- indices
    }
    covariates
}

# Names of the covariates with ids `covariates` (default: all, in model order) of a Cyclops data or fit
# object: the names loaded with the data, else the ids, with "(Intercept)" for id 0. Every function that
# names coefficients uses this, so that ids are matched, never taken for positions.
.coefficientNames <- function(object, covariates = NULL) {
    if (inherits(object, "cyclopsFit")) {
        ids <- bit64::as.integer64(object$estimation$column_label) # works after the data are gone
    } else {
        ids <- getCovariateIds(object)
    }
    names <- object$coefficientNames
    if (is.null(names)) {
        names <- as.character(ids)
        names[names == "0"] <- "(Intercept)"
    }
    if (!is.null(covariates)) {
        names <- names[match(as.character(bit64::as.integer64(covariates)), as.character(ids))]
    }
    names
}

.checkData <- function(x) {
    # Check conditions
    if (missing(x) || is.null(x$cyclopsDataPtr) || !inherits(x$cyclopsDataPtr, "externalptr")) {
        stop("Improperly constructed cyclopsData object")
    }
    if (.isRcppPtrNull(x$cyclopsDataPtr)) {
        stop("Data object is no longer initialized")
    }
}

.fitter <- function(control) { # controls created before fitter existed lack it
    if (is.null(control$fitter)) "default" else control$fitter
}

.dataFitter <- function(x) { # the fitter that built the interface of a cyclopsData object
    if (is.null(x$fitter)) "default" else x$fitter
}

.checkInterface <- function(x, computeDevice = "native", forceNewObject = FALSE, testOnly = FALSE,
                            fitter = NULL) {
    if (forceNewObject
        || is.null(x$cyclopsInterfacePtr)
        || !inherits(x$cyclopsInterfacePtr, "externalptr")
        || .isRcppPtrNull(x$cyclopsInterfacePtr)
        || (!is.null(fitter) && !identical(.dataFitter(x), fitter))
        #|| .cyclopsGetComputeDevice(x$cyclopsInterfacePtr) != computeDevice TODO is this necessary?
    ) {

        if (testOnly == TRUE) {
            stop("Interface object is not initialized")
        }

        if (computeDevice != "native") {
            stopifnot(computeDevice %in% listGPUDevices())
        }

        .checkSccsTime(x) # data loaded through SQL can get their time after their outcomes

        # Build interface
        if (is.null(fitter)) {
            fitter <- "default"
        }
        interface <- .cyclopsInitializeModel(x$cyclopsDataPtr, modelType = x$modelType, computeDevice,
                                             computeMLE = TRUE, fitter = fitter)
        # TODO Check for errors
        assign("cyclopsInterfacePtr", interface$interface, x)
        assign("fitter", fitter, x)
    }
}



#' @title Extract model coefficients
#'
#' @description
#' \code{coef.cyclopsFit} extracts model coefficients from an Cyclops model fit object
#'
#' @param object    Cyclops model fit object
#' @param rescale   Boolean: rescale coefficients for unnormalized covariate values
#' @param ignoreConvergence Boolean: return coefficients even if fit object did not converge
#' @param ...       Other arguments
#'
#' @return Named numeric vector of model coefficients.
#'
#' @export
coef.cyclopsFit <- function(object, rescale = FALSE, ignoreConvergence = FALSE, ...) {

    if (object$return_flag != "SUCCESS" && !ignoreConvergence) {
        stop("Cyclops estimation is null; suspect that estimation did not converge.")
    }

    result <- object$estimation$estimate
    names(result) <- .coefficientNames(object)

    if (!is.null(object$scale) && rescale) {
        result <- result * object$scale
    }
    result
}

#' @title Get hyperparameter
#'
#' @description
#' \code{getHyperParameter} returns the current hyper parameter in a Cyclops model fit object
#'
#' @param object    A Cyclops model fit object
#'
#' @template elaborateExample
#'
#' @export
getHyperParameter <- function(object) {
    if (inherits(object, "cyclopsFit")) {
        object$variance
    } else {
        NULL
    }
}

#' @title Extract log-likelihood
#'
#' @description
#' \code{logLik} returns the current log-likelihood of the fit in a Cyclops model fit object
#'
#' @param object    A Cyclops model fit object
#' @param ...       Additional arguments
#'
#' @template elaborateExample
#'
#' @export
logLik.cyclopsFit <- function(object, ...) {
    out <- object$log_likelihood
    attr(out, 'df') <- sum(!is.na(coefficients(object)))
    attr(out, 'nobs') <- getNumberOfRows(object$cyclopsData)
    class(out) <- 'logLik'
    out
}

#' @title Extract gradient
#'
#' @description
#' \code{gradient} returns the current gradient wrt the regression parameters of
#' the log-likelihood of the fit in a Cyclops model fit object
#'
#' @param object    A Cyclops model fit object
#'
#' @export
gradient <- function(object) {

    .checkInterface(object$cyclopsData, testOnly = TRUE)
    gradient <- .cyclopsGetLogLikelihoodGradient(object$interface)
    names(gradient) <- .coefficientNames(object)

    return(gradient)
}


#' @method print cyclopsFit
#' @title Print a Cyclops model fit object
#'
#' @description
#' \code{print.cyclopsFit} displays information about a Cyclops model fit object
#'
#' @param x    A Cyclops model fit object
#' @param show.call Logical: display last call to update the Cyclops model fit object
#' @param ...   Additional arguments
#'
#' @export
print.cyclopsFit <- function(x, show.call=TRUE ,...) {
    cat("Cyclops model fit object\n\n")

    if (show.call && !is.null(x$call)) {
        cat("Call: ",paste(deparse(x$call),sep="\n",collapse="\n"),"\n\n",sep="")
    }
    cat("           Model: ", x$cyclopsData$modelType, "\n", sep="")
    cat("           Prior: ", x$prior_info, "\n", sep="")
    cat("  Hyperparameter: ", paste(x$variance, collapse=" "), "\n", sep="")
    cat("     Return flag: ", x$return_flag, "\n", sep="")
    if (x$return_flag == "SUCCESS") {
        cat("Log likelikehood: ", x$log_likelihood, "\n", sep="")
        cat("       Log prior: ", x$log_prior, "\n", sep="")
    }
    if (!is.null(x$convergence) && !is.null(x$algorithm)) {
        conv <- x$convergence
        cat("       Algorithm: ", x$algorithm, if (conv$newtonIterations > 0)
            paste0(" (", conv$newtonIterations, " Newton iterations after ", conv$newtonStart, " cycles)"), "\n", sep="")
        if (is.finite(conv$gapEstimate)) {
            cat("    Gap estimate: ", signif(conv$gapEstimate, 3),
                if (conv$certified) paste0(" (certified, ", conv$certificate, ")") else " (not certified)", "\n", sep="")
        }
        if (nzchar(conv$ineligible)) {
            cat("      Newton off: ", conv$ineligible, "\n", sep="")
        }
    }
    invisible(x)
}

#' @title Create a Cyclops control object
#'
#' @description
#' \code{createControl} creates a Cyclops control object for use with \code{\link{fitCyclopsModel}}.
#'
#' @param maxIterations			Integer: maximum iterations of Cyclops to attempt before returning a failed-to-converge error.
#'                              \code{NULL} (default) means 1000, or 5000 with \code{convergenceType = "kkt"} or
#'                              \code{"gap"} (where Newton iterations count as iterations too)
#' @param tolerance					Numeric: maximum relative change in convergence criterion from successive iterations to achieve
#'                              convergence. \code{NULL} (default) means 1e-6, or 1e-4 with \code{convergenceType = "kkt"},
#'                              which measures it in standard-error units, or 1e-6 with \code{convergenceType = "gap"},
#'                              which measures the distance to the optimum of the log posterior, scaled by the mean
#'                              positive weight. For least squares, whose default criterion is \code{"kkt"}, a given
#'                              tolerance is in those units (a tighter one costs little more there); under
#'                              \code{fitter = "super"}, logistic regression ignores a tolerance given without
#'                              \code{convergenceType}, and a tolerance given without \code{convergenceType} is ignored
#'                              when the fit resolves to \code{"gap"} through \code{algorithm}
#' @param convergenceType		String: name of convergence criterion to employ (described in more detail below).
#'                              \code{NULL} (default) means \code{"gradient"}, \code{"kkt"} for logistic regression with
#'                              \code{fitter = "super"} and for least squares (\code{"ls"}) other than under
#'                              \code{fitter = "legacy"}, and \code{"gap"} with \code{algorithm = "auto"} or
#'                              \code{"newton"}. \code{"gap"} stops when a certified bound on the distance to the
#'                              optimum of the log posterior is below \code{tolerance}; it needs a model with
#'                              second-order kernels (so far \code{"cox"}, \code{"cox_counting"}, \code{"cpr"}, \code{"sccs"},
#'                              \code{"clr"}, \code{"lr"} and \code{"plr"} with the logit link, in double precision on the CPU) and normal, Laplace, elastic-net or no priors (Laplace logistic fits are certified by the duality gap and fits with a normal part on every free coefficient by the strong-convexity bound; other L1 fits stop on an estimate rather than a certified bound). For logistic regression, coordinate descent
#'                              under \code{"gap"} (\code{"ccd"}, \code{"auto"} with a prior that has no L1 part, \code{"auto"} with
#'                              lower bounds, and default cross-validation search folds of \code{"auto"} with L1/elastic-net
#'                              priors and active-set cycling, default for \code{>= 1000} covariates, on \code{"lr"} or
#'                              \code{"plr"} with \code{plrCostModel = "lr"})
#'                              runs as under \code{"kkt"} with \code{fitter = "super"}, and its \code{"kkt"} stop
#'                              (1e-4; 3e-3 in cross-validation folds of \code{"auto"}) triggers the certificate. When \code{"gap"} comes from the defaults of \code{"auto"}, certifying
#'                              past that stop may cost a tenth of the fit's work (or about a millisecond) when unbounded; beyond
#'                              it the fit stops there, as coordinate descent does, with
#'                              \code{fit$convergence$certificate = "none"} and the bound it has (cross-validation folds of \code{"auto"} stop at the \code{"kkt"} test without certifying, while bounded final fits with a duality-gap or strong-convexity certificate continue until certified)
#' @param cvType						String: name of cross validation search.
#' 													Option \code{"auto"} selects an auto-search following BBR.
#' 													Option \code{"grid"} selects a grid-search cross validation
#' @param fold							Numeric: Number of random folds to employ in cross validation
#' @param lowerLimit				Numeric: Lower prior variance limit for grid-search
#' @param upperLimit				Numeric: Upper prior variance limit for grid-search
#' @param gridSteps					Numeric: Number of steps in grid-search
#' @param cvRepetitions			Numeric: Number of repetitions of X-fold cross validation
#' @param minCVData					Numeric: Minimum number of data for cross validation
#' @param noiseLevel				String: level of Cyclops screen output (\code{"silent"}, \code{"quiet"}, \code{"noisy"})
#' @param threads               Numeric: Specify number of CPU threads to employ in cross-validation, and within a fit
#'                              for Cox models (building risk-set indices and gradients of coefficients at zero,
#'                              with results identical to one thread); default = 1 (auto = -1)
#' @param seed                  Numeric: Specify random number generator seed. A null value sets seed via \code{\link{Sys.time}}.
#' @param resetCoefficients     Logical: start every cross-validation fold fit from the starting coefficients.
#'                              With \code{FALSE} (default), \code{cvWarmStart} defaults to \code{TRUE}, so each
#'                              fold fit starts from that fold's solution at the nearest hyperparameter already
#'                              tried and results do not depend on \code{threads}. Under \code{fitter = "legacy"},
#'                              each model copy instead continues from the last fold fit it ran, as in Cyclops 3.7
#' @param startingVariance      Numeric: Starting variance for auto-search cross-validation; default = -1 (use estimate based on data;
#'                              with \code{cvSearchDirection = "up"} and a Laplace prior, the largest variance at which
#'                              every penalized coefficient is 0)
#' @param useKKTSwindle Logical: Use the Karush-Kuhn-Tucker conditions to limit search
#' @param tuneSwindle    Numeric: Size multiplier for active set
#' @param selectorType  String: name of exchangeable sampling unit for cross-validation and bootstrap.
#'                              Option \code{"byPid"} selects entire strata.
#'                              Option \code{"byRow"} selects single rows.
#'                              Option \code{"bySubject"} selects all rows of a subject (models with
#'                              subjects from \code{cluster()} or \code{outcomes$subjectId}).
#'                              If set to \code{"auto"}, \code{"byRow"} will be used for all models except conditional models where
#'                              the average number of rows per stratum is smaller than the number of strata;
#'                              \code{"bySubject"} replaces \code{"byRow"} when the data have subjects.
#'                              Least squares (\code{"ls"}) models use \code{"bySubject"} when the data have
#'                              subjects, and otherwise follow the rule of conditional models (without strata, each
#'                              row is its own stratum).
#' @param initialBound          Numeric: Starting trust-region size
#' @param maxBoundCount         Numeric: Maximum number of tries to decrease initial trust-region size
#' @param algorithm             String: name of fitting algorithm to employ: \code{"ccd"} (cyclic coordinate
#'                              descent), \code{"mm"}, \code{"auto"} (coordinate descent that switches to Newton
#'                              steps when they are projected to be cheaper, and back on failure; for logistic
#'                              regression under \code{"gap"} without an L1 prior, and on default cross-validation
#'                              search folds with L1/elastic-net priors and active-set cycling (default for \code{>= 1000}
#'                              covariates, on \code{"lr"} or \code{"plr"} with \code{plrCostModel = "lr"}), only
#'                              once coordinate descent has spent what four of them cost and is projected to need
#'                              much more, or stalls) or
#'                              \code{"newton"} (Newton steps after three coordinate-descent cycles). \code{NULL}
#'                              (default) means \code{"auto"} for \code{"cox"}, \code{"cox_counting"}, \code{"cpr"},
#'                              \code{"sccs"}, \code{"clr"}, \code{"lr"} and \code{"plr"} and \code{"ccd"} otherwise, under \code{fitter = "legacy"},
#'                              and for the refits of a prior with a \code{fitHook} (BrokenAdaptiveRidge, IterativeHardThresholding,
#'                              \code{\link{createNonSeparablePrior}}). Under \code{"auto"}, an explicit
#'                              \code{convergenceType} other than \code{"gap"} runs \code{"ccd"}; under
#'                              \code{"newton"}, it maps onto Newton iterations (\code{"gradient"}, \code{"lange"},
#'                              \code{"mittal"}: relative change of the objective; \code{"kkt"}: the largest
#'                              standardized gradient; \code{"onestep"}: one Newton iteration). A fit that cannot
#'                              take Newton steps stops with an error under \code{"newton"} or an explicit
#'                              \code{"gap"}, and otherwise runs \code{"ccd"} with the criterion it would have had,
#'                              noted in \code{fit$convergence$ineligible}
#' @param fitter                String: which fitting code to run. \code{"default"} runs the current code.
#'                              \code{"legacy"} runs the code of Cyclops 3.7, to reproduce earlier results: for
#'                              logistic regression (\code{"lr"}), the grouped models (\code{"cpr"}, \code{"sccs"},
#'                              \code{"clr"}, \code{"clr_efron"}, \code{"clr_exact"}), \code{"cox"} models on the
#'                              CPU, profile likelihoods and confidence intervals. Bug fixes apply to every fitter,
#'                              except that \code{"legacy"} keeps the earlier cross-validation score of
#'                              \code{"lr"} models (held-out cases only), which \code{"plr"} models take too. \code{"cox_counting"} models need another
#'                              fitter. \code{"super"} runs the code of \code{"default"} and changes how \code{"lr"}
#'                              and \code{"plr"} models are fit through the defaults of \code{convergenceType} and the
#'                              arguments below: cross-validation fold fits that start from each fold's previous
#'                              solution, an auto-search that steps down first and refines its result, and, for
#'                              coordinate descent (\code{algorithm = "ccd"}), the \code{"kkt"} convergence
#'                              criterion with fold fits to a looser \code{"kkt"} tolerance, active-set cycling for
#'                              1000 or more covariates, and adaptive intercept steps. Under \code{"auto"} and
#'                              \code{"newton"} its fold fits use the \code{"gap"} criterion of the final fit.
#'                              Least squares (\code{"ls"}) models use the \code{"kkt"} criterion, active-set
#'                              cycling, adaptive intercept steps and an auto-search that steps up from the
#'                              null-model variance and refines its result under \code{"default"} as well (the
#'                              earlier defaults depended on the units of the outcome, and their criterion could
#'                              stop far from the optimum); \code{"super"} adds cross-validation fold fits to a
#'                              \code{"kkt"} tolerance of 0.1
#' @param cvConvergenceType     String: convergence criterion of the cross-validation fold fits only.
#'                              \code{NULL} (default) means that of the final fit, or \code{"kkt"} for logistic
#'                              regression and least squares with \code{fitter = "super"} when the final fit uses
#'                              its \code{"kkt"} criterion. Under \code{algorithm = "auto"}, fold fits with a criterion
#'                              other than \code{"gap"} run \code{"ccd"}, as a final fit would
#' @param cvTolerance           Numeric: tolerance of the cross-validation fold fits only. \code{NULL} (default)
#'                              means 0.1 for least squares with \code{fitter = "super"} (with its \code{"kkt"}
#'                              criterion), 3e-3 with \code{cvConvergenceType = "kkt"}, 1e-5 with \code{"gap"}, 1e-6
#'                              with another \code{cvConvergenceType}, and \code{tolerance} without one
#' @param cvMaxIterations       Integer: maximum iterations of the cross-validation fold fits only.
#'                              \code{NULL} (default) means 5000 with \code{cvConvergenceType = "kkt"} or
#'                              \code{"gap"}, 1000 with another \code{cvConvergenceType}, and \code{maxIterations}
#'                              without one
#' @param cvMinIterations       Integer: minimum iterations of a cross-validation fold fit when
#'                              \code{cvConvergenceType}, \code{cvTolerance} or \code{cvMaxIterations} applies;
#'                              \code{NULL} (default) means 5
#' @param cvSearchDirection     String: first step of the auto-search from \code{startingVariance}: \code{"up"},
#'                              \code{"down"}, or \code{"auto"} (up below a variance of 1 and down above, as in
#'                              BBR). \code{NULL} (default) means \code{"down"} for logistic regression with
#'                              \code{fitter = "super"}, \code{"up"} for least squares (\code{"ls"}) other than
#'                              under \code{fitter = "legacy"}, and \code{"auto"} otherwise
#' @param cvRefine              Logical: after the auto-search stops, evaluate its estimate and refine it by
#'                              quadratic fits to the best point and its two neighbours, until the step is under
#'                              15% (at most three more evaluations). \code{NULL} (default) means \code{TRUE}
#'                              for logistic regression with \code{fitter = "super"} and for least squares other
#'                              than under \code{fitter = "legacy"}, and \code{FALSE} otherwise
#' @param cvNullModelBound      Logical: with a Laplace or elastic net prior, the auto-search never evaluates a
#'                              variance below the null-model variance, the largest at which every penalized
#'                              coefficient is 0 (where each fold fit is the same model and the search could stop
#'                              on a flat run of equal scores), and starts there if \code{startingVariance} lies
#'                              below it. \code{NULL} (default) means \code{TRUE} for logistic regression with
#'                              \code{fitter = "super"} and for least squares other than under
#'                              \code{fitter = "legacy"}, and \code{FALSE} otherwise
#' @param cvWarmStart           Logical: start each cross-validation fold fit from that fold's solution at the
#'                              nearest hyperparameter already tried; results do not depend on \code{threads}.
#'                              \code{NULL} (default) means \code{TRUE} for logistic regression and least squares
#'                              with \code{fitter = "super"}, and otherwise \code{TRUE} with
#'                              \code{resetCoefficients = FALSE} except under \code{fitter = "legacy"}
#' @param activeSetEvery        Integer: active-set cycling, which needs \code{convergenceType} or
#'                              \code{cvConvergenceType} \code{"kkt"} or \code{"gap"}. Cycles between full sweeps skip coordinates
#'                              that did not move, with a full sweep at least every \code{activeSetEvery}
#'                              cycles; 0 turns it off. \code{NULL} (default) means 10 with at least 1000
#'                              covariates for logistic regression with \code{fitter = "super"} or \code{"gap"}
#'                              and for least squares other than under \code{fitter = "legacy"}, and 0 otherwise
#' @param activeSetThreshold    Numeric: with active-set cycling, cycles between full sweeps also skip
#'                              coordinates whose last step, in standard-error units, was below this fraction of
#'                              the largest step of the last full sweep; with 0, they skip only coordinates with
#'                              a Laplace prior that are 0 and did not move. \code{NULL} (default) means 0.01
#' @param adaptiveIntercept     Logical: for logistic regression and least squares with an unpenalized intercept,
#'                              which needs \code{convergenceType} or \code{cvConvergenceType} \code{"kkt"} or \code{"gap"}:
#'                              take an extra Newton step on the intercept during a cycle whenever its predicted
#'                              gain per row of work reaches a quarter of that of the coordinate steps in the
#'                              previous cycle and its gradient, in standard-error units, exceeds the tolerance
#'                              (for least squares, after every coordinate step that moves, as such a step costs
#'                              no work over the rows). With many covariates the intercept otherwise lags behind
#'                              them. \code{NULL} (default) means \code{TRUE} for logistic regression with
#'                              \code{fitter = "super"} or \code{"gap"} and for least squares other than under
#'                              \code{fitter = "legacy"}, and \code{FALSE} otherwise
#' @param mergeDuplicates       Logical: fit each group of exactly duplicated columns (same rows and values, same
#'                              prior) as one coefficient. A normal prior's coefficients are reported as the equal
#'                              split of the group's total (the unique maximum), and a Laplace or no prior's with
#'                              the total on the group's first column; \code{fit$aliasedColumns} names the groups.
#'                              In logistic, Poisson and least-squares models, columns with a prior are compared on
#'                              the rows with positive weight: columns that differ only on rows of weight 0 (such as a
#'                              cross-validation fold's held-out rows) are duplicates for that fit, and their total is
#'                              reported as an equal split whatever the prior.
#'                              \code{NULL} (default) means \code{TRUE} with \code{algorithm = "newton"}, and with
#'                              \code{"auto"} except for logistic regression under \code{"gap"} with a prior that has no
#'                              L1 part (which runs coordinate descent first), and \code{FALSE} otherwise
#' @param newtonMemoryBudget    Numeric: memory budget, in MB (\eqn{2^{20}} bytes), of the dense working matrices of the
#'                              Newton and prox-Newton steps of \code{algorithm = "auto"} or \code{"newton"}: 24 bytes per entry of
#'                              the active-set Hessian (\eqn{24 |W|^2}: the matrix, its factor and workspace), plus the
#'                              row-wise copies of columns of the design and the Nystrom, Schur-bound and
#'                              conjugate-gradient work. Steps that would exceed it use conjugate gradients or
#'                              coordinate descent instead. It is a ceiling, not an allocation, and it holds per fit:
#'                              cross-validation folds or threads that run separate fits may each use it. The default
#'                              of 1024 allows active sets of up to about 6,700 columns. A Laplace fit that the budget
#'                              leaves without any Newton step warns, with the memory it needed in
#'                              \code{fit$convergence$budgetBytes}
#' @param plrCostModel          String: the cost model by which \code{algorithm = "auto"} prices a Newton step against
#'                              coordinate descent cycles for pooled logistic regression (\code{"plr"}). \code{"plr"} (default) prices the work of
#'                              \code{"plr"} itself, which is faster. \code{"lr"} prices the work of \code{"lr"} on the expanded person-interval
#'                              rows, so that a \code{"plr"} fit takes the steps, and reaches the coefficients and cross-validated variance, of
#'                              \code{"lr"} on those rows (with \code{"plr"}, they agree to the convergence tolerance). Other models ignore it
#' @param doItAll               Currently unused
#' @param syncCV                Currently unused
#'
#' Todo: Describe convegence types
#'
#' Convergence type \code{"kkt"} stops when the largest minimum-norm subgradient of the
#' log posterior over a cycle, in standard-error units, is below \code{tolerance} for two full cycles in a row
#' and then at the point returned.
#'
#' @return
#' A Cyclops control object of class inheriting from \code{"cyclopsControl"} for use with \code{\link{fitCyclopsModel}}.
#'
#' @template elaborateExample
#'
#' @export
createControl <- function(maxIterations = NULL,
                          tolerance = NULL,
                          convergenceType = NULL,
                          cvType = "auto",
                          fold = 10,
                          lowerLimit = 0.01,
                          upperLimit = 20.0,
                          gridSteps = 10,
                          cvRepetitions = 1,
                          minCVData = 100,
                          noiseLevel = "silent",
                          threads = 1,
                          seed = NULL,
                          resetCoefficients = FALSE,
                          startingVariance = -1,
                          useKKTSwindle = FALSE,
                          tuneSwindle = 10,
                          selectorType = "auto",
                          initialBound = 2.0,
                          maxBoundCount = 5,
                          algorithm = NULL,
                          fitter = "default",
                          cvConvergenceType = NULL,
                          cvTolerance = NULL,
                          cvMaxIterations = NULL,
                          cvMinIterations = NULL,
                          cvSearchDirection = NULL,
                          cvRefine = NULL,
                          cvNullModelBound = NULL,
                          cvWarmStart = NULL,
                          activeSetEvery = NULL,
                          activeSetThreshold = NULL,
                          adaptiveIntercept = NULL,
                          mergeDuplicates = NULL,
                          newtonMemoryBudget = 1024,
                          plrCostModel = "plr",
                          doItAll = TRUE,
                          syncCV = FALSE) {
    validCVNames = c("grid", "auto")
    stopifnot(cvType %in% validCVNames)

    validNLNames = c("silent", "quiet", "noisy")
    stopifnot(noiseLevel %in% validNLNames)
    stopifnot(threads == -1 || threads >= 1)
    stopifnot(startingVariance == -1 || startingVariance > 0)
    stopifnot(selectorType %in% c("auto","byPid", "byRow", "bySubject"))

    validAlgorithmNames = c("ccd", "mm", "auto", "newton")
    stopifnot(is.null(algorithm) || algorithm %in% validAlgorithmNames)
    stopifnot(fitter %in% c("legacy", "default", "super"))
    validConvergenceNames <- c("gradient", "lange", "mittal", "zhang", "onestep", "kkt", "gap")
    stopifnot(is.null(algorithm) || algorithm != "mm" || !identical(convergenceType, "gap"))
    stopifnot(is.null(convergenceType) || convergenceType %in% validConvergenceNames)
    stopifnot(is.null(tolerance) || tolerance >= 0) # 0 runs maxIterations cycles
    stopifnot(is.null(maxIterations) || maxIterations >= 1)
    stopifnot(is.null(cvConvergenceType) || cvConvergenceType %in% validConvergenceNames)
    stopifnot(is.null(cvTolerance) || cvTolerance > 0)
    stopifnot(is.null(cvMaxIterations) || cvMaxIterations >= 1)
    stopifnot(is.null(cvMinIterations) || cvMinIterations >= 0)
    stopifnot(is.null(cvSearchDirection) || cvSearchDirection %in% c("auto", "up", "down"))
    stopifnot(is.null(cvRefine) || is.logical(cvRefine))
    stopifnot(is.null(cvNullModelBound) || is.logical(cvNullModelBound))
    stopifnot(is.null(cvWarmStart) || is.logical(cvWarmStart))
    stopifnot(is.null(activeSetEvery) || activeSetEvery == 0 || activeSetEvery > 1)
    stopifnot(is.null(activeSetThreshold) || (activeSetThreshold >= 0 && activeSetThreshold < 1))
    stopifnot(is.null(adaptiveIntercept) || is.logical(adaptiveIntercept))
    stopifnot(is.null(mergeDuplicates) || is.logical(mergeDuplicates))
    stopifnot(is.numeric(newtonMemoryBudget), length(newtonMemoryBudget) == 1, newtonMemoryBudget > 0)
    stopifnot(length(plrCostModel) == 1, plrCostModel %in% c("plr", "lr"))

    structure(list(maxIterations = maxIterations,
                   tolerance = tolerance,
                   convergenceType = convergenceType,
                   autoSearch = (cvType == "auto"),
                   fold = fold,
                   foldGiven = !missing(fold), # cvFolds sets the number of folds: a different given one is an error
                   lowerLimit = lowerLimit,
                   upperLimit = upperLimit,
                   gridSteps = gridSteps,
                   minCVData = minCVData,
                   cvRepetitions = cvRepetitions,
                   noiseLevel = noiseLevel,
                   threads = threads,
                   seed = seed,
                   resetCoefficients = resetCoefficients,
                   startingVariance = startingVariance,
                   useKKTSwindle = useKKTSwindle,
                   tuneSwindle = tuneSwindle,
                   selectorType = selectorType,
                   initialBound = initialBound,
                   maxBoundCount = maxBoundCount,
                   algorithm = algorithm,
                   fitter = fitter,
                   cvConvergenceType = cvConvergenceType,
                   cvTolerance = cvTolerance,
                   cvMaxIterations = cvMaxIterations,
                   cvMinIterations = cvMinIterations,
                   cvSearchDirection = cvSearchDirection,
                   cvRefine = cvRefine,
                   cvNullModelBound = cvNullModelBound,
                   cvWarmStart = cvWarmStart,
                   activeSetEvery = activeSetEvery,
                   activeSetThreshold = activeSetThreshold,
                   adaptiveIntercept = adaptiveIntercept,
                   mergeDuplicates = mergeDuplicates,
                   newtonMemoryBudget = newtonMemoryBudget,
                   plrCostModel = plrCostModel,
                   doItAll = doItAll,
                   syncCV = syncCV),
              class = "cyclopsControl")
}

#' @title Create a Cyclops prior object
#'
#' @description
#' \code{createPrior} creates a Cyclops prior object for use with \code{\link{fitCyclopsModel}}.
#'
#' @param priorType     Character: specifies prior distribution.  See below for options
#' @param variance      Numeric: prior distribution variance
#' @param exclude       A vector of numbers or covariateId names to exclude from prior
#' @param graph         Child-to-parent mapping for a hierarchical prior
#' @param neighborhood  A list of first-order neighborhoods for a partially fused prior
#' @param useCrossValidation    Logical: Perform cross-validation to determine prior \code{variance}.
#' @param forceIntercept  Logical: Force intercept coefficient into prior
#' @param laplaceFraction Numeric between 0 and 1: for an \code{"elasticnet"} prior, the fraction of the penalty
#'                        that is Laplace (\code{alpha} in \code{glmnet}). Required for \code{"elasticnet"} and not
#'                        allowed for other prior types
#' @param lowerBound    Numeric: lower bounds on the coefficients, each 0 or negative (\code{-Inf}: none), as
#'                      \code{lower.limits} in \code{glmnet}. One number bounds every coefficient except the
#'                      intercept (whether or not it is excluded from the prior, including on intercept-only
#'                      models); otherwise one bound per covariate, intercept included, in the order of the
#'                      coefficients. \code{NULL} (the default): no bounds. See the section on lower bounds
#'
#' @section Lower bounds:
#'
#' With lower bounds the fit is the mode over the coefficients at or above their bounds: a coefficient that would
#' go below its bound stays at it (a bound of 0 keeps coefficients non-negative). Bounded coefficients need a
#' \code{"none"}, \code{"normal"}, \code{"laplace"} or \code{"elasticnet"} prior (not hierarchical, fused,
#' \code{"barupdate"} or \code{"jeffreys"}). The fit runs CPU coordinate descent without duplicate-column merging:
#' \code{algorithm = "auto"} does not take Newton steps when a free coefficient has a bound, and
#' \code{algorithm = "newton"}, \code{algorithm = "mm"} with \code{convergenceType = "gap"},
#' \code{useKKTSwindle = TRUE}, GPU/CUDA devices, and synchronized cross-validation (\code{syncCV}) are errors.
#' Convergence tests are one-sided at a bound: a coefficient at its bound is optimal when moving above the bound
#' does not increase the log posterior (its right derivative is non-positive). Under the \code{"gap"} criterion (including default \code{algorithm = "auto"}),
#' Laplace logistic fits are certified by the duality gap and fits with a normal part on every free coefficient by
#' the strong-convexity bound (for logistic regression, cross-validation search folds of default \code{"auto"} stop at the \code{"kkt"} test
#' without certifying); others stop uncertified, on the \code{"kkt"} test of coordinate descent (logistic
#' regression) or its estimate of the remaining decrease; so do fits whose unpenalized coefficient (the intercept)
#' has a bound. The reported log prior is that of the prior without the bounds. A start below a bound starts at the
#' bound; a coefficient fixed by \code{fixedCoefficients} keeps its value whatever its bound. When covariates are
#' normalized (\code{normalize}), finite negative bounds apply on the normalized scale (unlike
#' \code{glmnet(standardize = TRUE)}). Wald standard errors and robust variance (\code{vcov(..., type = "robust")})
#' do not account for boundary constraints.
#'
#' @section Prior types:
#'
#' We specify all priors in terms of their variance parameters.
#' Similar fitting tools for regularized regression often parameterize the Laplace distribution
#' in terms of a rate \code{"lambda"} per observation.
#' See \code{"glmnet"}, for example.
#'
#' variance = 2 * / (nobs * lambda)^2 or lambda = sqrt(2 / variance) / nobs
#'
#' The \code{"elasticnet"} prior penalizes each coefficient by
#' \code{lambda * (laplaceFraction * abs(beta) + (1 - laplaceFraction) / (2 * s) * beta^2)}, with
#' \code{lambda = sqrt(2 / variance)} as for the Laplace prior, and \code{s} the standard deviation of the outcome
#' (with divisor \code{nobs}) for \code{"ls"} models and 1 for other models, so that \code{"ls"} fits do not
#' depend on the units of the outcome. A \code{laplaceFraction} of 1 gives the Laplace prior and 0 a normal prior
#' with variance \code{s / lambda}. Cross-validation chooses the variance for a fixed \code{laplaceFraction}, as
#' \code{cv.glmnet} chooses \code{lambda} for a fixed \code{alpha}. The \code{glmnet} fit with
#' \code{standardize = FALSE} and the same \code{alpha} has \code{lambda = sqrt(2 / variance) / nobs} for
#' \code{"lr"} models and \code{sqrt(2 / variance) / (2 * nobs)} for \code{"ls"} models.
#'
#' @template elaborateExample
#'
#' @return
#' A Cyclops prior object of class inheriting from \code{"cyclopsPrior"} for use with \code{fitCyclopsModel}.
#'
#' @export
createPrior <- function(priorType,
                        variance = 1,
                        exclude = c(),
                        graph = NULL,
                        neighborhood = NULL,
                        useCrossValidation = FALSE,
                        forceIntercept = FALSE,
                        laplaceFraction = NULL,
                        lowerBound = NULL) {
    validNames = c("none", "laplace","normal", "barupdate", "hierarchical", "jeffreys", "elasticnet")
    stopifnot(priorType %in% validNames)
    if (any(priorType == "elasticnet")) {
        if (is.null(laplaceFraction)) {
            stop("An elastic net prior needs a laplaceFraction")
        }
        if (!is.numeric(laplaceFraction) || !(length(laplaceFraction) %in% c(1, length(priorType))) ||
            any(is.na(laplaceFraction) | laplaceFraction < 0 | laplaceFraction > 1)) {
            stop("laplaceFraction must be one number between 0 and 1, or one for each prior type")
        }
    } else if (!is.null(laplaceFraction)) {
        stop("laplaceFraction applies only to elastic net priors")
    }
    if (!is.null(lowerBound)) {
        if (!is.numeric(lowerBound) || !is.null(dim(lowerBound)) || length(lowerBound) < 1 ||
            any(is.na(lowerBound) | lowerBound > 0)) {
            stop("lowerBound must be numeric, with every bound 0 or negative (-Inf for none)")
        }
        if (any(is.finite(lowerBound)) && (!is.null(graph) || !is.null(neighborhood))) {
            stop("Lower bounds are not available with hierarchical or fused priors")
        }
    }
    if (!is.null(exclude)) {
        if (!inherits(exclude, "character") &&
                !inherits(exclude, "numeric") &&
                !inherits(exclude, "integer")
        ) {
            stop(cat("Unable to parse excluded covariates:"), exclude)
        }
    }

    if (length(priorType) != length(variance)) {
        stop("Prior types and variances have a dimensionality mismatch")
    }

    if (all(priorType == "none") && useCrossValidation) {
        stop("Cannot perform cross validation with a flat prior")
    }
    if (any(priorType == "barupdate") && useCrossValidation) {
        stop("Cannot perform cross valudation with BAR updates")
    }
    if (any(priorType == "hierarchical") && missing(graph)) {
        stop("Must provide a graph for a hierarchical prior")
    }
    if (!is.null(neighborhood)) {
        allNames <- unlist(neighborhood)
        if (!inherits(allNames, "character") &&
            !inherits(allNames, "numeric") &&
            !inherits(allNames, "integer")) {
            stop(cat("Unable to parse neighborhood covariates:"), allNames)
        }
    }
    structure(list(priorType = priorType, variance = variance, exclude = exclude,
                   graph = graph,
                   neighborhood = neighborhood,
                   useCrossValidation = useCrossValidation, forceIntercept = forceIntercept,
                   laplaceFraction = laplaceFraction, lowerBound = lowerBound),
              class = "cyclopsPrior")
}

# The lower bounds of createPrior(lowerBound) for the interface: one per coefficient, the offset's included (-Inf), or
# numeric(0) for none. One number bounds every coefficient except the intercept
.lowerBounds <- function(cyclopsData, lowerBound) {
    if (is.null(lowerBound)) {
        return(numeric(0))
    }
    count <- getNumberOfCovariates(cyclopsData)
    if (length(lowerBound) != 1 && length(lowerBound) != count) {
        stop("lowerBound must be one number or one bound per covariate (", count, ")")
    }
    if (all(lowerBound == -Inf)) {
        return(numeric(0))
    }
    if (length(lowerBound) == 1) {
        lowerBound <- rep(lowerBound, count)
        if (.cyclopsGetHasIntercept(cyclopsData)) {
            lowerBound[1] <- -Inf
        }
    }
    if (.cyclopsGetHasOffset(cyclopsData)) {
        lowerBound <- c(-Inf, lowerBound)
    }
    as.numeric(lowerBound)
}

# .cyclopsSetCoefficients <- function(object, coefficients) {
#     .checkInterface(object$cyclopsData, testOnly = TRUE)
#
#     if (length(coefficients) != getNumberOfCovariates(object$cyclopsData)) {
#         stop("Must provide a value for each coefficient")
#     }
#
#     if (.cyclopsGetHasOffset(object$cyclopsData)) {
#         coefficients <- c(1.0, coefficients)
#     }
#
#     .cyclopsSetBeta(object$cyclopsData$cyclopsInterfacePtr, coefficients)
# }

#' @title Compute predictive log-likelihood from a Cyclops model fit
#'
#' @description
#' \code{getCyclopsPredictiveLogLikelihood} returns the log-likelihood of a subset of the data in a Cyclops model fit object.
#'
#' @param object    A Cyclops model fit object
#' @param weights   Numeric vector: vector of 0/1 identifying subset (=1) of rows from \code{object} to use in computing the log-likelihood
#' @return The predictive log-likelihood
#'
#' @keywords internal
getCyclopsPredictiveLogLikelihood <- function(object, weights) {
    .checkInterface(object$cyclopsData, testOnly = TRUE)

    if (length(weights) != getNumberOfRows(object$cyclopsData)) {
        stop("Must provide a weight for each data row")
    }
    if (any(weights < 0)) {
        stop("Only non-negative weights are allowed")
    }

    if(!is.null(object$cyclopsData$sortOrder)) {
        weights <- weights[object$cyclopsData$sortOrder]
    }
    # TODO Remove code duplication with weights section of fitCyclopsModel

    .cyclopsGetNewPredictiveLogLikelihood(object$cyclopsData$cyclopsInterfacePtr, weights)
}

#' @title Get cross-validation information from a Cyclops model fit
#'
#' @description {getCrossValidationInfo} returns the predicted optimal cross-validation point and ordinate
#'
#' @param object A Cyclops model fit object
#'
#' @keywords internal
getCrossValidationInfo <- function(object) {
    info <- object$cross_validation

    if (is.na(info) || info == "") {
        stop("No cross-validation information is available")
    }

    values <- as.numeric(unlist(strsplit(info, " ")))
    list(ordinate = values[1],
         point = values[-1])
}

# The settings a control leaves to its fitter, model and algorithm: FitterPresets.cpp, shared with the Python
# package (it was .fitterSettings(), .resolveAlgorithm() and this function in R; the rules are documented there). A
# setting given to createControl() keeps its value, except algorithm and tolerance, which the rules can change.
.resolveControl <- function(control, modelType = NULL, nCovariates = NULL) {
    if (isTRUE(is.na(control$algorithm))) control$algorithm <- NULL # NA is unset
    r <- .cyclopsResolveControl(control, modelType, if (is.null(nCovariates)) NULL else as.integer(nCovariates))
    for (message in r$warnings) {
        warning(message, call. = FALSE)
    }
    if (nzchar(r$error)) {
        stop(r$error, call. = FALSE)
    }
    r[c("warnings", "error")] <- NULL
    control[names(r)] <- r
    control
}

# Cross-validation options of a resolved control
.cvControlOptions <- function(control) {
    valueOr <- function(value, default) if (is.null(value)) default else value
    list(searchDirection = control$cvSearchDirection,
         refine = control$cvRefine,
         nullModelBound = control$cvNullModelBound,
         convergenceType = valueOr(control$cvConvergenceType, ""),
         tolerance = valueOr(control$cvTolerance, -1),
         foldsFromDefaults = isTRUE(control$foldsFromDefaults),
         maxIterations = as.integer(valueOr(control$cvMaxIterations, -1)),
         minIterations = as.integer(control$cvMinIterations),
         warmStart = control$cvWarmStart,
         keepPredictions = isTRUE(control$cvKeepPredictions),
         foldOfRow = valueOr(control$cvFoldOfRow, integer(0))) # empty: random folds
}

# Evaluate fit, a refit within fitCyclopsModel(), without the warnings that the checks before a fit give again
.withoutRepeatedWarnings <- function(fit) {
    repeated <- paste("Excluding intercept from regularization", "Using weights passed to fitCyclopsModel",
                      "strata have rows of weight 0 and rows of positive weight", "does not use censorWeights",
                      sep = "|")
    withCallingHandlers(fit, warning = function(w) {
        if (grepl(repeated, conditionMessage(w), useBytes = TRUE)) invokeRestart("muffleWarning")
    })
}

# fitCyclopsModel(returnCvPredictions = TRUE) without a hyperparameter search: the fit (with its prior or fitHook)
# on each fold's training rows, which predicts the fold's held-out rows, then the fit on all rows, which is returned
# with fit$cvPredictions. The fit on all rows comes last, so the data object holds its state. Rows are in data order
# throughout; weights go to fitCyclopsModel() in the order it takes them
.fitWithFoldPredictions <- function(cyclopsData, prior, control, weights, forceNewObject, returnEstimates,
                                    startingCoefficients, fixedCoefficients, warnings, computeDevice, cvFolds) {
    if (is.null(cvFolds)) {
        stop("returnCvPredictions without a hyperparameter search needs cvFolds")
    }
    if (!(cyclopsData$modelType %in% c("lr", "pr", "ls"))) {
        stop("returnCvPredictions is available for modelType \"lr\", \"pr\" and \"ls\"")
    }
    .checkData(cyclopsData)
    folds <- .foldOfRow(cyclopsData, cvFolds)
    if (isTRUE(control$foldGiven) && control$fold != length(folds$labels)) {
        stop("control$fold is ", control$fold, " but cvFolds has ", length(folds$labels), " folds")
    }
    n <- getNumberOfRows(cyclopsData)
    order <- cyclopsData$sortOrder
    rowWeights <- rep(1, n) # data order
    if (!is.null(weights)) {
        if (length(weights) != n) {
            stop("Must provide a weight for each data row")
        }
        rowWeights <- if (is.null(order)) weights else weights[order]
    } else if (!is.null(cyclopsData$weights)) {
        rowWeights <- cyclopsData$weights
    }
    if (anyNA(rowWeights) || any(rowWeights < 0)) {
        stop("Only non-negative weights are allowed")
    }
    if (any(is.na(folds$index) & rowWeights > 0)) {
        stop(sum(is.na(folds$index) & rowWeights > 0), " data rows with positive weight have no fold in cvFolds")
    }
    for (k in seq_along(folds$labels)) {
        if (!any(rowWeights > 0 & !is.na(folds$index) & folds$index != k)) {
            stop("Fold ", folds$labels[k], " leaves no rows with positive weight to fit")
        }
    }
    asGiven <- function(w) { # data order -> the order fitCyclopsModel() takes weights in
        if (is.null(order)) w else replace(w, order, w)
    }
    # every fit starts where a new data object would (or from startingCoefficients), so neither the order of the
    # folds nor an earlier fit or evaluation of the data changes the results
    .checkInterface(cyclopsData, computeDevice = computeDevice, forceNewObject = forceNewObject)
    zero <- rep(0, getNumberOfCovariates(cyclopsData) + .cyclopsGetHasOffset(cyclopsData))
    if (.cyclopsGetHasOffset(cyclopsData)) {
        zero[1] <- 1
    }
    fit <- function(w, quietly) {
        if (is.null(startingCoefficients)) {
            .cyclopsSetBeta(cyclopsData$cyclopsInterfacePtr, zero)
            .cyclopsSetStartingBeta(cyclopsData$cyclopsInterfacePtr, zero)
        }
        run <- function() fitCyclopsModel(cyclopsData, prior = prior, control = control, weights = w,
                                          returnEstimates = returnEstimates, startingCoefficients = startingCoefficients,
                                          fixedCoefficients = fixedCoefficients, warnings = warnings && !quietly,
                                          computeDevice = computeDevice)
        if (!quietly) {
            return(run())
        }
        withCallingHandlers(run(), warning = function(w) { # the data's own weights, replaced by the fold's
            if (grepl("Using weights passed to fitCyclopsModel", conditionMessage(w))) invokeRestart("muffleWarning")
        })
    }
    prediction <- rep(NA_real_, n)
    failed <- 0
    for (k in seq_along(folds$labels)) {
        heldOut <- !is.na(folds$index) & folds$index == k
        foldFit <- tryCatch(fit(asGiven(rowWeights * (!is.na(folds$index) & folds$index != k)), quietly = TRUE),
                            error = function(e) NULL)
        # POOR_BLR_STEP: a whole cycle left the fit unchanged, so it started where coordinate descent ends. (Under the
        # "gradient" criterion it can mean less, but fitCyclopsModel() has refit those under "lange".) The
        # cross-validation driver keeps these fold fits too
        if (is.null(foldFit) || !(foldFit$return_flag %in% c("SUCCESS", "POOR_BLR_STEP"))) {
            failed <- failed + 1
            next
        }
        prediction[heldOut] <- as.numeric(predict(foldFit))[heldOut]
    }
    result <- fit(if (is.null(weights)) NULL else weights, quietly = FALSE)
    result$cvPredictions <- .cvPredictionTable(cyclopsData, list(prediction = prediction), folds, rowWeights)
    if (warnings && failed > 0) {
        warning("The fits of ", failed, " folds failed; their out-of-fold predictions are NA")
    }
    result
}

# Fold (1, ..., k) of each row in data order from fitCyclopsModel(cvFolds = ), and the fold labels
.foldOfRow <- function(cyclopsData, cvFolds) {
    n <- getNumberOfRows(cyclopsData)
    rowIds <- .cyclopsGetRowLabels(cyclopsData)
    rowIdOfRow <- NULL
    if (is.data.frame(cvFolds)) {
        if (!all(c("rowId", "fold") %in% colnames(cvFolds))) {
            stop("cvFolds needs columns rowId and fold")
        }
        if (is.null(rowIds)) {
            stop("These data have no row ids; give cvFolds as a vector with the fold of each row in data order")
        }
        rowId <- if (is.factor(cvFolds$rowId)) as.character(cvFolds$rowId) else cvFolds$rowId # not the factor codes
        keys <- as.character(bit64::as.integer64(rowId))
        if (anyDuplicated(keys)) {
            stop("cvFolds has duplicate rowIds")
        }
        index <- match(rowIds, keys) # NA: a row without a fold (allowed with weight 0)
        unknown <- sum(!(keys %in% rowIds))
        if (unknown > 0) {
            stop(unknown, " rowIds in cvFolds are not in the data")
        }
        fold <- cvFolds$fold[index]
        rowIdOfRow <- .rowIdsLike(rowIds, rowId)
    } else {
        if (!is.null(rowIds)) {
            stop("Give cvFolds as a data frame with columns rowId and fold: these data have row ids")
        }
        if (length(cvFolds) != n) {
            stop("cvFolds needs a fold for each of the ", n, " data rows")
        }
        fold <- cvFolds
        if (!is.null(cyclopsData$sortOrder)) {
            fold <- fold[cyclopsData$sortOrder]
        }
    }
    labels <- sort(unique(fold[!is.na(fold)]))
    if (length(labels) < 2) {
        stop("cvFolds needs at least two folds")
    }
    list(index = match(fold, labels), labels = labels, rowId = rowIdOfRow)
}

# Row ids (exact strings in Cyclops) in the type of `template` (that of cvFolds$rowId); numeric without one, or
# integer64 where an id needs more than 53 bits
.rowIdsLike <- function(labels, template = NULL) {
    if (is.null(template)) {
        wide <- bit64::as.integer64(labels)
        return(if (all(abs(as.numeric(wide)) < 2^53)) as.numeric(labels) else wide)
    }
    if (bit64::is.integer64(template)) return(bit64::as.integer64(labels))
    if (is.character(template)) return(labels)
    as.numeric(labels)
}

# fit$cvPredictions from the C++ result (data order, folds 1, ..., k)
.cvPredictionTable <- function(cyclopsData, cvPredictions, folds, rowWeights) {
    if (!is.null(folds) && !is.null(folds$rowId)) {
        rowId <- folds$rowId
    } else {
        rowId <- .cyclopsGetRowLabels(cyclopsData)
        rowId <- if (is.null(rowId)) cyclopsData$rowNames else .rowIdsLike(rowId)
        if (is.null(rowId)) { # a matrix without row names
            rowId <- seq_along(cvPredictions$prediction)
        }
    }
    fold <- cvPredictions$fold + 1L # C++ counts folds from 0
    if (!is.null(folds)) {
        fold <- folds$labels[folds$index] # NA for a row without a fold
    }
    prediction <- cvPredictions$prediction
    prediction[rowWeights == 0] <- NA # rows with weight 0 are in no fold's held-out rows
    data.frame(rowId = rowId, fold = fold, prediction = prediction)
}

# Mode-finding options of a resolved control. Exact duplicates are merged by default where Newton steps carry the fit
# ("newton", and "auto" for models other than logistic regression, whose "gap" runs coordinate descent first and
# takes Newton steps only where they pay; its face solves handle the singular faces of duplicates)
.mergeDuplicatesDefault <- function(control, modelType) {
    control$algorithm == "newton" ||
        (control$algorithm == "auto" && !(modelType %in% c("lr", "plr") && identical(control$convergenceType, "gap")))
}
.modeControlOptions <- function(control, modelType = NULL) {
    valueOr <- function(value, default) if (is.null(value)) default else value
    list(activeSetEvery = as.integer(control$activeSetEvery),
         activeSetThreshold = as.numeric(control$activeSetThreshold),
         adaptiveIntercept = as.logical(control$adaptiveIntercept),
         fallbackConvergenceType = valueOr(control$fallbackConvergenceType, ""),
         fallbackTolerance = as.numeric(valueOr(control$fallbackTolerance, 1E-6)),
         fallbackMaxIterations = as.integer(valueOr(control$fallbackMaxIterations, 1000)),
         mergeDuplicates = as.logical(valueOr(control$mergeDuplicates, .mergeDuplicatesDefault(control, modelType))),
         newtonMemoryBudget = as.numeric(valueOr(control$newtonMemoryBudget, 1024)),
         plrCostModel = as.character(valueOr(control$plrCostModel, "plr")))
}

.setControl <- function(cyclopsInterfacePtr, control, cyclopsData = NULL) {
    if (!missing(control)) {
        stopifnot(inherits(control, "cyclopsControl"))
        control <- .resolveControl(control,
                                   modelType = if (is.null(cyclopsData)) NULL else cyclopsData$modelType,
                                   nCovariates = if (is.null(cyclopsData)) NULL else getNumberOfCovariates(cyclopsData))

        if (is.null(control$seed)) {
            control$seed <- as.integer(Sys.time())
        }

        .cyclopsSetControl(cyclopsInterfacePtr, control$maxIterations, control$tolerance,
                           control$convergenceType, control$autoSearch, control$fold,
                           (control$fold * control$cvRepetitions),
                           control$lowerLimit, control$upperLimit, control$gridSteps,
                           control$noiseLevel, control$threads, control$seed, control$resetCoefficients,
                           control$startingVariance, control$useKKTSwindle, control$tuneSwindle,
                           control$selectorType, control$initialBound, control$maxBoundCount,
                           control$algorithm, control$doItAll, control$syncCV
                          )
        .cyclopsSetCvControl(cyclopsInterfacePtr, .cvControlOptions(control))
        .cyclopsSetModeControl(cyclopsInterfacePtr,
                               .modeControlOptions(control, if (is.null(cyclopsData)) NULL else cyclopsData$modelType))
        return(control)
    }

    return(NULL)
}

#' @title Extract standard errors
#'
#' @description
#' \code{getSEs} extracts asymptotic standard errors for specific covariates from a Cyclops model fit object.
#'
#' @details This function first computes the (partial) Fisher information matrix for
#' just the requested covariates and then returns the square root of the diagonal elements of
#' the inverse of the Fisher information matrix.  These are the asymptotic standard errors
#' when all possible covariates are included.
#' When the requested covariates do not equate to all coefficients in the model,
#' then interpretation is more challenging.
#'
#' @param object    A Cyclops model fit object
#' @param covariates    Integer or string vector: list of covariates for which asymptotic standard errors are wanted
#'
#' @return Vector of standard error estimates, named by covariate; \code{NA} for aliased covariates (a singular
#' Fisher information), with a warning
#'
#' @export
getSEs <- function(object, covariates) {
    .checkInterface(object$cyclopsData, testOnly = TRUE)
    covariates <- .checkCovariates(object$cyclopsData, covariates)
    if (getNumberOfCovariates(object$cyclopsData) != length(covariates)) {
        warning("Asymptotic standard errors are only valid if computed for all covariates simultaneously")
    }

    fisherInformation <- .cyclopsGetFisherInformation(object$cyclopsData$cyclopsInterfacePtr, covariates)
    ses <- sqrt(diag(.invertInformation(fisherInformation)))
    names(ses) <- .coefficientNames(object, covariates)
    ses
}

#' @title Run bootstrap for Cyclops model parameters
#'
#' @details
#' Bootstrap samples resample the units given by the fit's \code{selectorType} (see \code{\link{createControl}}),
#' so models with subjects resample whole subjects by default. Units whose rows all have weight zero
#' are not resampled: each sample draws as many units as the fit uses.
#' Replicates run in parallel on the \code{threads} of the fit's \code{\link{createControl}}. Whatever the number of
#' threads, each replicate draws the same resample and starts from the coefficients of the fit (or from the starting
#' values, with \code{resetCoefficients = TRUE}), so the estimates do not depend on the threads. A replicate whose fit
#' fails (most often under separation) gives \code{NA} estimates, with a warning that counts them; \code{failed} in
#' the result holds their number. Dropping them (\code{na.rm = TRUE}) conditions on the replicates that converged,
#' which can narrow the intervals a great deal.
#'
#' In conditional models (\code{"clr"}, \code{"clr_efron"}, \code{"clr_exact"}, \code{"cpr"} and \code{"sccs"}), a row of
#' weight 0 still enters its stratum, so a fit with \code{selectorType = "byRow"} warns: its samples leave rows of
#' weight 0 inside strata.
#'
#' @param object          A fitted Cyclops model object
#' @param replicates      Numeric: number of bootstrap samples
#' @param ciCoverage      Numeric (0-1): coverage proportion for bootstrap confidence intervals
#' @param na.rm           Logical: strip out bootstrap replicates with NA values (most likely without a finite
#'                        estimate). Otherwise they stay in \code{samples}, and the summary of a coefficient with NA
#'                        samples is \code{NA}
#'
#' @export
runBootstrap <- function(object, replicates, ciCoverage = 0.95, na.rm = FALSE) {
    .checkInterface(object$cyclopsData, testOnly = TRUE)
    if (identical(object$selectorType, "byRow") && object$cyclopsData$modelType %in% .conditionalModelTypes) {
        warning("In modelType = \"", object$cyclopsData$modelType, "\", a row of weight 0 still enters its stratum, ",
                "so samples by row are not fits of the resampled rows; use selectorType = \"byPid\"")
    }
    bs <- .cyclopsRunBootstrap(object$cyclopsData$cyclopsInterfacePtr, "", "1", replicates) # TODO Remove unneeded arguments

    if (.cyclopsGetHasOffset(object$cyclopsData)) {
        bs$samples <- bs$samples[(replicates + 1):length(bs$samples)]
    }

    bs$samples <- matrix(bs$samples, nrow = replicates)

    colnames(bs$samples) <- .coefficientNames(object)
    bs$samples <- as_tibble(bs$samples)

    bs$failed <- sum(!stats::complete.cases(bs$samples))
    if (bs$failed > 0) {
        warning(bs$failed, " of ", replicates, " bootstrap replicates failed and have NA estimates; ",
                if (na.rm) "they are dropped" else "the summary of their coefficients is NA (na.rm = TRUE drops them)")
    }

    if (na.rm) {
        bs$samples <- bs$samples %>% tidyr::drop_na()
    }

    epsilon <- 1 - ciCoverage
    quantileOrNA <- function(x, probs) if (anyNA(x)) NA_real_ else stats::quantile(x, probs = probs)

    bs$summary <- data.frame(
        original = coef(object),
        bias = sapply(bs$samples, mean) - coef(object),
        std_err = sapply(bs$samples, function(x) { sqrt(stats::var(x)) }),
        bpi_lower = sapply(bs$samples, quantileOrNA, probs = epsilon / 2),
        bpi_upper = sapply(bs$samples, quantileOrNA, probs = 1 - epsilon / 2)
    )

    return(bs)
}

#' @title Confidence intervals for Cyclops model parameters
#'
#' @description
#' \code{confinit.cyclopsFit} profiles the data likelihood to construct confidence intervals of
#' arbitrary level. Usually it only makes sense to do this for variables that have not been regularized.
#' With \code{method = "robust"} it returns Wald intervals from the cluster-robust variance
#' (\code{vcov(object, type = "robust")}) instead.
#'
#' @param object    A fitted Cyclops model object
#' @param parm      A specification of which parameters require confidence intervals,
#'                  either a vector of numbers of covariateId names
#' @param level     Numeric: confidence level required
## @param control   A Cyclops \code{\link{control}} object
#' @param overrideNoRegularization   Logical: Enable confidence interval estimation for regularized parameters
#' @param includePenalty    Logical: Include regularized covariate penalty in profile
#' @param rescale   Boolean: rescale coefficients for unnormalized covariate values
#' @param maximumCurvature Numeric: maximum curvature of log-likelihood profile required to compute CI
#' @param method    String: \code{"profile"} (default) for profile-likelihood intervals or \code{"robust"} for Wald
#'                  intervals from the cluster-robust variance (\code{includePenalty} and \code{maximumCurvature}
#'                  are then unused, and the \code{evaluations} column is 0; as for profile intervals,
#'                  regularized parameters need \code{overrideNoRegularization = TRUE})
#' @param ... Additional argument(s) for methods
#'
#' @return
#' A matrix with columns reporting lower and upper confidence limits for each parameter.
#' These columns are labelled as (1-level) / 2 and 1 - (1 - level) / 2 in percent
#' (by default 2.5 percent and 97.5 percent)
#'
#' @template elaborateExample
#'
#' @export
confint.cyclopsFit <- function(object, parm, level = 0.95, #control,
                               overrideNoRegularization = FALSE,
                               includePenalty = TRUE,
                               rescale = FALSE,
                               maximumCurvature = -1E-3,
                               method = c("profile", "robust"),
                               ...) {
    method <- match.arg(method)
    .checkInterface(object$cyclopsData, testOnly = TRUE)
    #.setControl(object$cyclopsData$cyclopsInterfacePtr, control)

    savedParm <- parm
    parm <- .checkCovariates(object$cyclopsData, parm)
    if (level < 0.01 || level > 0.99) {
        stop("level must be between 0 and 1")
    }
    threshold <- qchisq(level, df = 1) / 2
    threads <- object$threads

    if (!is.null(object$fixedCoefficients)) {
        if (any(object$fixedCoefficients[as.integer(parm)])) {
            stop("Cannot estimate confidence interval for a fixed coefficient")
        }
    }

    # coefficients held at their limit (separation, D5)
    divergent <- .coefficientNames(object, parm) %in% object$divergentCoefficients
    prof <- NULL
    if (method == "robust") {
        regularized <- .isRegularized(object, parm)
        if (!overrideNoRegularization && any(regularized)) {
            stop("Variable ", as.character(parm[regularized][1]), " is regularized.")
        }
        labels <- .coefficientNames(object, parm)
        estimate <- coef(object)[labels]
        se <- sqrt(diag(vcov(object, overrideNoRegularization = overrideNoRegularization, type = "robust")))[labels]
        z <- qnorm(1 - (1 - level) / 2)
        prof <- data.frame(covariate = as.numeric(parm), lower = estimate - z * se, upper = estimate + z * se,
                           evaluations = 0)
    } else if (!is.null(object$divergentCoefficients) && object$return_flag == "ILLCONDITIONED") {
        # separation with no prior on any coefficient (D5): no interval for the divergent coefficients; the others'
        # come from the fit at their limit
        if (any(divergent)) {
            prof <- data.frame(covariate = as.numeric(parm), lower = NA_real_, upper = NA_real_, evaluations = NA_real_)
            if (!all(divergent)) {
                rest <- confint.cyclopsFit(object, parm = parm[!divergent], level = level,
                                           overrideNoRegularization = overrideNoRegularization,
                                           includePenalty = includePenalty, maximumCurvature = maximumCurvature)
                prof[!divergent, 2:4] <- rest[, 2:4]
            }
        }
    }

    hessianDiagonal <- if (is.null(prof)) .cyclopsGetLogLikelihoodHessianDiagonal(object$cyclopsData$cyclopsInterfacePtr,
                                                                                  parm)
    convergenceType <- .cyclopsGetConvergenceType(object$cyclopsData$cyclopsInterfacePtr)
    # at its limit a divergent coefficient's curvature is 0, and the profile gives it its one bound
    if (is.null(prof) && convergenceType != 1 && any(hessianDiagonal[!divergent] >= maximumCurvature)) {

        if (convergenceType == 6 && object$return_flag == "SUCCESS") {
            # a fit that stopped on the "gap" criterion is already nearer its optimum than "lange" asks: a refit under
            # it moves nothing that matters, and under algorithm = "auto" runs Newton phases that cannot stop
            newHessianDiagonal <- hessianDiagonal
        } else {
            .cyclopsSetConvergenceType(object$interface, "lange")
            # for this call only: later refits on the fit, which shares the interface, keep its criterion (the names
            # of ConvergenceType, in order)
            on.exit(.cyclopsSetConvergenceType(object$interface, c("gradient", "lange", "mittal", "onestep", "zhang",
                                                                   "kkt", "gap")[convergenceType + 1]), add = TRUE)
            newFit <- .cyclopsFitModel(object$cyclopsData$cyclopsInterfacePtr)
            newHessianDiagonal <- .cyclopsGetLogLikelihoodHessianDiagonal(object$cyclopsData$cyclopsInterfacePtr,
                                                                          parm)
        }

        if (isTRUE(any(newHessianDiagonal > 0))) {
            warning("Cannot estimate confidence interval for positive-curvature log-likelihood function")

            prof <- data.frame(covariate = parm, # was 'savedParm' but unsure why
                               lower = rep(NA, length(parm)),
                               upper = rep(NA, length(parm)),
                               evaluations = rep(NA, length(parm)))
        }
    }

    if (is.null(prof)) {

        prof <- .cyclopsProfileModel(object$cyclopsData$cyclopsInterfacePtr, parm,
                                     threads, threshold,
                                     overrideNoRegularization,
                                     includePenalty)
    }

    indices <- match(parm, getCovariateIds(object$cyclopsData))

    if (!is.null(object$scale) && rescale) {
        prof$lower <- prof$lower * object$scale[indices]
        prof$upper <- prof$upper * object$scale[indices]
    }
    prof <- as.matrix(as.data.frame(prof))
    rownames(prof) <- .coefficientNames(object, parm)
    qs <- c((1 - level) / 2, 1 - (1 - level) / 2) * 100
    colnames(prof)[2:3] <- paste(sprintf("%.1f", qs), "%")

    # Change NaN to NA
    prof[which(is.nan(prof[, 2])), 2] <- NA
    prof[which(is.nan(prof[, 3])), 3] <- NA

    prof
}

.initAdaptiveProfile <- function(object, parm, bounds, includePenalty, optimalWarmStart, returnDerivatives) {
    # If an MLE was found, let's not throw that bit of important information away:
    if (object$return_flag == "SUCCESS" &&
        coef(object)[as.character(parm)] > bounds[1] &&
        coef(object)[as.character(parm)] < bounds[2]) {
        eval <- fixedGridProfileLogLikelihood(object, parm, coef(object)[as.character(parm)], includePenalty,
        									  optimalWarmStart, returnDerivatives)
        point <- coef(object)[as.character(parm)]
        if (returnDerivatives) {
            profile <- tibble(point = point,
                              value = eval$value,
                              derivative = eval$derivative)
        } else {
            profile <- tibble(point = point,
                              value = eval$value)
        }
    } else {
        profile <- tibble()
    }
}

#' @title Profile likelihood for Cyclops model parameters
#'
#' @description
#' \code{getCyclopsProfileLogLikelihood} evaluates the profile likelihood at a grid of parameter values.
#'
#' @param object    Fitted Cyclops model object
#' @param parm      Specification of which parameter requires profiling,
#'                  either a vector of numbers or covariateId names
#' @param x         Vector of values of the parameter
#' @param bounds    Pair of values to bound adaptive profiling
#' @param tolerance Absolute tolerance allowed for adaptive profiling
#' @param initialGridSize Initial grid size for adaptive profiling
#' @param maxResets Maximum allowed number of recomputing the likelihood when coefficient drift is
#'                  detected.
#' @param includePenalty    Logical: Include regularized covariate penalty in profile
#' @param optimalWarmStart Logical: also warm-start each point from the solutions at the requested points between
#'                         it and the estimate. Each fit starts from the solution at the nearest such point, the
#'                         estimate or (adaptive profiling) a point already evaluated, so results do not depend
#'                         on the number of threads
#' @param returnDerivatives Return derivative of log-likelihood wrt the parameter `param` at each evaluation point
#' @param maxDrop   Numeric: adaptive profiling does not refine intervals whose two end points both lie more than
#'                  \code{maxDrop} below the largest profile log likelihood found so far; their points remain in
#'                  the result. The default (\code{Inf}) refines everywhere. With wide bounds, a value
#'                  such as 50 saves most evaluations, and the profile stays within \code{tolerance}
#'                  wherever it lies within 50 of its maximum, as evidence synthesis needs
#'
#' @return
#' A data frame containing the profile log likelihood. Returns NULL when the adaptive profiling fails
#' to converge.
#'
#' @export
getCyclopsProfileLogLikelihood <- function(object,
                                           parm,
                                           x = NULL,
                                           bounds = NULL,
                                           tolerance = 1E-3,
                                           initialGridSize = 10,
                                           maxResets = 10,
                                           includePenalty = TRUE,
                                           optimalWarmStart = TRUE,
                                           returnDerivatives = FALSE,
                                           maxDrop = Inf) {

    if (!xor(is.null(x), is.null(bounds))) {
        stop("Must provide either `x` or `bounds`, but not both.")
    }

    logLik <- .cyclopsGetLogLikelihood(object$interface)
    if (is.na(logLik)) { # under the fit's own settings; fit objects from before Cyclops 4.0.2 have none: the defaults
        weights <- object$weights # data order; the data's own weights are used again without them
        if (!is.null(weights) && !identical(weights, object$cyclopsData$weights)) {
            order <- object$cyclopsData$sortOrder # back to the order fitCyclopsModel() takes them in
            weights <- if (is.null(order)) weights else replace(weights, order, weights)
        } else {
            weights <- NULL
        }
        object <- fitCyclopsModel(
            object$cyclopsData,
            prior = if (is.null(object$prior)) createPrior("none") else object$prior,
            control = if (is.null(object$control)) createControl() else object$control,
            weights = weights,
            fixedCoefficients = rep(TRUE, getNumberOfCovariates(object$cyclopsData)))
    }

    if (!is.null(bounds)) { # Adaptive profiling using recursive calls

        if (length(bounds) != 2 || bounds[1] >= bounds[2]) {
            stop("Must provide bounds[1] < bounds[2]")
        }
        if (!(maxDrop > 0)) {
            stop("Must provide maxDrop > 0")
        }
        profile <- .initAdaptiveProfile(object, parm, bounds, includePenalty, optimalWarmStart, returnDerivatives)

        # Start with sparse grid:
        grid <- seq(bounds[1], bounds[2], length.out = initialGridSize)

        # Solutions at evaluated points warm-start the new points of the next round (not under the
        # legacy fitter, which keeps the profile evaluation of Cyclops 3.7)
        keepStarts <- getNumberOfCovariates(object$cyclopsData) <= 10000 &&
            .dataFitter(object$cyclopsData) != "legacy"
        starts <- NULL

        # Iterate until stopping criteria met:
        priorMaxMaxError <- Inf
        resetsPerformed <- 0
        while (length(grid) != 0) {
            ll <- fixedGridProfileLogLikelihood(object, parm, grid, includePenalty, optimalWarmStart, returnDerivatives,
                                                starts = starts, returnBetas = keepStarts)
            if (keepStarts) {
                valid <- is.finite(ll$value)
                starts <- list(point = c(starts$point, ll$point[valid]),
                               betas = cbind(starts$betas, attr(ll, "betas")[, valid, drop = FALSE]))
                attr(ll, "betas") <- NULL
            }
            profile <- bind_rows(profile, ll) %>% arrange(.data$point)
            invalid <- is.nan(profile$value) | is.infinite(profile$value)
            if (any(invalid)) {
                if (all(invalid)) {
                    warning("Failing to compute likelihood at entire initial grid.")
                    return(NULL)
                }

                start <- min(which(!invalid))
                end <- max(which(!invalid))
                if (start == end) {
                    warning("Failing to compute likelihood at entire grid except one. Giving up")
                    return(NULL)
                }
                profile <- profile[start:end, ]
                invalid <- invalid[start:end]
                if (any(invalid)) {
                    warning("Failing to compute likelihood in non-extreme regions. Giving up.")
                    return(NULL)
                }
                warning("Failing to compute likelihood at extremes. Truncating bounds.")
            }

            deltaX <- profile$point[2:nrow(profile)] - profile$point[1:(nrow(profile) - 1)]
            deltaY <- profile$value[2:nrow(profile)] - profile$value[1:(nrow(profile) - 1)]
            slopes <- deltaY / deltaX

            if (resetsPerformed < maxResets && !all(slopes[2:length(slopes)] < slopes[1:(length(slopes)-1)])) {
                warning("Coefficient drift detected. Resetting Cyclops object and recomputing all likelihood values computed so far.")
                grid <- profile$point
                profile <- tibble()
                interface <- .cyclopsInitializeModel(object$cyclopsData$cyclopsDataPtr, modelType = object$cyclopsData$modelType, "native", computeMLE = TRUE,
                                                     fitter = .dataFitter(object$cyclopsData))
                assign("cyclopsInterfacePtr", interface$interface, object)
                resetsPerformed <- resetsPerformed + 1
                starts <- NULL
                next
            }

            # Compute where prior and posterior slopes intersect
            slopes <- c(slopes[1] + (slopes[2] - slopes[3]),
                        slopes,
                        slopes[length(slopes)] - (slopes[length(slopes) - 1] - slopes[length(slopes)]))

            interceptX <- (profile$value[2:nrow(profile)] -
                               profile$point[2:nrow(profile)] * slopes[3:length(slopes)] -
                               profile$value[1:(nrow(profile) - 1)] +
                               profile$point[1:(nrow(profile) - 1)] * slopes[1:(length(slopes) - 2)]) /
                (slopes[1:(length(slopes) - 2)] - slopes[3:length(slopes)])

            # Compute absolute difference between linear interpolation and worst case scenario (which is at the intercept):
            maxError <- abs((profile$value[1:(nrow(profile) - 1)] + (interceptX - profile$point[1:(nrow(profile) - 1)]) * slopes[1:(length(slopes) - 2)]) -
                                (profile$value[1:(nrow(profile) - 1)] + (interceptX - profile$point[1:(nrow(profile) - 1)]) * slopes[2:(length(slopes) - 1)]))

            # Refine only intervals with an end point within maxDrop of the largest value
            relevant <- pmax(profile$value[1:(nrow(profile) - 1)], profile$value[2:nrow(profile)]) >=
                max(profile$value) - maxDrop

            maxMaxError <- max(maxError[relevant], na.rm = TRUE)
            if (is.na(maxMaxError) || maxMaxError > priorMaxMaxError) {
                warning("Failing to converge when using adaptive profiling.")
                return(NULL)
            }
            priorMaxMaxError <- maxMaxError

            exceed <- which(maxError > tolerance & relevant)
            grid <- (profile$point[exceed] + profile$point[exceed + 1]) / 2
            if (keepStarts) { # only end points of refined intervals can be nearest to new points
                keep <- starts$point %in% c(profile$point[exceed], profile$point[exceed + 1])
                starts <- list(point = starts$point[keep], betas = starts$betas[, keep, drop = FALSE])
            }
        }
    } else { # Use x
        profile <- fixedGridProfileLogLikelihood(object, parm, x, includePenalty, optimalWarmStart, returnDerivatives)
    }

    return(profile)
}

fixedGridProfileLogLikelihood <- function(object, parm, x, includePenalty,
                                          optimalWarmStart = TRUE, returnDerivatives = FALSE,
                                          starts = NULL, returnBetas = FALSE) {

    .checkInterface(object$cyclopsData, testOnly = TRUE)
    parm <- .checkCovariates(object$cyclopsData, parm)
    threads <- object$threads

    if (.dataFitter(object$cyclopsData) == "legacy") {
        return(.legacyGridProfileLogLikelihood(object, parm, x, includePenalty, optimalWarmStart,
                                               returnDerivatives, threads))
    }

    # Each point starts from the solution at the nearest of: the current coefficients, `starts` and
    # (optimalWarmStart) the points in `x` between it and the current value
    grid <- .cyclopsGetProfileLikelihood(object$cyclopsData$cyclopsInterfacePtr, parm, x,
                                         threads, includePenalty, returnDerivatives,
                                         if (is.null(starts)) numeric(0) else starts$point,
                                         if (is.null(starts)) numeric(0) else as.vector(starts$betas),
                                         returnBetas, optimalWarmStart)
    betas <- attr(grid, "betas")
    if (optimalWarmStart && length(x) > 1) {
        o <- order(grid$point)
        grid <- grid[o, ]
        rownames(grid) <- NULL
        if (!is.null(betas)) betas <- betas[, o, drop = FALSE]
    }
    attr(grid, "betas") <- betas

    return(grid)
}

# The profile evaluation of Cyclops 3.7, for createControl(fitter = "legacy"): each thread fits its
# points in the order given, each starting from its previous fit, so the grid is split at its middle
# and evaluated outwards in two calls
.legacyGridProfileLogLikelihood <- function(object, parm, x, includePenalty, optimalWarmStart,
                                            returnDerivatives, threads) {
    evaluate <- function(points) {
        .cyclopsGetProfileLikelihood(object$cyclopsData$cyclopsInterfacePtr, parm, points,
                                     threads, includePenalty, returnDerivatives,
                                     numeric(0), numeric(0), FALSE, FALSE)
    }
    if (getNumberOfCovariates(object$cyclopsData) == 1 || length(x) == 1) {
        grid <- evaluate(x)
    } else if (!optimalWarmStart && length(x) / 2 >= threads) {
        grid <- evaluate(x)
    } else {
        y <- sort(x)
        midPt <- floor(length(x) / 2)
        grid <- rbind(evaluate(y[midPt:1]), evaluate(y[(midPt + 1):length(x)]))
        grid <- grid[order(grid$point), ]
        rownames(grid) <- NULL
    }
    return(grid)
}

#' @title Asymptotic confidence intervals for a fitted Cyclops model object
#'
#' @description
#' \code{aconfinit} constructs confidence intervals of
#' arbitrary level using asymptotic standard error estimates.
#'
#' @param object    A fitted Cyclops model object
#' @param parm      A specification of which parameters require confidence intervals,
#'                  either a vector of numbers of covariateId names
#' @param level     Numeric: confidence level required
#' @param control   A \code{"cyclopsControl"} object constructed by \code{\link{createControl}}
#' @param overrideNoRegularization   Logical: Enable confidence interval estimation for regularized parameters
#' @param ... Additional argument(s) for methods
#'
#' @return
#' A matrix with columns reporting lower and upper confidence limits for each parameter.
#' These columns are labelled as (1-level) / 2 and 1 - (1 - level) / 2 in %
#' (by default 2.5% and 97.5%)
#'
#' @keywords internal
#' @export
aconfint <- function(object, parm, level = 0.95, control,
                     overrideNoRegularization = FALSE, ...) {
    .checkInterface(object$cyclopsData, testOnly = TRUE)
    .setControl(object$cyclopsData$cyclopsInterfacePtr, control, object$cyclopsData)
    cf <- coef(object)
    if (missing(parm)) {
        parm <- names(cf)
    }
    #parm <- .checkCovariates(object$cyclopsData, parm)
    if (level < 0.01 || level > 0.99) {
        stop("level must be between 0 and 1")
    }
    a <- (1 - level) / 2
    a <- c(a, 1 - a)
    pct <- paste(sprintf("%.1f", a * 100), "%")
    fac <- qnorm(a)
    ci <- array(NA, dim = c(length(parm), 2L), dimnames = list(parm, pct))
    ses <- sqrt(diag(vcov(object)))[parm]
    ci[] <- cf[parm] + ses %o% fac
    ci
}

#' @title Calculate variance-covariance matrix for a fitted Cyclops model object
#'
#' @description
#' \code{vcov.cyclopsFit} returns the variance-covariance matrix for all covariates of a Cyclops model object
#'
#' @details
#' \code{type = "modelBased"} inverts the Fisher information of the log likelihood. With case weights this is
#' the inverse of the weighted information (\code{coxph()}'s \code{naive.var}, \code{vcov()} of a weighted
#' \code{glm()}), which is not a valid variance when the weights are not frequencies.
#'
#' \code{type = "robust"} is the cluster-robust (sandwich) variance \eqn{H^{-1} (U'U) H^{-1}}, where \eqn{H} is the
#' Fisher information of the log likelihood (the prior excluded) and each row of \eqn{U} sums the weighted score
#' contributions of one subject (\code{cluster()} in \code{\link{createCyclopsData}}, \code{subjectId} in
#' \code{\link{convertToCyclopsData}}), or of one row when the data have no subjects. It has no small-sample
#' factor, as \code{coxph(..., cluster = )} and \code{sandwich::vcovCL(..., type = "HC0", cadjust = FALSE)}.
#' Cox scores are the weighted score residuals (Breslow ties), which include the risk-set compensator. It is
#' available for \code{"lr"}, \code{"pr"}, \code{"cox"} and \code{"cox_counting"} models (not for \code{"cox"}
#' under \code{fitter = "legacy"}), and covers only the coefficients that are not fixed (a 0 x 0 matrix when all
#' are). Under a prior, \eqn{H} and \eqn{U} are those of the log likelihood at the posterior mode, which does
#' not give a validated variance of regularized coefficients: it then warns, unless
#' \code{overrideNoRegularization = TRUE}.
#'
#' @param object    A fitted Cyclops model object
#' @param control    A \code{"cyclopsControl"} object constructed by \code{\link{createControl}}
#' @param overrideNoRegularization   Logical: Enable variance-covariance estimation for regularized parameters
#' @param type      String: \code{"modelBased"} (default) for the inverse Fisher information or \code{"robust"} for
#'                  the cluster-robust sandwich variance
#' @param ... Additional argument(s) for methods
#'
#' @return
#' A matrix of the estimates covariances between all covariate estimates (\code{type = "robust"}: all covariates
#' with coefficients that are not fixed). When the Fisher information is
#' singular (aliased covariates, such as exact duplicates), the rows and columns of the aliased covariates
#' are \code{NA}, with a warning.
#'
#' @export
vcov.cyclopsFit <- function(object, control, overrideNoRegularization = FALSE, type = c("modelBased", "robust"), ...) {
    type <- match.arg(type)
    .checkInterface(object$cyclopsData, testOnly = TRUE)
    .setControl(object$cyclopsData$cyclopsInterfacePtr, control, object$cyclopsData)
    if (type == "robust") {
        return(.robustVcov(object, overrideNoRegularization))
    }
    fisherInformation <- .cyclopsGetFisherInformation(object$cyclopsData$cyclopsInterfacePtr, NULL)
    if (.cyclopsGetHasOffset(object$cyclopsData)) {
        fisherInformation <- fisherInformation[2:nrow(fisherInformation), 2:ncol(fisherInformation)]
    }
    vcov <- .invertInformation(fisherInformation)
    rownames(vcov) <- .coefficientNames(object)
    colnames(vcov) <- rownames(vcov)
    vcov
}

# Cluster-robust variance H^-1 (U'U) H^-1 of the coefficients that are not fixed: H the information of the log
# likelihood, U the score contributions summed by subject. A generalized inverse of a singular H gives the same
# entries for the identified coefficients, since the scores lie in the row space of H. Under a prior it is not a
# validated variance of the regularized coefficients: it warns unless overrideNoRegularization
.robustVcov <- function(object, overrideNoRegularization = FALSE) {
    covariates <- getCovariateIds(object$cyclopsData)
    if (!is.null(object$fixedCoefficients)) {
        covariates <- covariates[!object$fixedCoefficients]
    }
    if (length(covariates) == 0) { # every coefficient is fixed
        return(matrix(numeric(0), 0, 0, dimnames = list(character(0), character(0))))
    }
    if (!overrideNoRegularization && any(.isRegularized(object, covariates))) {
        warning("The robust variance excludes the prior; it is not a validated variance of regularized coefficients")
    }
    if (!overrideNoRegularization && isTRUE(object$hasLowerBounds)) {
        warning("The robust variance ignores lower bounds; it is not a validated variance of bounded coefficients")
    }
    ptr <- object$cyclopsData$cyclopsInterfacePtr
    bread <- .invertInformation(.cyclopsGetFisherInformation(ptr, covariates), generalizedInverse = TRUE)
    vcov <- bread$generalized %*% .cyclopsGetScoreCrossProduct(ptr, covariates) %*% bread$generalized
    vcov[is.na(bread$inverse)] <- NA
    labels <- .coefficientNames(object, covariates)
    dimnames(vcov) <- list(labels, labels)
    vcov
}

# Whether the coefficients of the covariates with ids `covariates` have a prior (engine indices count an offset)
.isRegularized <- function(object, covariates) {
    ids <- as.character(getCovariateIds(object$cyclopsData))
    indices <- match(as.character(bit64::as.integer64(covariates)), ids) - 1 + .cyclopsGetHasOffset(object$cyclopsData)
    vapply(indices, function(index) .cyclopsGetIsRegularized(object$cyclopsData$cyclopsInterfacePtr, index),
           logical(1))
}

# Inverse of a Fisher information matrix, from a pivoted Cholesky factorization of its unit-diagonal
# form. A singular matrix (aliased columns, such as exact duplicates, or columns without information)
# gets NA rows and columns for every coefficient in an aliased direction, with a warning; the other
# entries are the same for every generalized inverse, so they come from the inverse of the identified
# leading block of the factorization. generalizedInverse = TRUE also returns that inverse padded with zeros, a
# generalized inverse: list(inverse, generalized).
.invertInformation <- function(information, generalizedInverse = FALSE) {
    n <- nrow(information)
    d <- diag(information)
    if (n == 0 || any(!is.finite(information))) {
        inverse <- solve(information)
        return(if (generalizedInverse) list(inverse = inverse, generalized = inverse) else inverse)
    }
    informative <- which(d > 0)
    scale <- 1 / sqrt(d[informative])
    factor <- suppressWarnings(chol(information[informative, informative, drop = FALSE] * outer(scale, scale),
                                    pivot = TRUE))
    rank <- attr(factor, "rank")
    pivot <- attr(factor, "pivot")
    kept <- pivot[seq_len(rank)]
    aliased <- setdiff(seq_len(n), informative)
    if (rank < length(informative)) {
        # Null directions are (-B, I) in pivoted order, B = R11^-1 R12: kept coefficients with a
        # non-zero coefficient in B are aliased too
        B <- backsolve(factor[seq_len(rank), seq_len(rank), drop = FALSE],
                       factor[seq_len(rank), -seq_len(rank), drop = FALSE])
        aliased <- c(aliased, informative[c(pivot[-seq_len(rank)], kept[rowSums(abs(B) > 1e-6) > 0])])
    }
    inverse <- chol2inv(factor[seq_len(rank), seq_len(rank), drop = FALSE]) * outer(scale[kept], scale[kept])
    keptColumns <- informative[kept]
    identified <- setdiff(seq_len(n), aliased)
    position <- match(identified, keptColumns)
    result <- matrix(NA_real_, n, n, dimnames = dimnames(information))
    result[identified, identified] <- inverse[position, position]
    if (length(aliased) > 0) {
        warning("The Fisher information is singular: ", length(aliased),
                " aliased coefficients have NA variances")
    }
    if (generalizedInverse) {
        generalized <- matrix(0, n, n)
        generalized[keptColumns, keptColumns] <- inverse
        return(list(inverse = result, generalized = generalized))
    }
    result
}

#' @title Convert to Cyclops Prior Variance
#'
#' @description
#' \code{convertToCyclopsVariance} converts the regularization parameter \code{lambda}
#' from \code{glmnet} into a prior variance.
#'
#' @param lambda    Regularization parameter from \code{glmnet}
#' @param nobs      Number of observation rows in dataset
#'
#' @return Prior variance under a Laplace() prior
#'
#' @keywords internal
convertToCyclopsVariance <- function(lambda, nobs) {
    2 / (nobs * lambda)^2
}

#' @title Convert to glmnet regularization parameter
#'
#' @description
#' \code{convertToGlmnetLambda} converts a prior variance
#' from \code{Cyclops} into the regularization parameter \code{lambda}.
#'
#' @param variance  Prior variance
#' @param nobs      Number of observation rows in dataset
#'
#' @return \code{lambda}
#'
#' @keywords internal
convertToGlmnetLambda <- function(variance, nobs) {
    sqrt(2 / variance) / nobs
}

.makeHierarchyGraph <- function(cyclopsData, graph) {
    nTypes <- getNumberOfTypes(cyclopsData)
    if (nTypes < 2 || graph != "type") stop("Only multitype hierarchies are currently supported")
    hasOffset <- .cyclopsGetHasOffset(cyclopsData)
    if (hasOffset) stop("Hierarchies with offset covariates are currently not supported")

    # Build Multitype hierarchy
    nChild <- getNumberOfCovariates(cyclopsData)
    nParents <- nChild / nTypes

    graph <-  lapply(0:(nParents - 1), function(n, types) { 0:(nTypes - 1) + n * nTypes }, types = nTypes)
    graph
}

.getNumberOfRepetitions <- function(nrows) {
    top <- 1E2
    factor <- 0.5
    pmax(pmin(
        ceiling(top / nrows^(factor))
        , 10), 1)
}
