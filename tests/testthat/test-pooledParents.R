library("testthat")

context("test-pooledParents.R")

# plr subjects (pieces) with parents: 20 parents (parentId 101-120) with 1, 2 or 3 consecutive pieces of their
# intervals [1, exit] (40 subjects, implicit rows), the event (if any) in the last piece, subjectId 1-5 (4 parents
# each, so a parent is not a subject). Parent covariates 1 (normal, for 14 parents) and 2 (binary), a subject
# covariate 3 (binary), a linear time basis (id 10) and the interaction of covariate 1 with it (id 20). Forms: the
# parents' values copied to their pieces ("copied"), stored once per parent ("parent"), and the parent form on
# explicit rows ("explicit"). offset: a subject offset; long: both forms on explicit rows (each row with its subject's
# offset) with row weights 0 or 1; alias: a subject covariate 4 equal on the pieces to parent covariate 1 and a parent
# covariate 5 equal to covariate 1 (duplicates), and no subjectId (cross-validation folds by piece)
parentData <- function(form = c("copied", "parent", "explicit"), timeBasis = TRUE, link = "logit", offset = FALSE,
                       long = FALSE, alias = FALSE) {
    form <- match.arg(form)
    set.seed(7)
    pieces <- rep(c(1, 2, 3, 2), 5)
    parent <- rep(101:120, pieces)
    exit <- rep(3 + (0:19) %% 5, pieces)
    k <- sequence(pieces)
    n <- rep(pieces, pieces)
    outcomes <- data.frame(rowId = seq_along(parent), parentId = parent,
                           subjectId = rep(rep(1:5, 4), pieces),
                           entry = 1 + floor((k - 1) * exit / n), exit = floor(k * exit / n))
    outcomes$y <- rep(rbinom(20, 1, 0.5), pieces) * (k == n)
    baseline <- rbind(data.frame(parentId = sample(101:120, 14), covariateId = 1, covariateValue = rnorm(14)),
                      data.frame(parentId = 101:120, covariateId = 2, covariateValue = rbinom(20, 1, 0.5)))
    baseline <- baseline[baseline$covariateValue != 0, ]
    covariates <- data.frame(rowId = outcomes$rowId, covariateId = 3, covariateValue = rbinom(40, 1, 0.5))
    covariates <- covariates[covariates$covariateValue != 0, ]
    basis <- if (timeBasis) data.frame(interval = 1:7, covariateId = 10, covariateValue = (1:7) / 7)
    map <- if (timeBasis) data.frame(covariateId = 1, timeCovariateId = 10, interactionId = 20)
    if (offset) outcomes$offset <- round(rnorm(40, 0, 0.3), 2)
    if (alias) {
        outcomes$subjectId <- NULL
        covariate1 <- baseline[baseline$covariateId == 1, ]
        onPieces <- merge(outcomes[, c("rowId", "parentId")], covariate1)
        covariates <- rbind(covariates, data.frame(rowId = onPieces$rowId, covariateId = 4,
                                                   covariateValue = onPieces$covariateValue))
        baseline <- rbind(baseline, transform(covariate1, covariateId = 5))
    }
    if (long) {
        outcomes <- convertToLongOutcome(outcomes)
        outcomes$weights <- rbinom(nrow(outcomes), 1, 0.8)
    }
    if (form == "copied") {
        copies <- merge(unique(outcomes[, c("rowId", "parentId")]), baseline)
        covariates <- rbind(covariates, copies[, c("rowId", "covariateId", "covariateValue")])
        return(convertToCyclopsData(outcomes, covariates, modelType = "plr", timeBasis = basis, timeEffectMap = map,
                                    link = link, quiet = TRUE))
    }
    if (form == "explicit") outcomes <- convertToLongOutcome(outcomes)
    convertToCyclopsData(outcomes, covariates, modelType = "plr", timeBasis = basis, timeEffectMap = map,
                         link = link, quiet = TRUE, parentCovariates = baseline)
}

# (under "auto" the "gap" criterion with this tolerance: its default, 1e-6, would let coordinate descent stop short
# of the optimum in one form while the other takes Newton steps)
parentFit <- function(data, algorithm = "auto", prior = createPrior("normal", variance = 4, exclude = 0)) {
    fitCyclopsModel(data, prior = prior,
                    control = createControl(tolerance = 1E-11, convergenceType = if (algorithm == "auto") "gap",
                                            algorithm = algorithm, noiseLevel = "silent"),
                    forceNewObject = TRUE)
}

test_that("plr parent rows equal copied pieces: coefficients, log likelihood, vcov, robust vcov, explicit rows, frequency weights, no time basis, cloglog; predict is refused", {
    copiedData <- parentData("copied")
    parentForm <- parentData("parent")
    expect_identical(getCovariateIds(parentForm), getCovariateIds(copiedData))
    copied <- parentFit(copiedData)
    expect_equal(copied$return_flag, "SUCCESS")
    parent <- parentFit(parentForm)
    expect_gt(parent$convergence$newtonIterations, 0)
    expect_equal(coef(parent), coef(copied), tolerance = 1E-10)
    expect_equal(parent$log_likelihood, copied$log_likelihood, tolerance = 1E-10)
    expect_equal(vcov(parent), vcov(copied), tolerance = 1E-10)
    robust <- function(fit) suppressWarnings(vcov(fit, type = "robust")) # (it excludes the prior: a warning)
    expect_equal(robust(parent), robust(copied), tolerance = 1E-10)
    explicit <- parentFit(parentData("explicit"))
    expect_equal(coef(explicit), coef(parent), tolerance = 1E-10)
    expect_equal(robust(explicit), robust(parent), tolerance = 1E-10)

    # coordinate descent only
    expect_equal(coef(parentFit(parentForm, algorithm = "ccd")), coef(parentFit(copiedData, algorithm = "ccd")),
                 tolerance = 1E-10)

    w <- rep(c(1, 2, 0, 3), 10) # frequency weights, varying within parents
    updateWeights(parentForm, w)
    updateWeights(copiedData, w)
    expect_equal(coef(parentFit(parentForm)), coef(parentFit(copiedData)), tolerance = 1E-10)

    expect_equal(coef(parentFit(parentData("parent", timeBasis = FALSE))),
                 coef(parentFit(parentData("copied", timeBasis = FALSE))), tolerance = 1E-10)

    # subject offsets (implicit rows), and explicit rows with row weights 0 or 1 and row offsets: on the second-order
    # kernels, and on coordinate descent under a Laplace prior (zero certificates, whose drift bounds read the offsets)
    laplace <- createPrior("laplace", variance = 20, exclude = 0)
    for (long in c(FALSE, TRUE)) {
        copiedOffset <- parentData("copied", offset = TRUE, long = long)
        parentOffset <- parentData("parent", offset = TRUE, long = long)
        expect_equal(coef(parentFit(parentOffset)), coef(parentFit(copiedOffset)), tolerance = 1E-10)
        expect_equal(coef(parentFit(parentOffset, "ccd", laplace)), coef(parentFit(copiedOffset, "ccd", laplace)),
                     tolerance = 1E-10)
    }

    cloglogCopied <- parentFit(parentData("copied", link = "cloglog"), "ccd") # (no second-order kernels)
    cloglogParent <- parentFit(parentData("parent", link = "cloglog"), "ccd")
    expect_equal(coef(cloglogParent), coef(cloglogCopied), tolerance = 1E-10)
    expect_equal(vcov(cloglogParent), vcov(cloglogCopied), tolerance = 1E-10)

    expect_error(predict(parent), "not yet implemented")
})

test_that("plr parent rows take the copied pieces' path on the default ridge path (kkt-guided \"gap\" of \"auto\")", {
    # coordinate descent's work counts a parent column's entries by the subjects they stand for, as the copied pieces
    # store them, so both forms make the same decisions
    w <- rep(c(1, 2, 0, 3), 10)
    fits <- lapply(c("copied", "parent"), function(form) {
        data <- parentData(form)
        updateWeights(data, w)
        fitCyclopsModel(data, prior = createPrior("normal", variance = 1, exclude = 0),
                        control = createControl(noiseLevel = "silent"))
    })
    expect_identical(fits[[2]]$convergence$newtonIterations, fits[[1]]$convergence$newtonIterations)
    expect_equal(coef(fits[[2]]), coef(fits[[1]]), tolerance = 1E-10)
})

test_that("plr parent rows equal copied pieces under lower bounds, with a parent covariate at its bound", {
    # the same data whatever RNGversion() other test files set (parentData() calls set.seed(7))
    kind <- RNGkind()
    on.exit(suppressWarnings(RNGkind(kind[1], kind[2], kind[3])), add = TRUE)
    RNGkind("Mersenne-Twister", "Inversion", "Rejection")
    # bounds by covariate id: parent covariate 1 at -0.25 (-0.80 without it) and subject covariate 3 at 0 (-0.49)
    bounds <- function(data) {
        ids <- as.character(getCovariateIds(data))
        ifelse(ids == "1", -0.25, ifelse(ids == "3", 0, -Inf))
    }
    copiedData <- parentData("copied")
    parentForm <- parentData("parent")
    expect_identical(getCovariateIds(parentForm), getCovariateIds(copiedData))
    for (algorithm in c("auto", "ccd")) {
        boundedFit <- function(data) {
            fitCyclopsModel(data, prior = createPrior("normal", variance = 4, exclude = 0, lowerBound = bounds(data)),
                            control = createControl(algorithm = algorithm, noiseLevel = "silent"), forceNewObject = TRUE)
        }
        copied <- boundedFit(copiedData)
        parent <- boundedFit(parentForm)
        expect_equal(parent$return_flag, "SUCCESS")
        expect_identical(coef(parent)[["1"]], -0.25)
        expect_true(all(coef(parent) >= bounds(parentForm)))
        expect_equal(coef(parent), coef(copied), tolerance = 1E-10)
        expect_equal(parent$log_likelihood, copied$log_likelihood, tolerance = 1E-10)
    }
    # a Laplace prior under the default control: "auto" certifies by the plr duality gap, whose dual reads the parent
    # sums and the bounds
    laplaceFit <- function(data) {
        fitCyclopsModel(data, prior = createPrior("laplace", variance = 10, exclude = 0, lowerBound = bounds(data)),
                        control = createControl(noiseLevel = "silent"), forceNewObject = TRUE)
    }
    copied <- laplaceFit(copiedData)
    parent <- laplaceFit(parentForm)
    expect_equal(parent$convergence$certificate, "dual")
    expect_identical(coef(parent)[["1"]], -0.25)
    expect_equal(coef(parent), coef(copied), tolerance = 1E-10)
    expect_equal(parent$log_likelihood, copied$log_likelihood, tolerance = 1E-10)
})

test_that("plr parent rows equal copied pieces under a Laplace prior with cross-validation by subject, and by piece with duplicate columns", {
    cvFit <- function(data) {
        fitCyclopsModel(data, prior = createPrior("laplace", useCrossValidation = TRUE, exclude = 0),
                        control = createControl(cvType = "grid", gridSteps = 3, lowerLimit = 10, upperLimit = 1000,
                                                fold = 5, cvRepetitions = 1, minCVData = 5, seed = 1, tolerance = 1E-11,
                                                convergenceType = "gap", noiseLevel = "silent"),
                        forceNewObject = TRUE)
    }
    copied <- cvFit(parentData("copied"))
    parent <- cvFit(parentData("parent"))
    expect_equal(parent$variance, copied$variance)
    expect_equal(coef(parent), coef(copied), tolerance = 1E-10)
    expect_true(any(coef(parent)[-1] == 0) && any(coef(parent)[-1] != 0))
    expect_identical(parent$convergence$certified, copied$convergence$certified)
    expect_lte(parent$convergence$gapEstimate, 1E-11)
    expect_lte(copied$convergence$gapEstimate, 1E-11)

    # duplicate columns (covariates 1, 4 and 5: parent, subject and parent), one alias group in both forms; the folds
    # by piece hold parts of parents, so the parent columns are compared on the pieces in use
    copiedAlias <- cvFit(parentData("copied", alias = TRUE))
    parentAlias <- cvFit(parentData("parent", alias = TRUE))
    expect_equal(parentAlias$variance, copiedAlias$variance)
    expect_equal(coef(parentAlias), coef(copiedAlias), tolerance = 1E-10)
})

# 150 parents with 2 or 3 pieces (375 subjects) over intervals [1, 10-47], an indicator basis of intervals 2-47 and a
# linear one (S = 48: second-order chunks of 64 parents, or of 64 subjects in the copied form, which end inside parents
# 26 and 103), 100 binary parent columns of increasing density, 2 subject columns and the interaction of parent
# column 100 with the linear basis (151 columns with the intercept)
kernelData <- function(form = c("copied", "parent")) {
    form <- match.arg(form)
    set.seed(11)
    nParents <- 150
    pieces <- rep(c(2, 3), 75)
    k <- sequence(pieces)
    n <- rep(pieces, pieces)
    exit <- rep(sample(10:47, nParents, TRUE), pieces)
    outcomes <- data.frame(rowId = seq_along(k), parentId = rep(seq_len(nParents), pieces),
                           entry = 1 + floor((k - 1) * exit / n), exit = floor(k * exit / n))
    outcomes$y <- rep(rbinom(nParents, 1, 0.5), pieces) * (k == n)
    X <- sapply(1:100, function(j) rbinom(nParents, 1, j / 101))
    baseline <- data.frame(parentId = row(X)[X == 1], covariateId = col(X)[X == 1], covariateValue = 1)
    covariates <- data.frame(rowId = rep(outcomes$rowId, 2), covariateId = rep(101:102, each = nrow(outcomes)),
                             covariateValue = rbinom(2 * nrow(outcomes), 1, 0.4))
    covariates <- covariates[covariates$covariateValue == 1, ]
    timeBasis <- rbind(data.frame(interval = 2:47, covariateId = 1000 + 2:47, covariateValue = 1),
                       data.frame(interval = 1:47, covariateId = 1100, covariateValue = (1:47) / 47))
    map <- data.frame(covariateId = 100, timeCovariateId = 1100, interactionId = 2000)
    if (form == "copied") {
        copies <- merge(outcomes[, c("rowId", "parentId")], baseline)
        covariates <- rbind(covariates, copies[, c("rowId", "covariateId", "covariateValue")])
        return(convertToCyclopsData(outcomes, covariates, modelType = "plr", timeBasis = timeBasis,
                                    timeEffectMap = map, quiet = TRUE))
    }
    convertToCyclopsData(outcomes, covariates, modelType = "plr", timeBasis = timeBasis, timeEffectMap = map,
                         quiet = TRUE, parentCovariates = baseline)
}

# gradient, Hessian, H v, the Hessian's diagonal, and the trial and committed log likelihoods along v (t = 0.37), at
# fixed coefficients
kernelsAt <- function(data, threads = 1, weights = NULL) {
    J <- length(getCovariateIds(data))
    set.seed(5)
    beta <- rnorm(J, 0, 0.1)
    v <- rnorm(J)
    fitCyclopsModel(data, startingCoefficients = beta, fixedCoefficients = rep(TRUE, J), weights = weights,
                    control = createControl(threads = threads, noiseLevel = "silent"))
    so <- Cyclops:::.cyclopsSecondOrder(data$cyclopsInterfacePtr, NULL, v, 0.37, 1)
    expect_true(so$supported)
    so[c("gradient", "hessian", "hv", "diagonal", "trial0", "trial", "committed")]
}

test_that("plr parent rows equal copied pieces: second-order kernels at fixed coefficients, with zero weights, on threads", {
    copied <- kernelData("copied")
    parent <- kernelData("parent")
    expect_identical(getCovariateIds(parent), getCovariateIds(copied))
    one <- kernelsAt(parent)
    expect_equal(one, kernelsAt(copied), tolerance = 1E-12)
    expect_equal(one$diagonal, diag(one$hessian), tolerance = 1E-12)
    weights <- rep(1, getNumberOfRows(parent))
    weights[c(2, 8:10)] <- 0 # one piece of parent 1, all pieces of parent 4
    weighted <- kernelsAt(parent, weights = weights)
    expect_equal(weighted, kernelsAt(copied, weights = weights), tolerance = 1E-12)
    expect_identical(kernelsAt(parent, threads = 3), one)
    expect_identical(kernelsAt(parent, threads = 3, weights = weights), weighted)
})

test_that("plr parent rows from tables equal those from data frames", {
    skip_if_not_installed("Andromeda")
    outcomes <- data.frame(rowId = 1:4, parentId = c(1, 1, 2, 2), entry = c(1, 3, 1, 2), exit = c(2, 4, 1, 3),
                           y = c(0, 1, 0, 0))
    covariates <- data.frame(rowId = c(2, 3), covariateId = 3, covariateValue = 1)
    baseline <- data.frame(parentId = c(1, 2, 2), covariateId = c(1, 1, 2), covariateValue = c(0.5, -1, 1))
    andromeda <- Andromeda::andromeda(outcomes = outcomes, covariates = covariates, baseline = baseline)
    on.exit(Andromeda::close(andromeda))
    fromTables <- convertToCyclopsData(andromeda$outcomes, andromeda$covariates, modelType = "plr", quiet = TRUE,
                                       parentCovariates = andromeda$baseline)
    fromFrames <- convertToCyclopsData(outcomes, covariates, modelType = "plr", quiet = TRUE,
                                       parentCovariates = baseline)
    expect_identical(coef(parentFit(fromTables)), coef(parentFit(fromFrames)))
})

test_that("plr parent rows: integer parentIds (matched as integers) equal numeric ones", {
    outcomes <- data.frame(rowId = 1:4, parentId = c(7L, 7L, 9L, 9L), entry = c(1, 3, 1, 2), exit = c(2, 4, 1, 3),
                           y = c(0, 1, 0, 0))
    covariates <- data.frame(rowId = c(2, 3), covariateId = 3, covariateValue = 1)
    baseline <- data.frame(parentId = c(7L, 9L, 9L), covariateId = c(1, 1, 2), covariateValue = c(0.5, -1, 1))
    asNumbers <- function(x) transform(x, parentId = as.numeric(parentId))
    fit <- function(rows, parents) {
        parentFit(convertToCyclopsData(rows, covariates, modelType = "plr", quiet = TRUE, parentCovariates = parents))
    }
    for (rows in list(outcomes, convertToLongOutcome(outcomes))) { # implicit and explicit rows
        expect_identical(coef(fit(rows, baseline)), coef(fit(asNumbers(rows), asNumbers(baseline))))
    }
})

test_that("parentCovariates errors", {
    outcomes <- data.frame(rowId = 1:4, parentId = c(1, 1, 2, 2), entry = 1, exit = 2, y = c(0, 1, 0, 0))
    covariates <- data.frame(rowId = 2:3, covariateId = 3, covariateValue = 1)
    baseline <- data.frame(parentId = c(1, 2), covariateId = 1, covariateValue = c(0.5, -1))
    convert <- function(rows = outcomes, parentCovariates = baseline, ...) {
        convertToCyclopsData(rows, covariates, modelType = "plr", quiet = TRUE, parentCovariates = parentCovariates,
                             ...)
    }
    expect_error(convertToCyclopsData(outcomes[, c("rowId", "y")], covariates, modelType = "lr",
                                      parentCovariates = baseline), "for plr models only")
    expect_error(convert(parentCovariates = baseline[, 1:2]), "needs columns parentId, covariateId and covariateValue")
    expect_error(convert(outcomes[, -2]), "need an outcome column parentId")
    expect_error(convert(transform(outcomes, parentId = c(1, NA, 2, 2))), "must be given for every subject")
    long <- convertToLongOutcome(outcomes)
    long$parentId[2] <- 2
    expect_error(convert(long), "constant within a rowId")
    expect_error(convert(transform(outcomes, parentId = c(1, 2, 1, 2))), "must be consecutive")
    expect_error(convert(parentCovariates = rbind(baseline, baseline[1, ])), "more than one value")
    expect_error(convert(parentCovariates = transform(baseline, covariateId = 3)), "both in covariates and in")
    expect_error(convert(parentCovariates = transform(baseline, covariateId = NA)), "cannot be NA")
    expect_error(convertToCyclopsData(outcomes, transform(covariates, covariateId = NA), modelType = "plr",
                                      quiet = TRUE, parentCovariates = baseline), "cannot be NA")
    naOutside <- rbind(covariates, data.frame(rowId = 99, covariateId = NA, covariateValue = 1)) # (dropped first)
    expect_error(convertToCyclopsData(outcomes, naOutside, modelType = "plr", quiet = TRUE,
                                      parentCovariates = baseline), NA)
    expect_error(convert(parentCovariates = rbind(baseline, transform(baseline, covariateId = 1.5))), "whole numbers")
    timeBasis <- data.frame(interval = 1:2, covariateId = 10, covariateValue = 1:2)
    expect_error(convert(timeBasis = timeBasis,
                         timeEffectMap = data.frame(covariateId = 3, timeCovariateId = 10, interactionId = 20)),
                 "can name only parent covariates")
    expect_error(convert(normalize = "stdev"), "normalize is not available")
    outside <- rbind(baseline, data.frame(parentId = 9, covariateId = 1, covariateValue = 2))
    expect_error(convert(parentCovariates = outside, checkRowIds = FALSE), "parentIds that are not in outcomes")
    expect_output(convertToCyclopsData(outcomes, covariates, modelType = "plr", parentCovariates = outside),
                  "Removing parent covariate values")
    expect_equal(coef(parentFit(convert(parentCovariates = outside))), coef(parentFit(convert())), tolerance = 1E-12)
})
