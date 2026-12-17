library(testthat)

simulateLr <- function(seed = 123, nrows = 2000, ncovars = 40) {
    set.seed(seed)
    sim <- simulateCyclopsData(nstrata = 1, nrows = nrows, ncovars = ncovars, effectSizeSd = 0.5,
                               eCovarsPerRow = 2, model = "logistic")
    convertToCyclopsData(sim$outcomes, sim$covariates, modelType = "lr", addIntercept = TRUE, quiet = TRUE)
}

cvControl <- function(threads, ...) {
    createControl(cvType = "auto", fold = 5, cvRepetitions = 2, seed = 1, resetCoefficients = TRUE,
                  startingVariance = 0.01, noiseLevel = "silent", threads = threads, ...)
}

test_that("Cross-validation does not depend on the number of threads", {
    cyclopsData <- simulateLr()
    prior <- createPrior("laplace", exclude = c(0), useCrossValidation = TRUE)
    fits <- lapply(c(1, 2, 3), function(threads) {
        fitCyclopsModel(cyclopsData, prior = prior, forceNewObject = TRUE, control = cvControl(threads))
    })
    for (i in 2:3) {
        expect_identical(fits[[i]]$variance, fits[[1]]$variance)
        expect_identical(coef(fits[[i]]), coef(fits[[1]]))
    }
})

test_that("Cross-validation keeps fixed coefficients fixed with threads", {
    cyclopsData <- simulateLr()
    prior <- createPrior("laplace", exclude = c(0), useCrossValidation = TRUE)
    J <- getNumberOfCovariates(cyclopsData)
    fixed <- c(FALSE, TRUE, TRUE, rep(FALSE, J - 3))
    start <- c(-1, 0.5, -0.5, rep(0, J - 3))
    fits <- lapply(c(1, 3), function(threads) {
        fitCyclopsModel(cyclopsData, prior = prior, forceNewObject = TRUE, control = cvControl(threads),
                        startingCoefficients = start, fixedCoefficients = fixed)
    })
    expect_identical(fits[[2]]$variance, fits[[1]]$variance)
    expect_identical(coef(fits[[2]]), coef(fits[[1]]))
    expect_equivalent(coef(fits[[2]])[2:3], c(0.5, -0.5))
})

test_that("A final fit that fails the gradient criterion does not repeat the cross-validation", {
    # x1 only in controls and no intercept: the gradient criterion, sum(y * xBeta), cannot see x1 move
    set.seed(7)
    n <- 2000
    y <- rbinom(n, 1, 0.3)
    x1 <- ifelse(y == 0, rbinom(n, 1, 0.3), 0)
    x2 <- rbinom(n, 1, 0.3)
    covariates <- rbind(data.frame(rowId = which(x1 == 1), covariateId = 1, covariateValue = 1),
                        data.frame(rowId = which(x2 == 1), covariateId = 2, covariateValue = 1))
    cyclopsData <- convertToCyclopsData(data.frame(rowId = 1:n, y = y), covariates, modelType = "lr",
                                        addIntercept = FALSE, quiet = TRUE)
    expect_warning(log <- capture.output(
        fit <- fitCyclopsModel(cyclopsData, prior = createPrior("laplace", useCrossValidation = TRUE),
                               control = createControl(noiseLevel = "quiet", cvType = "grid", lowerLimit = 1e-4,
                                                       upperLimit = 1e-4, gridSteps = 1, fold = 5, seed = 1,
                                                       algorithm = "ccd"))), # the "gradient" criterion's failure
        "BLR convergence")
    expect_equal(length(grep("pred log like = ", log)), 5) # each fold fit once
    expect_equal(length(grep("Not computed", log)), 0)
    expect_equal(fit$return_flag, "SUCCESS")
    expect_equal(fit$cv_failed_folds, 0)
    expect_equal(fit$variance, 1e-4)
})

test_that("Threads do not change a logistic regression fit", {
    set.seed(42)
    sim <- simulateCyclopsData(nstrata = 1, nrows = 1000, ncovars = 100, model = "logistic")
    data <- convertToCyclopsData(sim$outcomes, sim$covariates, modelType = "lr", quiet = TRUE)
    fits <- lapply(c(1, 4), function(threads) {
        fitCyclopsModel(data, prior = createPrior("laplace", 0.1, exclude = 0), forceNewObject = TRUE, warnings = FALSE,
                        control = createControl(noiseLevel = "silent", threads = threads))
    })
    expect_identical(coef(fits[[2]]), coef(fits[[1]]))
})

test_that("Cross-validation options of the fold fits do not depend on the number of threads", {
    cyclopsData <- simulateLr()
    prior <- createPrior("laplace", exclude = c(0), useCrossValidation = TRUE)
    fits <- lapply(c(1, 3), function(threads) {
        fitCyclopsModel(cyclopsData, prior = prior, forceNewObject = TRUE,
                        control = cvControl(threads, cvSearchDirection = "down", cvConvergenceType = "lange",
                                            cvTolerance = 1e-7, cvWarmStart = TRUE, cvRefine = TRUE,
                                            cvNullModelBound = TRUE))
    })
    expect_identical(fits[[2]]$variance, fits[[1]]$variance)
    expect_identical(coef(fits[[2]]), coef(fits[[1]]))

    # Defaults reproduce the explicit settings of the default fitter
    default <- fitCyclopsModel(cyclopsData, prior = prior, forceNewObject = TRUE, control = cvControl(1))
    explicit <- fitCyclopsModel(cyclopsData, prior = prior, forceNewObject = TRUE,
                                control = cvControl(1, cvSearchDirection = "auto", cvWarmStart = FALSE,
                                                    cvRefine = FALSE, cvNullModelBound = FALSE))
    expect_identical(default$variance, explicit$variance)
    expect_identical(coef(default), coef(explicit))
})

test_that("Cross-validation without resetCoefficients does not depend on the number of threads", {
    cyclopsData <- simulateLr()
    prior <- createPrior("laplace", exclude = c(0), useCrossValidation = TRUE)
    fits <- lapply(c(1, 3), function(threads) { # as PatientLevelPrediction calls it
        fitCyclopsModel(cyclopsData, prior = prior, forceNewObject = TRUE,
                        control = createControl(cvType = "auto", fold = 3, seed = 1, startingVariance = 0.01,
                                                noiseLevel = "silent", threads = threads))
    })
    expect_identical(fits[[2]]$variance, fits[[1]]$variance)
    expect_identical(coef(fits[[2]]), coef(fits[[1]]))

    warmStart <- function(...) Cyclops:::.resolveControl(createControl(...), "lr", 10)$cvWarmStart
    expect_true(warmStart())
    expect_false(warmStart(resetCoefficients = TRUE))
    expect_false(warmStart(fitter = "legacy"))
    expect_false(warmStart(cvWarmStart = FALSE))
})

test_that("Cross-validation with the super fitter does not depend on the number of threads", {
    cyclopsData <- simulateLr()
    prior <- createPrior("laplace", exclude = c(0), useCrossValidation = TRUE)
    fits <- lapply(c(1, 3), function(threads) {
        fitCyclopsModel(cyclopsData, prior = prior, forceNewObject = TRUE,
                        control = cvControl(threads, fitter = "super"))
    })
    expect_equal(fits[[1]]$return_flag, "SUCCESS")
    expect_identical(fits[[2]]$variance, fits[[1]]$variance)
    expect_identical(coef(fits[[2]]), coef(fits[[1]]))
})

test_that("The auto-search does not evaluate variances below the null-model variance", {
    set.seed(123)
    sim <- simulateCyclopsData(nstrata = 1, nrows = 2000, ncovars = 40, effectSizeSd = 0.5, eCovarsPerRow = 2,
                               model = "logistic")
    cyclopsData <- convertToCyclopsData(sim$outcomes, sim$covariates, modelType = "lr", addIntercept = TRUE,
                                        quiet = TRUE)
    # lambda max: the largest |gradient| of a covariate at the intercept-only fit
    y <- sim$outcomes$y[match(sim$covariates$rowId, sim$outcomes$rowId)]
    gradient <- tapply(sim$covariates$covariateValue * (mean(sim$outcomes$y) - y), sim$covariates$covariateId, sum)
    nullVariance <- 2 / max(abs(gradient))^2

    search <- function(...) {
        log <- capture.output(fit <- fitCyclopsModel(cyclopsData, forceNewObject = TRUE, warnings = FALSE,
            prior = createPrior("laplace", exclude = c(0), useCrossValidation = TRUE),
            control = createControl(cvType = "auto", fold = 5, seed = 1, fitter = "super", noiseLevel = "quiet",
                                    startingVariance = nullVariance / 1000, ...)))
        tried <- as.numeric(sub(".*Grid-point #[0-9]+ at ([0-9.eE+-]+).*", "\\1",
                                grep("Grid-point", log, value = TRUE)))
        list(fit = fit, tried = unique(tried), log = log)
    }
    bounded <- search()
    reported <- as.numeric(sub(".*null-model variance ([0-9.eE+-]+).*", "\\1",
                               grep("null-model variance", bounded$log, value = TRUE)))
    expect_equal(reported, nullVariance, tolerance = 1E-4)
    expect_equal(bounded$tried[1], reported, tolerance = 1E-4) # the start lay below it
    expect_true(all(bounded$tried >= reported * (1 - 1E-4)))
    expect_gt(sum(coef(bounded$fit)[-1] != 0), 0)

    unbounded <- search(cvNullModelBound = FALSE)
    expect_lt(unbounded$tried[1], nullVariance)
})

test_that("Cox cross-validation with threads > folds (setSecondOrderThreads) and fp32 threads are bit-exact", {
    skip_on_cran() # threads
    set.seed(141)
    K <- 2500
    p <- 80 # n >= 32 exercises parallel colRangeS2 inside CV folds when threads > fold
    X <- matrix(rbinom(K * p, 1, 0.15), K, p)
    X[, 71:80] <- matrix(rnorm(K * 10), K, 10)
    eta <- drop(X[, c(1:5, 71:73)] %*% c(0.4, -0.35, 0.3, -0.25, 0.2, 0.3, -0.25, 0.2))
    tObs <- ceiling(rexp(K, 0.05 * exp(eta)))
    y <- rbinom(K, 1, 0.65)
    nz <- which(X != 0, arr.ind = TRUE)
    covDf <- data.frame(rowId = nz[, 1], covariateId = nz[, 2], covariateValue = X[nz])
    covDf <- covDf[order(covDf$rowId, covDf$covariateId), ]
    outDf <- data.frame(rowId = seq_len(K), y = y, time = tObs)

    cd64 <- convertToCyclopsData(outDf, covDf, modelType = "cox", floatingPoint = 64, quiet = TRUE)
    for (priorType in c("laplace", "normal")) {
        prior <- createPrior(priorType, useCrossValidation = TRUE)
        f1 <- fitCyclopsModel(cd64, prior = prior, forceNewObject = TRUE, warnings = FALSE,
                              control = createControl(cvType = "auto", fold = 3, seed = 7, startingVariance = 0.05,
                                                      convergenceType = "gap", tolerance = 1e-6,
                                                      threads = 1, noiseLevel = "silent"))
        f3 <- fitCyclopsModel(cd64, prior = prior, forceNewObject = TRUE, warnings = FALSE,
                              control = createControl(cvType = "auto", fold = 3, seed = 7, startingVariance = 0.05,
                                                      convergenceType = "gap", tolerance = 1e-6,
                                                      threads = 3, noiseLevel = "silent"))
        f6 <- fitCyclopsModel(cd64, prior = prior, forceNewObject = TRUE, warnings = FALSE,
                              control = createControl(cvType = "auto", fold = 3, seed = 7, startingVariance = 0.05,
                                                      convergenceType = "gap", tolerance = 1e-6,
                                                      threads = 6, noiseLevel = "silent"))
        expect_identical(f3$variance, f1$variance)
        expect_identical(coef(f3), coef(f1))
        expect_identical(f6$variance, f1$variance)
        expect_identical(coef(f6), coef(f1))
    }

    # fp32 single-precision Cox with threads = 1 vs 4 (exercises computeGradientsAndHessians !hazardSums gating)
    cd32 <- convertToCyclopsData(outDf, covDf, modelType = "cox", floatingPoint = 32, quiet = TRUE)
    fp1 <- fitCyclopsModel(cd32, prior = createPrior("laplace", 0.05), forceNewObject = TRUE, warnings = FALSE,
                           control = createControl(threads = 1, noiseLevel = "silent"))
    fp4 <- fitCyclopsModel(cd32, prior = createPrior("laplace", 0.05), forceNewObject = TRUE, warnings = FALSE,
                           control = createControl(threads = 4, noiseLevel = "silent"))
    expect_identical(coef(fp4), coef(fp1))
})

test_that("A fit keeps its control and its prior at the selected variance", {
    cyclopsData <- simulateLr(nrows = 500, ncovars = 10)
    prior <- createPrior("laplace", exclude = c(0), useCrossValidation = TRUE)
    fit <- fitCyclopsModel(cyclopsData, prior = prior, control = cvControl(1, algorithm = "ccd"))
    expect_equal(fit$control$algorithm, "ccd")
    expect_false(fit$prior$useCrossValidation)
    expect_identical(fit$prior$variance, fit$variance)
    refit <- fitCyclopsModel(cyclopsData, prior = fit$prior, control = fit$control)
    expect_equal(coef(refit), coef(fit), tolerance = 1e-5)
})

test_that("Wide L1 lr default CV folds use kkt-guided path, stay thread-invariant, and keep final fit certified", {
    withr::local_seed(505, .rng_kind = "Mersenne-Twister", .rng_normal_kind = "Inversion", .rng_sample_kind = "Rejection")
    n <- 1200
    p <- 1100 # >= activeSetMinCovariates (1000) so activeSetEvery = 10 activates
    # Sparse binary covariates plus a block of near-duplicate correlated columns (0.95 overlap)
    # Give signal columns higher prevalence (0.15) so the selected model has a non-trivial active support
    sig <- c(1L, seq(10L, 120L, by = 10L))
    prev <- rep(0.025, p)
    prev[sig] <- 0.15
    nnzPerCol <- pmax(2L, rbinom(p, n, prev))
    rows <- unlist(lapply(nnzPerCol, function(k) sort(sample.int(n, k))), use.names = FALSE)
    cols <- rep(seq_len(p), nnzPerCol)
    # Replace cols 2..5 with near-duplicates of col 1
    base1 <- rows[cols == 1L]
    keep <- cols > 5L
    extraRows <- list(base1)
    extraCols <- list(rep(1L, length(base1)))
    for (j in 2:5) {
        s <- sort(unique(c(base1[runif(length(base1)) < 0.95], sample.int(n, 3))))
        extraRows[[j]] <- s
        extraCols[[j]] <- rep(j, length(s))
    }
    allRows <- c(unlist(extraRows, use.names = FALSE), rows[keep])
    allCols <- c(unlist(extraCols, use.names = FALSE), cols[keep])
    ord <- order(allRows, allCols)
    allRows <- allRows[ord]
    allCols <- allCols[ord]
    w <- rep(c(1.4, -1.3), length.out = length(sig))
    eta <- rep(-0.6, n)
    for (k in seq_along(sig)) {
        idx <- allRows[allCols == sig[k]]
        eta[idx] <- eta[idx] + w[k]
    }
    y <- rbinom(n, 1, plogis(eta))
    cd <- convertToCyclopsData(data.frame(rowId = seq_len(n), y = y),
                               data.frame(rowId = allRows, covariateId = allCols, covariateValue = 1),
                               modelType = "lr", quiet = TRUE)
    prior <- createPrior("laplace", exclude = c(0), useCrossValidation = TRUE)
    folds <- data.frame(rowId = seq_len(n), fold = rep(1:3, length.out = n))

    # 1. Bit-exact across threads on default CV folds (kkt-guided L1 path)
    f1 <- fitCyclopsModel(cd, prior = prior, forceNewObject = TRUE, warnings = FALSE, cvFolds = folds,
                          control = createControl(cvType = "auto", startingVariance = 0.01,
                                                  threads = 1, noiseLevel = "silent"))
    f2 <- fitCyclopsModel(cd, prior = prior, forceNewObject = TRUE, warnings = FALSE, cvFolds = folds,
                          control = createControl(cvType = "auto", startingVariance = 0.01,
                                                  threads = 2, noiseLevel = "silent"))
    expect_equal(f1$return_flag, "SUCCESS")
    expect_gt(sum(coef(f1)[-1] != 0), 8)
    expect_identical(f2$variance, f1$variance)
    expect_identical(coef(f2), coef(f1))

    # 2. Final full-data fit remains certified to gap <= 1e-6 (not stopped at fold kkt tolerance)
    expect_true(isTRUE(f1$convergence$certified))
    expect_equal(f1$convergence$certificate, "dual")
    expect_lte(f1$convergence$gapEstimate, f1$convergence$tauEff)

    # 3. Non-vacuous check: kkt-guided folds (activeSetEvery = 10) actually diverge from Newton-first
    #    (activeSetEvery = 0) and explicit certified gap folds, while matching their selected variance closely
    noActive <- fitCyclopsModel(cd, prior = prior, forceNewObject = TRUE, warnings = FALSE, cvFolds = folds,
                                control = createControl(cvType = "auto", startingVariance = 0.01,
                                                        activeSetEvery = 0, threads = 1, noiseLevel = "silent"))
    explicit <- fitCyclopsModel(cd, prior = prior, forceNewObject = TRUE, warnings = FALSE, cvFolds = folds,
                                control = createControl(cvType = "auto", startingVariance = 0.01,
                                                        cvConvergenceType = "gap", cvTolerance = 1E-5,
                                                        threads = 1, noiseLevel = "silent"))
    expect_false(identical(f1$variance, noActive$variance))
    expect_equal(f1$variance, noActive$variance, tolerance = 5E-3)
    expect_equal(f1$variance, explicit$variance, tolerance = 5E-3)
    expect_equal(f1$log_likelihood, explicit$log_likelihood, tolerance = 1E-2)

    # 4. returnCvPredictions = TRUE refits at the selected variance stay certified (matching fixed-variance
    #    fold refits to tight tolerance) and bit-exact across threads
    pred1 <- fitCyclopsModel(cd, prior = prior, forceNewObject = TRUE, warnings = FALSE,
                             returnCvPredictions = TRUE, cvFolds = folds,
                             control = createControl(cvType = "auto", startingVariance = 0.01,
                                                     threads = 1, noiseLevel = "silent"))
    pred2 <- fitCyclopsModel(cd, prior = prior, forceNewObject = TRUE, warnings = FALSE,
                             returnCvPredictions = TRUE, cvFolds = folds,
                             control = createControl(cvType = "auto", startingVariance = 0.01,
                                                     threads = 2, noiseLevel = "silent"))
    refPred <- fitCyclopsModel(cd, prior = createPrior("laplace", variance = pred1$variance, exclude = c(0)),
                               forceNewObject = TRUE, warnings = FALSE,
                               returnCvPredictions = TRUE, cvFolds = folds,
                               control = createControl(threads = 1, noiseLevel = "silent"))
    expect_identical(pred1$variance, f1$variance)
    expect_identical(coef(pred1), coef(f1))
    expect_identical(pred2$variance, pred1$variance)
    expect_identical(pred2$cvPredictions$prediction, pred1$cvPredictions$prediction)
    expect_equal(pred1$cvPredictions$prediction, refPred$cvPredictions$prediction, tolerance = 1E-5)

    # 5. Elastic-net (both L1 and L2) wide lr CV also activates kkt-guided folds, stays thread-invariant,
    #    and meets gap tolerance on the final fit
    enPrior <- createPrior("elasticnet", laplaceFraction = 0.5, exclude = c(0), useCrossValidation = TRUE)
    en1 <- fitCyclopsModel(cd, prior = enPrior, forceNewObject = TRUE, warnings = FALSE, cvFolds = folds,
                           control = createControl(cvType = "auto", startingVariance = 0.01,
                                                   threads = 1, noiseLevel = "silent"))
    en2 <- fitCyclopsModel(cd, prior = enPrior, forceNewObject = TRUE, warnings = FALSE, cvFolds = folds,
                           control = createControl(cvType = "auto", startingVariance = 0.01,
                                                   threads = 2, noiseLevel = "silent"))
    expect_equal(en1$return_flag, "SUCCESS")
    expect_lte(en1$convergence$gapEstimate, en1$convergence$tauEff)
    expect_identical(en2$variance, en1$variance)
    expect_identical(coef(en2), coef(en1))
})

test_that("Wide L1 plr default CV uses kkt-guided active-set folds only with plrCostModel = 'lr'", {
    withr::local_seed(606, .rng_kind = "Mersenne-Twister", .rng_normal_kind = "Inversion", .rng_sample_kind = "Rejection")
    n <- 500
    p <- 1005 # >= activeSetMinCovariates (1000) so activeSetEvery = 10 activates by default
    intervals <- 3L
    sig <- seq_len(12L)
    prev <- rep(0.015, p)
    prev[sig] <- 0.20
    nnzPerCol <- pmax(2L, rbinom(p, n, prev))
    rows <- unlist(lapply(nnzPerCol, function(k) sort(sample.int(n, k))), use.names = FALSE)
    cols <- rep(seq_len(p), nnzPerCol)
    w <- rep(c(1.3, -1.2), length.out = length(sig))
    etaBase <- rep(-1.5, n)
    for (k in seq_along(sig)) {
        idx <- rows[cols == sig[k]]
        etaBase[idx] <- etaBase[idx] + w[k]
    }
    tIdx <- integer(n)
    y <- integer(n)
    for (i in seq_len(n)) {
        for (k in seq_len(intervals)) {
            if (rbinom(1, 1, plogis(etaBase[i] + 0.15 * (k - 1L))) == 1L) {
                tIdx[i] <- k
                y[i] <- 1L
                break
            }
        }
        if (y[i] == 0L) tIdx[i] <- intervals
    }
    subjects <- data.frame(rowId = seq_len(n), entry = 1L, exit = tIdx, y = y)
    timeBasis <- data.frame(interval = seq_len(intervals), covariateId = p + 1L,
                            covariateValue = seq_len(intervals) / intervals)
    plrData <- convertToCyclopsData(subjects,
                                    data.frame(rowId = rows, covariateId = cols, covariateValue = 1),
                                    modelType = "plr", timeBasis = timeBasis, quiet = TRUE)
    prior <- createPrior("laplace", exclude = c(0), useCrossValidation = TRUE)
    folds <- data.frame(rowId = seq_len(n), fold = rep(1:3, length.out = n))

    # Default plr (plrCostModel = "plr") keeps Newton-first (identical to explicit activeSetEvery = 0)
    plrDef <- fitCyclopsModel(plrData, prior = prior, forceNewObject = TRUE, warnings = FALSE, cvFolds = folds,
                              control = createControl(cvType = "auto", startingVariance = 0.01,
                                                      threads = 1, noiseLevel = "silent"))
    plrDefOff <- fitCyclopsModel(plrData, prior = prior, forceNewObject = TRUE, warnings = FALSE, cvFolds = folds,
                                 control = createControl(cvType = "auto", startingVariance = 0.01,
                                                         activeSetEvery = 0, threads = 1, noiseLevel = "silent"))
    expect_identical(plrDef$variance, plrDefOff$variance)
    expect_identical(coef(plrDef), coef(plrDefOff))

    # plr with plrCostModel = "lr" activates kkt-guided active-set folds and certifies final fit
    plrLr <- fitCyclopsModel(plrData, prior = prior, forceNewObject = TRUE, warnings = FALSE, cvFolds = folds,
                             control = createControl(cvType = "auto", startingVariance = 0.01,
                                                     plrCostModel = "lr", threads = 1, noiseLevel = "silent"))
    plrLrOff <- fitCyclopsModel(plrData, prior = prior, forceNewObject = TRUE, warnings = FALSE, cvFolds = folds,
                                control = createControl(cvType = "auto", startingVariance = 0.01,
                                                        activeSetEvery = 0, plrCostModel = "lr",
                                                        threads = 1, noiseLevel = "silent"))
    expect_equal(plrLr$return_flag, "SUCCESS")
    expect_true(isTRUE(plrLr$convergence$certified))
    expect_equal(plrLr$convergence$certificate, "dual")
    expect_false(identical(plrLr$variance, plrLrOff$variance))
    expect_equal(plrLr$variance, plrLrOff$variance, tolerance = 5E-3)
})
