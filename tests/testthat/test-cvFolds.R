library("testthat")

# Logistic data with large, shuffled row ids, and PLP-style folds (stratified by outcome, labels "a" to "e")
foldData <- function() {
    set.seed(7)
    sim <- simulateCyclopsData(nstrata = 1, nrows = 3000, ncovars = 200, eCovarsPerRow = 8, model = "logistic")
    ids <- sample(5e9, 3000) # beyond 32 bits
    sim$outcomes$rowId <- ids[sim$outcomes$rowId]
    sim$covariates$rowId <- ids[sim$covariates$rowId]
    o <- sim$outcomes
    folds <- data.frame(rowId = o$rowId, fold = 0L)
    for (y in 0:1) {
        rows <- which(o$y == y)
        folds$fold[rows] <- sample(rep(1:5, length.out = length(rows)))
    }
    folds <- folds[sample(nrow(folds)), ] # any order
    folds$fold <- c("a", "b", "c", "d", "e")[folds$fold] # any labels
    list(sim = sim, folds = folds,
         data = function() convertToCyclopsData(sim$outcomes, sim$covariates, modelType = "lr", quiet = TRUE))
}

# out-of-fold predictions by refitting each fold at the given variance, as PLP's getCV() does
refitPredictions <- function(data, variance, foldOfRow) {
    prediction <- rep(NA_real_, length(foldOfRow))
    for (f in unique(foldOfRow[!is.na(foldOfRow)])) {
        fit <- fitCyclopsModel(data, createPrior("laplace", variance = variance),
                               createControl(tolerance = 1e-8, noiseLevel = "silent"),
                               weights = as.numeric(!is.na(foldOfRow) & foldOfRow != f), forceNewObject = TRUE,
                               warnings = FALSE)
        p <- predict(fit)
        prediction[which(foldOfRow == f)] <- p[which(foldOfRow == f)]
    }
    prediction
}

prior <- createPrior("laplace", useCrossValidation = TRUE)
control <- createControl(cvType = "auto", seed = 1, noiseLevel = "silent", tolerance = 1e-8)

test_that("given folds are used, and out-of-fold predictions match refits of each fold", {
    d <- foldData()
    fit <- fitCyclopsModel(d$data(), prior, control, cvFolds = d$folds, returnCvPredictions = TRUE)
    cp <- fit$cvPredictions
    expect_equal(nrow(cp), 3000)
    expect_false(anyNA(cp$prediction))
    expect_equal(cp$fold, d$folds$fold[match(as.character(cp$rowId), as.character(d$folds$rowId))])
    expect_true(setequal(cp$rowId, d$sim$outcomes$rowId))
    expect_equal(cp$prediction, refitPredictions(d$data(), fit$variance, cp$fold), tolerance = 1e-5)

    # the seed does not change given folds; predictions only when asked
    other <- fitCyclopsModel(d$data(), prior, createControl(cvType = "auto", seed = 99, noiseLevel = "silent",
                                                            tolerance = 1e-8), cvFolds = d$folds)
    expect_equal(other$variance, fit$variance)
    expect_null(other$cvPredictions)
})

test_that("random folds report the folds they used", {
    d <- foldData()
    fit <- fitCyclopsModel(d$data(), prior, control, returnCvPredictions = TRUE)
    cp <- fit$cvPredictions
    expect_equal(length(unique(cp$fold)), 10)
    expect_equal(cp$prediction, refitPredictions(d$data(), fit$variance, cp$fold), tolerance = 1e-5)
    plain <- fitCyclopsModel(d$data(), prior, control)
    expect_equal(fit$variance, plain$variance)
    expect_equal(coef(fit), coef(plain))
})

test_that("out-of-fold predictions of a matrix without row names have the row numbers as rowId", {
    set.seed(8)
    n <- 200
    x <- matrix(rnorm(n * 2), n, 2)
    y <- rbinom(n, 1, plogis(x[, 1]))
    fit <- function(x, ...) {
        fitCyclopsModel(createCyclopsData(y = y, dx = Matrix::Matrix(x), modelType = "lr"), prior, control,
                        returnCvPredictions = TRUE, ...)$cvPredictions
    }
    random <- fit(x)
    expect_equal(random$rowId, seq_len(n))
    expect_false(anyNA(random$prediction))
    expect_equal(fit(x, cvFolds = random$fold), random) # given folds

    named <- fit(matrix(x, n, 2, dimnames = list(paste0("r", seq_len(n)), NULL)))
    expect_equal(named$rowId, paste0("r", seq_len(n)))
    expect_equal(named[, -1], random[, -1])
})

test_that("rows with weight 0 may lack a fold and get no prediction", {
    d <- foldData()
    weights <- rep(1, 3000)
    weights[1:100] <- 0 # rows in data order: the outcomes are sorted by rowId
    data <- d$data()
    rowIds <- sort(d$sim$outcomes$rowId)
    folds <- d$folds[!(as.character(d$folds$rowId) %in% as.character(rowIds[1:50])), ] # 50 of them without a fold
    expect_no_warning(fit <- fitCyclopsModel(data, prior, control, weights = weights, cvFolds = folds,
                                             returnCvPredictions = TRUE),
                      message = "refits") # NA by design is no failed refit
    cp <- fit$cvPredictions
    expect_true(all(is.na(cp$prediction[1:100])))
    expect_false(anyNA(cp$prediction[-(1:100)]))
    expect_true(all(is.na(cp$fold[1:50])))
    # a row with positive weight needs a fold
    expect_error(fitCyclopsModel(d$data(), prior, control, cvFolds = folds), "positive weight have no fold")
})

test_that("cvFolds and returnCvPredictions check their arguments", {
    d <- foldData()
    folds <- d$folds
    expect_error(fitCyclopsModel(d$data(), prior, createControl(fold = 10, noiseLevel = "silent"), cvFolds = folds),
                 "control\\$fold is 10 but cvFolds has 5 folds")
    expect_silent(fitCyclopsModel(d$data(), prior, createControl(fold = 5, noiseLevel = "silent"), cvFolds = folds,
                                  warnings = FALSE))
    expect_error(fitCyclopsModel(d$data(), prior, createControl(cvRepetitions = 2, noiseLevel = "silent"),
                                 cvFolds = folds), "cvRepetitions")
    expect_error(fitCyclopsModel(d$data(), prior, control, cvFolds = rbind(folds, folds[1, ])), "duplicate")
    expect_error(fitCyclopsModel(d$data(), prior, control, cvFolds = rbind(folds, data.frame(rowId = 1, fold = "a"))),
                 "not in the data")
    expect_error(fitCyclopsModel(d$data(), prior, control, cvFolds = transform(folds, fold = "a")), "two folds")
    expect_error(fitCyclopsModel(d$data(), prior, control, cvFolds = rep(1:2, 1500)), "data frame")
    expect_error(fitCyclopsModel(d$data(), createPrior("laplace", 0.1), control, cvFolds = folds), "useCrossValidation")
})

test_that("conditional models keep strata in one fold; predictions are for lr, pr and ls", {
    set.seed(8)
    sim <- simulateCyclopsData(nstrata = 300, nrows = 1500, ncovars = 50, eCovarsPerRow = 5, model = "logistic")
    data <- convertToCyclopsData(sim$outcomes, sim$covariates, modelType = "clr", quiet = TRUE)
    strata <- unique(sim$outcomes$stratumId)
    foldOfStratum <- setNames(sample(rep(1:4, length.out = length(strata))), strata)
    folds <- data.frame(rowId = sim$outcomes$rowId, fold = foldOfStratum[as.character(sim$outcomes$stratumId)])
    controlC <- createControl(cvType = "auto", selectorType = "byPid", seed = 1, noiseLevel = "silent")
    fit <- fitCyclopsModel(data, prior, controlC, cvFolds = folds)
    expect_equal(fit$return_flag, "SUCCESS")
    bad <- folds
    r <- which(duplicated(sim$outcomes$stratumId))[1] # a row of a stratum with several rows
    bad$fold[r] <- bad$fold[r] %% 4 + 1
    expect_error(fitCyclopsModel(data, prior, controlC, cvFolds = bad), "same cross-validation fold")
    expect_error(fitCyclopsModel(data, prior, controlC, cvFolds = folds, returnCvPredictions = TRUE),
                 "returnCvPredictions is available")
    # a row of weight 0 without a fold takes its stratum's
    weights <- as.numeric(.cyclopsGetRowLabels(data) != as.character(sim$outcomes$rowId[r])) # data order
    fit0 <- fitCyclopsModel(data, prior, controlC, weights = weights, cvFolds = folds[-r, ], warnings = FALSE)
    expect_equal(fit0$return_flag, "SUCCESS")
})

test_that("out-of-fold predictions keep row ids beyond 53 bits", {
    set.seed(10)
    sim <- simulateCyclopsData(nstrata = 1, nrows = 400, ncovars = 20, eCovarsPerRow = 4, model = "logistic")
    ids <- bit64::as.integer64("9007199254740993") + bit64::as.integer64(sample(1e6, 400)) # above 2^53
    sim$outcomes$rowId <- ids[sim$outcomes$rowId]
    sim$covariates$rowId <- ids[sim$covariates$rowId]
    data <- convertToCyclopsData(sim$outcomes, sim$covariates, modelType = "lr", quiet = TRUE)
    folds <- data.frame(rowId = sim$outcomes$rowId, fold = rep(1:4, 100))
    fit <- fitCyclopsModel(data, prior, createControl(cvType = "auto", seed = 1, noiseLevel = "silent", minCVData = 10),
                           cvFolds = folds, returnCvPredictions = TRUE, warnings = FALSE)
    cp <- fit$cvPredictions
    expect_true(bit64::is.integer64(cp$rowId))
    expect_true(all(as.character(cp$rowId) %in% as.character(folds$rowId)))
    expect_equal(length(unique(as.character(cp$rowId))), 400)
})

test_that("rowIds given as a factor or as text select the same folds as numbers", {
    set.seed(11)
    sim <- simulateCyclopsData(nstrata = 1, nrows = 400, ncovars = 20, eCovarsPerRow = 4, model = "logistic")
    data <- convertToCyclopsData(sim$outcomes, sim$covariates, modelType = "lr", quiet = TRUE)
    folds <- data.frame(rowId = sim$outcomes$rowId, fold = sample(rep(1:4, 100))) # ids 1 to 400
    folds <- folds[sample(nrow(folds)), ]
    fitWith <- function(rowId) {
        fitCyclopsModel(data, prior, createControl(cvType = "auto", seed = 1, noiseLevel = "silent", minCVData = 10),
                        cvFolds = data.frame(rowId = rowId, fold = folds$fold), returnCvPredictions = TRUE,
                        warnings = FALSE)
    }
    byNumber <- fitWith(folds$rowId)
    # the levels of a factor of text sort as text ("1", "10", "100", ...), so its codes are not the ids
    for (rowId in list(factor(as.character(folds$rowId)), as.character(folds$rowId))) {
        fit <- fitWith(rowId)
        cp <- fit$cvPredictions
        expect_true(is.character(cp$rowId))
        expect_equal(cp$fold, folds$fold[match(cp$rowId, as.character(folds$rowId))])
        expect_equal(fit$variance, byNumber$variance)
        expect_equal(cp$prediction, byNumber$cvPredictions$prediction)
    }
})

test_that("formula data take a vector of folds in data order", {
    set.seed(9)
    n <- 600
    df <- data.frame(x1 = rnorm(n), x2 = rnorm(n), x3 = rbinom(n, 1, 0.3))
    df$y <- rpois(n, exp(0.2 + 0.3 * df$x1 - 0.2 * df$x3))
    data <- createCyclopsData(y ~ x1 + x2 + x3, data = df, modelType = "pr")
    fold <- rep(1:3, length.out = n)
    fit <- fitCyclopsModel(data, createPrior("normal", useCrossValidation = TRUE, exclude = 1),
                           createControl(cvType = "auto", seed = 1, noiseLevel = "silent"), cvFolds = fold,
                           returnCvPredictions = TRUE, warnings = FALSE)
    expect_equal(fit$cvPredictions$fold, if (is.null(data$sortOrder)) fold else fold[data$sortOrder])
    expect_false(anyNA(fit$cvPredictions$prediction))
})

test_that("out-of-fold predictions are the same on 1 and 4 threads", {
    skip_on_cran() # threads
    d <- foldData()
    one <- fitCyclopsModel(d$data(), prior, control, cvFolds = d$folds, returnCvPredictions = TRUE)
    four <- fitCyclopsModel(d$data(), prior, createControl(cvType = "auto", seed = 1, noiseLevel = "silent",
                                                           tolerance = 1e-8, threads = 4),
                            cvFolds = d$folds, returnCvPredictions = TRUE)
    expect_equal(four$variance, one$variance)
    expect_equal(four$cvPredictions$prediction, one$cvPredictions$prediction, tolerance = 1e-10)
})

# A fitHook like BrokenAdaptiveRidge's: it fits through fitCyclopsModel() and does not take the folds
plainHook <- function(variance) {
    prior <- createPrior("laplace", variance = variance)
    prior$fitHook <- function(cyclopsData, prior, control, weights, forceNewObject, returnEstimates,
                              startingCoefficients, fixedCoefficients) {
        prior$fitHook <- NULL
        fitCyclopsModel(cyclopsData, prior, control, weights, forceNewObject, returnEstimates,
                        startingCoefficients, fixedCoefficients, warnings = FALSE)
    }
    prior
}

test_that("a fixed prior gives out-of-fold predictions on given folds, and the fit on all rows", {
    d <- foldData()
    data <- d$data()
    fixedControl <- createControl(tolerance = 1e-8, noiseLevel = "silent")
    fit <- fitCyclopsModel(data, createPrior("laplace", variance = 0.05), fixedControl, cvFolds = d$folds,
                           returnCvPredictions = TRUE, warnings = FALSE)
    foldOfRow <- d$folds$fold[match(fit$cvPredictions$rowId, d$folds$rowId)]
    expect_equal(fit$cvPredictions$fold, foldOfRow)
    expect_equal(fit$cvPredictions$prediction, refitPredictions(d$data(), 0.05, foldOfRow), tolerance = 1e-6)
    plain <- fitCyclopsModel(d$data(), createPrior("laplace", variance = 0.05), fixedControl, warnings = FALSE)
    expect_equal(coef(fit), coef(plain), tolerance = 1e-6)
    expect_equal(predict(fit), predict(plain), tolerance = 1e-6) # the data object holds the fit on all rows
    expect_error(fitCyclopsModel(d$data(), createPrior("laplace", variance = 0.05), fixedControl,
                                 returnCvPredictions = TRUE), "needs cvFolds")
})

test_that("a fold fit at a fixed prior that starts at its mode predicts its fold, as in cross-validation", {
    # A Laplace prior at 1e-8 holds both coefficients at 0, where the fits start: POOR_BLR_STEP, under "lange" too
    n <- 200
    outcomes <- data.frame(rowId = 1:n, y = rep(0:3, n / 4), time = rep(c(1, 2, 1.5, 3, 2.5), n / 5))
    covariates <- data.frame(rowId = c(seq(1, n, 2), seq(1, n, 3)), covariateValue = 1)
    covariates$covariateId <- rep(1:2, c(length(seq(1, n, 2)), length(seq(1, n, 3))))
    folds <- data.frame(rowId = 1:n, fold = rep(1:4, n / 4))
    fit <- function(prior, convergenceType) {
        control <- createControl(algorithm = "ccd", convergenceType = convergenceType, noiseLevel = "silent",
                                 cvType = "grid", lowerLimit = 1e-8, upperLimit = 1e-8, gridSteps = 1)
        data <- convertToCyclopsData(outcomes, covariates, modelType = "pr", addIntercept = FALSE, quiet = TRUE)
        fitCyclopsModel(data, prior, control, cvFolds = folds, returnCvPredictions = TRUE)
    }
    for (type in c("gradient", "lange")) {
        warnings <- testthat::capture_warnings(fixed <- fit(createPrior("laplace", variance = 1e-8), type))
        expect_false(any(grepl("folds failed", warnings)), info = type)
        expect_equal(fixed$return_flag, "POOR_BLR_STEP", info = type)
        expect_equal(fixed$cvPredictions$prediction, outcomes$time[fixed$cvPredictions$rowId], info = type)
        cv <- suppressWarnings(fit(createPrior("laplace", useCrossValidation = TRUE), type))
        expect_equal(fixed$cvPredictions, cv$cvPredictions, info = type)
    }

    # a fold fit that stops short still has no predictions
    d <- foldData()
    short <- createControl(maxIterations = 1, noiseLevel = "silent")
    warnings <- testthat::capture_warnings(
        stopped <- fitCyclopsModel(d$data(), createPrior("laplace", variance = 0.05), short, cvFolds = d$folds,
                                   returnCvPredictions = TRUE))
    expect_true(any(grepl("The fits of 5 folds failed", warnings)))
    expect_true(all(is.na(stopped$cvPredictions$prediction)))
})

test_that("the kkt swindle goes on when its first active set starts at its mode", {
    # As many events as non-events, also within each fold: the intercept, which the swindle fits first, starts at its
    # mode, 0. The swindle stopped there (POOR_BLR_STEP) with the covariates at 0, also for the folds
    n <- 400
    set.seed(1)
    frame <- data.frame(y = rep(0:1, n / 2))
    for (j in 1:4) {
        frame[[paste0("x", j)]] <- rbinom(n, 1, 0.3 + 0.3 * frame$y * (j <= 2))
    }
    folds <- rep(1:4, each = n / 4)
    fit <- function(swindle, convergenceType, prior, ...) {
        control <- createControl(algorithm = "ccd", convergenceType = convergenceType, useKKTSwindle = swindle,
                                 tolerance = 1e-10, noiseLevel = "silent", cvType = "grid", lowerLimit = 1,
                                 upperLimit = 1, gridSteps = 1)
        fitCyclopsModel(createCyclopsData(y ~ x1 + x2 + x3 + x4, data = frame, modelType = "lr"), prior, control,
                        warnings = FALSE, ...)
    }
    for (type in c("gradient", "lange")) {
        swindle <- fit(TRUE, type, createPrior("laplace", variance = 1))
        expect_equal(swindle$return_flag, "SUCCESS", info = type)
        expect_equal(coef(swindle, ignoreConvergence = TRUE),
                     coef(fit(FALSE, type, createPrior("laplace", variance = 1))), tolerance = 1e-4, info = type)
        for (prior in list(createPrior("laplace", variance = 1), createPrior("laplace", useCrossValidation = TRUE))) {
            expect_equal(fit(TRUE, type, prior, cvFolds = folds, returnCvPredictions = TRUE)$cvPredictions,
                         fit(FALSE, type, prior, cvFolds = folds, returnCvPredictions = TRUE)$cvPredictions,
                         tolerance = 1e-4, info = type)
        }
        # a prior that holds the covariates at 0 leaves the flag, as without the swindle
        expect_equal(fit(TRUE, type, createPrior("laplace", variance = 1e-8))$return_flag,
                     fit(FALSE, type, createPrior("laplace", variance = 1e-8))$return_flag, info = type)
    }

    # a missing value makes the gradient of its covariate NaN: no reason for another round (it ran maxIterations)
    covariates <- data.frame(rowId = rep(1:n, 2), covariateId = rep(1:2, each = n),
                             covariateValue = c(frame$x1, frame$x2))
    covariates$covariateValue[n + 1] <- NA
    flag <- function(swindle) {
        data <- convertToCyclopsData(data.frame(rowId = 1:n, y = frame$y), covariates, modelType = "lr", quiet = TRUE)
        control <- createControl(algorithm = "ccd", convergenceType = "lange", useKKTSwindle = swindle,
                                 noiseLevel = "silent")
        fitCyclopsModel(data, createPrior("laplace", variance = 1e-8), control, warnings = FALSE)$return_flag
    }
    expect_equal(flag(TRUE), flag(FALSE))
})

test_that("an error within the kkt swindle leaves no covariate fixed for the next fit of the data", {
    set.seed(1)
    x <- matrix(rbinom(200 * 40, 1, 0.4), 200, 40)
    frame <- data.frame(y = rbinom(200, 1, plogis(drop(x[, 1:3] %*% c(1, -1, 1)) - 0.5)), x)
    data <- function() createCyclopsData(reformulate(names(frame)[-1], "y"), data = frame, modelType = "lr")
    fit <- function(data, ...) {
        fitCyclopsModel(data, createPrior("laplace", variance = 0.2), warnings = FALSE,
                        control = createControl(convergenceType = "lange", noiseLevel = "silent", ...))
    }
    reused <- data()
    expect_error(fit(reused, algorithm = "mm", useKKTSwindle = TRUE), "Non-increasing") # ("mm" stops so without it too)
    expect_equal(coef(fit(reused, algorithm = "ccd", tolerance = 1e-10)),
                 coef(fit(data(), algorithm = "ccd", tolerance = 1e-10)), tolerance = 1e-4)
})

test_that("a fitHook that does not take folds is refit on each fold's training rows", {
    d <- foldData()
    fixedControl <- createControl(tolerance = 1e-8, noiseLevel = "silent")
    fit <- fitCyclopsModel(d$data(), plainHook(0.05), fixedControl, cvFolds = d$folds, returnCvPredictions = TRUE)
    foldOfRow <- d$folds$fold[match(fit$cvPredictions$rowId, d$folds$rowId)]
    expect_equal(fit$cvPredictions$prediction, refitPredictions(d$data(), 0.05, foldOfRow), tolerance = 1e-6)
    expect_equal(coef(fit), coef(fitCyclopsModel(d$data(), createPrior("laplace", variance = 0.05), fixedControl,
                                                 warnings = FALSE)), tolerance = 1e-6)
    expect_error(fitCyclopsModel(d$data(), plainHook(0.05), fixedControl, cvFolds = d$folds), "does not take cvFolds")
    expect_s3_class(fitCyclopsModel(d$data(), plainHook(0.05), fixedControl), "cyclopsFit") # unchanged without folds
})

test_that("a fitHook that takes folds gets them and returns its own predictions", {
    d <- foldData()
    prior <- createPrior("laplace", variance = 0.05)
    received <- NULL
    prior$fitHook <- function(cyclopsData, prior, control, weights, forceNewObject, returnEstimates,
                              startingCoefficients, fixedCoefficients, cvFolds = NULL, returnCvPredictions = FALSE) {
        received <<- list(cvFolds = cvFolds, returnCvPredictions = returnCvPredictions)
        list(cvPredictions = "from the hook")
    }
    fit <- fitCyclopsModel(d$data(), prior, cvFolds = d$folds, returnCvPredictions = TRUE)
    expect_equal(fit$cvPredictions, "from the hook")
    expect_identical(received$cvFolds, d$folds)
    expect_true(received$returnCvPredictions)
})

test_that("out-of-fold predictions at a fixed prior keep weights, fixed coefficients and formula data in order", {
    set.seed(9)
    n <- 600
    df <- data.frame(x1 = rnorm(n), x2 = rnorm(n), x3 = rbinom(n, 1, 0.3))
    df$y <- rpois(n, exp(0.2 + 0.3 * df$x1 - 0.2 * df$x3))
    weights <- runif(n, 0.5, 1.5)
    fold <- rep(1:3, length.out = n)
    fixed <- c(FALSE, TRUE, FALSE, FALSE)
    start <- c(0, 0.3, 0, 0)
    fixedControl <- createControl(tolerance = 1e-8, noiseLevel = "silent")
    data <- createCyclopsData(y ~ x1 + x2 + x3, data = df, modelType = "pr")
    fit <- fitCyclopsModel(data, createPrior("normal", variance = 1, exclude = 1), fixedControl, weights = weights,
                           fixedCoefficients = fixed, startingCoefficients = start, cvFolds = fold,
                           returnCvPredictions = TRUE, warnings = FALSE)
    order <- if (is.null(data$sortOrder)) seq_len(n) else data$sortOrder
    manual <- rep(NA_real_, n) # data order
    for (k in 1:3) {
        g <- fitCyclopsModel(createCyclopsData(y ~ x1 + x2 + x3, data = df, modelType = "pr"),
                             createPrior("normal", variance = 1, exclude = 1), fixedControl,
                             weights = weights * (fold != k), fixedCoefficients = fixed, startingCoefficients = start,
                             warnings = FALSE)
        heldOut <- fold[order] == k
        manual[heldOut] <- predict(g)[heldOut]
    }
    expect_equal(fit$cvPredictions$prediction, manual, tolerance = 1e-6)
    expect_equal(unname(coef(fit)[2]), 0.3)
})

test_that("a fitHook gets coordinate descent unless its prior keeps the control as given", {
    d <- foldData()
    seen <- NULL
    hookPrior <- function(keepControl) {
        prior <- createPrior("laplace", variance = 0.05)
        prior$keepControl <- keepControl
        prior$fitHook <- function(cyclopsData, prior, control, ...) {
            seen <<- control$algorithm
            list()
        }
        prior
    }
    fitCyclopsModel(d$data(), hookPrior(FALSE), createControl(noiseLevel = "silent"))
    expect_equal(seen, "ccd")
    fitCyclopsModel(d$data(), hookPrior(TRUE), createControl(noiseLevel = "silent"))
    expect_null(seen)
    fitCyclopsModel(d$data(), hookPrior(TRUE), createControl(algorithm = "ccd", noiseLevel = "silent"))
    expect_equal(seen, "ccd")
})

test_that("a fitHook with only ... is refit per fold, not given the folds", {
    # as in BrokenAdaptiveRidge 1.0.2 and IterativeHardThresholding 1.0.3: ... goes to a function without the new arguments
    d <- foldData()
    inner <- function(cyclopsData, prior, control, weights, forceNewObject, returnEstimates, startingCoefficients,
                      fixedCoefficients) {
        prior$fitHook <- NULL
        fitCyclopsModel(cyclopsData, prior, control, weights, forceNewObject, returnEstimates, startingCoefficients,
                        fixedCoefficients, warnings = FALSE)
    }
    prior <- createPrior("laplace", variance = 0.05)
    prior$fitHook <- function(...) inner(...)
    fixedControl <- createControl(tolerance = 1e-8, noiseLevel = "silent")
    fit <- fitCyclopsModel(d$data(), prior, fixedControl, cvFolds = d$folds, returnCvPredictions = TRUE)
    foldOfRow <- d$folds$fold[match(fit$cvPredictions$rowId, d$folds$rowId)]
    expect_equal(fit$cvPredictions$prediction, refitPredictions(d$data(), 0.05, foldOfRow), tolerance = 1e-6)
})

test_that("fold predictions at a fixed prior do not depend on earlier evaluations, and check their folds", {
    set.seed(5)
    n <- 400
    x <- matrix(rnorm(n * 2), n, 2)
    y <- rbinom(n, 1, plogis(x %*% c(0.6, -0.4)))
    fold <- rep(1:3, length.out = n)
    loose <- createControl(noiseLevel = "silent", tolerance = 1e-4)
    prior <- createPrior("normal", variance = 1)
    fresh <- fitCyclopsModel(createCyclopsData(y ~ x - 1, modelType = "lr"), prior, loose, cvFolds = fold,
                             returnCvPredictions = TRUE)
    used <- createCyclopsData(y ~ x - 1, modelType = "lr")
    invisible(evaluateLikelihood(used, c(5, 5)))
    again <- fitCyclopsModel(used, prior, loose, cvFolds = fold, returnCvPredictions = TRUE)
    expect_identical(again$cvPredictions, fresh$cvPredictions)
    expect_identical(coef(again), coef(fresh))
    expect_equal(as.character(again$call[[1]]), "fitCyclopsModel")

    expect_error(fitCyclopsModel(createCyclopsData(y ~ x - 1, modelType = "lr"), prior, loose,
                                 weights = as.numeric(fold == 1), cvFolds = fold, returnCvPredictions = TRUE),
                 "no rows with positive weight")
    expect_error(fitCyclopsModel(createCyclopsData(y ~ x - 1, modelType = "lr"), prior,
                                 createControl(fold = 5, noiseLevel = "silent"), cvFolds = fold,
                                 returnCvPredictions = TRUE), "control\\$fold is 5")
})

test_that("a fitHook that names the fold arguments without defaults is called without folds", {
    d <- foldData()
    prior <- createPrior("laplace", variance = 0.05)
    prior$fitHook <- function(cyclopsData, prior, control, weights, forceNewObject, returnEstimates,
                              startingCoefficients, fixedCoefficients, cvFolds, returnCvPredictions) {
        list(folds = is.null(cvFolds), predictions = returnCvPredictions)
    }
    expect_equal(fitCyclopsModel(d$data(), prior), list(folds = TRUE, predictions = FALSE))
})

test_that("a fitHook that names warnings gets it, and other fitHooks are called without it", {
    d <- foldData()
    prior <- createPrior("laplace", variance = 0.05)
    prior$fitHook <- function(..., warnings) warnings
    expect_false(fitCyclopsModel(d$data(), prior, warnings = FALSE))
    expect_true(fitCyclopsModel(d$data(), prior))
    prior$fitHook <- function(..., cvFolds, returnCvPredictions, warnings) list(folds = cvFolds, warnings = warnings)
    expect_equal(fitCyclopsModel(d$data(), prior, cvFolds = d$folds, returnCvPredictions = TRUE, warnings = FALSE),
                 list(folds = d$folds, warnings = FALSE))

    # as in BrokenAdaptiveRidge 1.0.2: ... goes to a function without the argument
    inner <- function(cyclopsData, prior, control, weights, forceNewObject, returnEstimates, startingCoefficients,
                      fixedCoefficients) "called"
    prior$fitHook <- function(...) inner(...)
    expect_equal(fitCyclopsModel(d$data(), prior, warnings = FALSE), "called")
})

test_that("warnings = FALSE holds for the fits of createNonSeparablePrior()", {
    x <- rep(c(0, 1), each = 20)
    y <- c(rep(c(0, 1), 10), rep(1, 20)) # every row with x = 1 has an event
    fit <- function(...) {
        fitCyclopsModel(createCyclopsData(y ~ x, modelType = "lr"), prior = createNonSeparablePrior(), ...)
    }
    expect_warning(fit(), "Separation")
    expect_no_warning(quiet <- fit(warnings = FALSE))
    expect_true(is.na(coef(quiet)["x"]))
})
