library("testthat")
library("survival")

context("test-segfaults.R")

test_that("sumByStratum and getNumberOfStrata do not segfault on unstratified convertToCyclopsData", {
    outcomes <- data.frame(rowId = 1:6, y = c(0, 1, 0, 1, 1, 0))
    covariates <- data.frame(
        rowId = c(1, 2, 4, 5, 2, 3, 6),
        covariateId = c(1, 1, 1, 1, 2, 2, 2),
        covariateValue = c(1, 1, 1, 1, 2.5, -1.5, 3.0)
    )
    dataPtr <- convertToCyclopsData(outcomes, covariates, modelType = "lr", quiet = TRUE)

    expect_equal(getNumberOfStrata(dataPtr), 6)

    s1 <- reduce(dataPtr, 1, groupBy = "stratum")
    expect_equal(dim(s1), c(6, 1))
    expect_equal(as.numeric(s1[, 1]), c(1, 1, 0, 1, 1, 0))

    s2 <- reduce(dataPtr, 2, groupBy = "stratum", power = 2)
    expect_equal(as.numeric(s2[, 1]), c(0, 6.25, 2.25, 0, 0, 9.0))

    s0 <- reduce(dataPtr, 2, groupBy = "stratum", power = 0)
    expect_equal(as.numeric(s0[, 1]), c(0, 1, 1, 0, 0, 1))
})

test_that("median and q95 normalization handle empty sparse columns without segfault", {
    outcomes <- data.frame(rowId = 1:5, y = c(1, 2, 1, 3, 2))
    xEmpty <- rep(0, 5)
    xActive <- c(0, 2, -4, 0, 6)

    for (normType in c("median", "q95")) {
        dataPtr <- createCyclopsData(
            y ~ 1,
            sparseFormula = ~ xEmpty + xActive,
            data = data.frame(y = outcomes$y, xEmpty = xEmpty, xActive = xActive),
            modelType = "pr",
            normalize = normType
        )
        expect_true(is.finite(summary(dataPtr)$scale[3]))
    }
})

test_that("cox_raw handles tied event times and zero weights without heap overflow", {
    test <- data.frame(
        length = c(4.0, 3.0, 3.0, 2.0, 2.0, 1.5, 1.0),
        event  = c(1,   1,   1,   1,   1,   0,   1),
        x1     = c(0,   2,   0,   0,   1,   1,   1),
        x2     = c(0,   0,   1,   1,   1,   0,   0)
    )

    ctrl <- createControl(convergenceType = "kkt", tolerance = 1e-10, noiseLevel = "silent")
    rawData <- createCyclopsData(Surv(length, event) ~ x1 + x2, data = test, modelType = "cox_raw")
    rawFit <- fitCyclopsModel(rawData, prior = createPrior("normal", variance = 2.0), control = ctrl)
    expect_equal(rawFit$return_flag, "SUCCESS")

    tiedData <- createCyclopsData(Surv(length, event) ~ x1 + x2, data = test, modelType = "cox")
    tiedFit <- fitCyclopsModel(tiedData, prior = createPrior("normal", variance = 2.0), control = ctrl)
    expect_equal(coef(rawFit), coef(tiedFit), tolerance = 1e-8)

    # Zero-weight rows (as in cross-validation folds)
    w <- c(0, 1, 1, 0, 1, 1, 1)
    weightedFit <- fitCyclopsModel(rawData, prior = createPrior("normal", variance = 2.0), control = ctrl, weights = w)
    expect_equal(weightedFit$return_flag, "SUCCESS")

    # All-zero weights must not read past weights[K]
    zeroFit <- fitCyclopsModel(rawData, prior = createPrior("normal", variance = 2.0), control = ctrl, weights = rep(0, nrow(test)))
    expect_true(is.list(zeroFit))

    # Unstratified convertToCyclopsData with cox_raw (leaves pid empty -> hPidInternal.size() < K)
    outcomes <- data.frame(rowId = seq_len(nrow(test)), y = test$event, time = test$length)
    covariates <- data.frame(
        rowId = c(2, 5, 6, 7, 3, 4, 5),
        covariateId = c(1, 1, 1, 1, 2, 2, 2),
        covariateValue = c(2, 1, 1, 1, 1, 1, 1)
    )
    rawConv <- convertToCyclopsData(
        outcomes, covariates, modelType = "cox_raw", addIntercept = FALSE, quiet = TRUE
    )
    convFit <- fitCyclopsModel(rawConv, prior = createPrior("normal", variance = 2.0), control = ctrl)
    expect_equal(convFit$return_flag, "SUCCESS")
    expect_equal(as.numeric(coef(convFit)), as.numeric(coef(tiedFit)), tolerance = 1e-8)
})

test_that("strata in the data of models with independent rows do not cause a heap overflow", {
    # lr, pr and ls keep a value per row where conditional models keep one per stratum; those vectors had the length of
    # the number of strata, so fits wrote past their end and often crashed R
    set.seed(1)
    n <- 2000
    data <- data.frame(stratum = rep(1:20, each = n / 20), x1 = rbinom(n, 1, 0.4), x2 = rnorm(n))
    eta <- data$x1 - 0.5 * data$x2 - 0.3
    data$lr <- rbinom(n, 1, plogis(eta))
    data$pr <- rpois(n, exp(eta))
    data$ls <- eta + rnorm(n)
    control <- createControl(noiseLevel = "silent")
    for (modelType in c("lr", "pr", "ls")) {
        data$y <- data[[modelType]]
        fit <- fitCyclopsModel(createCyclopsData(y ~ x1 + x2, data = data, modelType = modelType), control = control)
        strata <- fitCyclopsModel(createCyclopsData(y ~ x1 + x2 + strata(stratum), data = data, modelType = modelType),
                                  control = control)
        expect_equal(coef(strata), coef(fit), info = modelType)
        expect_equal(strata$log_likelihood, fit$log_likelihood, info = modelType)
        expect_equal(predict(strata), predict(fit), info = modelType)
    }

    # convertToCyclopsData() drops stratumId for lr and pr, but not for ls
    outcomes <- data.frame(rowId = 1:n, stratumId = data$stratum, y = data$ls)
    covariates <- data.frame(rowId = rep(1:n, 2), stratumId = rep(data$stratum, 2), covariateId = rep(1:2, each = n),
                             covariateValue = c(data$x1, data$x2))
    strata <- fitCyclopsModel(convertToCyclopsData(outcomes, covariates, modelType = "ls", quiet = TRUE),
                              control = control)
    expect_equal(unname(coef(strata)), unname(coef(fit)))
})

test_that("fgr handles all-zero weights without heap overflow", {
    n <- 60
    outcomes <- data.frame(rowId = 1:n, stratumId = rep(1:3, each = n / 3), time = rep((n / 3):1, 3),
                           y = rep(c(1, 0, 2, 1, 0), n / 5), censorWeights = 1)
    covariates <- data.frame(rowId = 1:n, stratumId = outcomes$stratumId, covariateId = 1,
                             covariateValue = sin(1:n))
    dataPtr <- convertToCyclopsData(outcomes, covariates, modelType = "fgr", quiet = TRUE)
    prior <- createPrior("normal", variance = 2.0)
    unweighted <- fitCyclopsModel(dataPtr, prior = prior)

    # All-zero weights must not read past weights[K]
    zeroFit <- fitCyclopsModel(dataPtr, prior = prior, weights = rep(0, n), warnings = FALSE)
    expect_equal(zeroFit$estimation$estimate, 0)
    refit <- fitCyclopsModel(dataPtr, prior = prior, weights = rep(1, n))
    expect_equal(coef(refit), coef(unweighted))

    # nor must folds without rows, which 3 strata in 5 folds by stratum leave
    cvFit <- fitCyclopsModel(dataPtr, prior = createPrior("normal", useCrossValidation = TRUE), warnings = FALSE,
                             control = createControl(selectorType = "byPid", fold = 5, cvRepetitions = 1,
                                                     minCVData = 1, seed = 1, noiseLevel = "silent"))
    expect_true(is.finite(cvFit$variance))
})

test_that("sccs without the time at risk stops instead of reading a null pointer", {
    n <- 20
    data <- data.frame(stratumId = rep(1:5, each = 4), rowId = 1:n, y = rep(c(1, 0, 2, 0, 1), 4),
                       time = rep(c(3, 5, 2, 7), 5), x = cos(1:n))
    covariates <- data.frame(stratumId = data$stratumId, rowId = 1:n, covariateId = 1, covariateValue = data$x)
    message <- "need the time at risk"

    expect_error(createCyclopsData(y ~ x + strata(stratumId), data = data, modelType = "sccs"), message)
    expect_error(createCyclopsData(pid = data$stratumId, y = data$y, dx = Matrix::Matrix(data$x), time = 1:3,
                                   modelType = "sccs"), message)
    outcomes <- data[, c("stratumId", "rowId", "y")]
    expect_error(convertToCyclopsData(outcomes, covariates, modelType = "sccs", addIntercept = FALSE), message)
    andromeda <- Andromeda::andromeda(outcomes = outcomes, covariates = covariates)
    expect_error(convertToCyclopsData(andromeda$outcomes, andromeda$covariates, modelType = "sccs",
                                      addIntercept = FALSE), message)
    Andromeda::close(andromeda)

    gold <- fitCyclopsModel(createCyclopsData(y ~ x + strata(stratumId), time = data$time, data = data,
                                              modelType = "sccs"))

    # Data loaded through SQL can get their time after their outcomes
    sqlData <- createSqlCyclopsData(modelType = "sccs")
    loadNewSqlCyclopsDataY(sqlData, data$stratumId, data$rowId, data$y)
    loadNewSqlCyclopsDataX(sqlData, 1, NULL, data$x, name = "x")
    expect_error(fitCyclopsModel(sqlData), message)
    loadNewSqlCyclopsDataY(sqlData, y = data$y, time = data$time)
    expect_equal(coef(fitCyclopsModel(sqlData)), coef(gold))
})
