library("testthat")
library("survival")

suppressWarnings(withr::local_rng_version("3.5.0"))

test_that("Check evaluate profile likelihood with two variables", {
    test <- read.table(header=T, sep = ",", text = "
start, length, event, x1, x2
0, 4,  1,0,0
0, 3.5,1,2,0
0, 3,  0,0,1
0, 2.5,1,0,1
0, 2,  1,1,1
0, 1.5,0,1,0
0, 1,  1,1,0
")
    data <- createCyclopsData(Surv(length, event) ~ x1 + x2, data = test,
                              modelType = "cox")
    fit <- fitCyclopsModel(data)

    x <- seq(from = 0.8, to = 0.9, length = 100)
    out <- getCyclopsProfileLogLikelihood(fit, "x1", x)

    argMax <- out$point[which(out$value == max(out$value))]
    expect_equivalent(coef(fit)["x1"], argMax, tolerance = 0.01)
})

test_that("Check evaluate profile likelihood with multiple threads", {
    test <- read.table(header=T, sep = ",", text = "
start, length, event, x1, x2
0, 4,  1,0,0
0, 3.5,1,2,0
0, 3,  0,0,1
0, 2.5,1,0,1
0, 2,  1,1,1
0, 1.5,0,1,0
0, 1,  1,1,0
")
    data <- createCyclopsData(Surv(length, event) ~ x1 + x2, data = test,
                              modelType = "cox")
    fit <- fitCyclopsModel(data, control = createControl(threads = 2))

    x <- seq(from = 0.8, to = 0.9, length = 100)
    out <- getCyclopsProfileLogLikelihood(fit, "x1", x)

    argMax <- out$point[which(out$value == max(out$value))]
    expect_equivalent(coef(fit)["x1"], argMax, tolerance = 0.01)
})

test_that("Check evaluate profile likelihood with one variable; cold-start", {
    test <- read.table(header=T, sep = ",", text = "
start, length, event, x1, x2
0, 4,  1,0,0
0, 3.5,1,2,0
0, 3,  0,0,1
0, 2.5,1,0,1
0, 2,  1,1,1
0, 1.5,0,1,0
0, 1,  1,1,0
")
    data <- createCyclopsData(Surv(length, event) ~ x1, data = test,
                              modelType = "cox")
    fit <- fitCyclopsModel(data, fixedCoefficients = c(TRUE))

    x <- seq(from = 0.3, to = 0.4, length = 100)
    out <- getCyclopsProfileLogLikelihood(fit, "x1", x)
    argMax <- out$point[which(out$value == max(out$value))]

    gold <- fitCyclopsModel(data, forceNewObject = TRUE)
    expect_equivalent(coef(gold)["x1"], argMax, tolerance = 0.01)
    expect_equivalent(coef(fit)["x1"], 0)
})

test_that("Check adapative profiling likelihood", {
    test <- read.table(header=T, sep = ",", text = "
start, length, event, x1, x2
0, 4,  1,0,0
0, 3.5,1,2,0
0, 3,  0,0,1
0, 2.5,1,0,1
0, 2,  1,1,1
0, 1.5,0,1,0
0, 1,  1,1,0
")
    data <- createCyclopsData(Surv(length, event) ~ x1 + x2, data = test,
                              modelType = "cox")
    fit <- fitCyclopsModel(data)

    expect_error(getCyclopsProfileLogLikelihood(fit, "x1"))
    expect_error(getCyclopsProfileLogLikelihood(fit, "x1", x = c(0,1), bounds = c(0.8, 0.9)))
    expect_error(getCyclopsProfileLogLikelihood(fit, "x1", bounds = c(0.8, 0.8)))

    out <- getCyclopsProfileLogLikelihood(fit, "x1", bounds = c(0, 2), initialGridSize = 10)
    expect_gt(nrow(out), 10)

    argMax <- out$point[which(out$value == max(out$value))]
    expect_equal(coef(fit)["x1"], argMax)
})

test_that("Check adapative profiling likelihood with derivative information", {
    test <- read.table(header=T, sep = ",", text = "
start, length, event, x1, x2
0, 4,  1,0,0
0, 3.5,1,2,0
0, 3,  0,0,1
0, 2.5,1,0,1
0, 2,  1,1,1
0, 1.5,0,1,0
0, 1,  1,1,0
")
    data <- createCyclopsData(Surv(length, event) ~ x1 + x2, data = test,
                              modelType = "cox")
    fit <- fitCyclopsModel(data)

    out <- getCyclopsProfileLogLikelihood(fit, "x1", bounds = c(0, 2), initialGridSize = 10,
                                          returnDerivatives = TRUE)

    pt <- which(out$value == max(out$value))
    argMax <- out[pt, ]
    expect_equal(0.0, argMax$derivative, tolerance = 1E-4)
    increasing <- out[pt - 1, ]
    expect_gt(increasing$derivative, 0.0)
})

test_that("Check adapative profiling likelihood, other covariate is perfect predictor", {
	skip("Needs debugging") # DEVELOP
    test <- read.table(header=T, sep = ",", text = "
start, length, event, x1, x2
0, 4,  1,0,1
0, 4,1,2,1
0, 4,  0,0,0
0, 4,1,0,1
0, 4,  1,1,1
0, 4,0,1,0
0, 4,  1,1,1
")
    data <- createCyclopsData(event ~ x1 + x2, data = test,
                              modelType = "cpr")

    # Recreating combination of circumstances that lead to infinite log likelihood
    # Note: infinite variance would have been selected by cross-validation if we had enough data:
    fit <- fitCyclopsModel(data,
                           prior = createPrior("laplace", variance = Inf, exclude = "x1"))
    expect_warning(getCyclopsProfileLogLikelihood(fit, "x1", bounds = c(0, 2), initialGridSize = 10),
                   "Failing to compute likelihood at entire initial grid")

    # This just produces NaN likelihood:
    fit <- fitCyclopsModel(data)
    expect_warning(getCyclopsProfileLogLikelihood(fit, "x1", bounds = c(0, 2), initialGridSize = 10),
                   "Failing to compute likelihood at entire initial grid")
})

test_that("Check adaptive profiling from a NaN log likelihood warns instead of failing", {
    outcomes <- data.frame(rowId = 1:8, stratumId = rep(1:4, each = 2), y = c(1, 0, 0, 1, 1, 1, 0, 2),
                           time = c(2, 3, 1, 4, 2, 2, 3, 1))
    covariates <- data.frame(rowId = c(1, 3, 5, 6, 8, 2, 4, 7), stratumId = c(1, 2, 3, 3, 4, 1, 2, 4),
                             covariateId = c(1, 1, 1, 1, 1, 2, 2, 2), covariateValue = c(1, 1, 1, 2, 1, 1, 2, 1))
    data <- convertToCyclopsData(outcomes, covariates, modelType = "cpr", addIntercept = FALSE, quiet = TRUE)
    # With every coefficient fixed, a NaN log likelihood is ILLCONDITIONED under every algorithm
    for (algorithm in c("auto", "ccd")) {
        fit <- fitCyclopsModel(data, startingCoefficients = c(NaN, NaN), fixedCoefficients = c(TRUE, TRUE),
                               control = createControl(algorithm = algorithm))
        expect_equal(fit$return_flag, "ILLCONDITIONED", info = algorithm)
    }
    # getCyclopsProfileLogLikelihood() refits a NaN state with every coefficient fixed under the default control
    # ("auto"); a SUCCESS there sent the NaN estimate to the bounds check and stopped with an error
    expect_warning(profile <- getCyclopsProfileLogLikelihood(fit, parm = 1, bounds = c(-2.3, 2.3)),
                   "Failing to compute likelihood at entire initial grid")
    expect_null(profile)
})

test_that("Check that profiling refits a NaN log likelihood under the fit's prior and control", {
    outcomes <- data.frame(rowId = 1:8, stratumId = rep(1:4, each = 2), y = c(1, 0, 0, 1, 1, 1, 0, 2),
                           time = c(2, 3, 1, 4, 2, 2, 3, 1))
    covariates <- data.frame(rowId = c(1, 3, 5, 6, 8, 2, 4, 7), stratumId = c(1, 2, 3, 3, 4, 1, 2, 4),
                             covariateId = c(1, 1, 1, 1, 1, 2, 2, 2), covariateValue = c(1, 1, 1, 2, 1, 1, 2, 1))
    data <- convertToCyclopsData(outcomes, covariates, modelType = "cpr", addIntercept = FALSE, quiet = TRUE)
    fit <- fitCyclopsModel(data, prior = createPrior("normal", variance = 2),
                           control = createControl(algorithm = "ccd", convergenceType = "lange"),
                           startingCoefficients = c(NaN, NaN), fixedCoefficients = c(TRUE, TRUE))
    expect_warning(getCyclopsProfileLogLikelihood(fit, parm = 1, bounds = c(-2.3, 2.3)),
                   "Failing to compute likelihood at entire initial grid")
    # The refit leaves the interface, which the fit shares, under the fit's prior and criterion; it was left
    # unregularized, under the default criterion
    expect_true(.cyclopsGetIsRegularized(fit$interface, 0))
    expect_equal(.cyclopsGetConvergenceType(fit$interface), 1) # LANGE
})

test_that("Check that profiling refits a NaN log likelihood with the fit's weights", {
    dat <- data.frame(y = c(1, 0, 0, 1, 1, 1, 0, 2), stratum = c(3, 1, 4, 2, 1, 3, 2, 4),
                      x1 = c(1, 0, 1, 0, 1, 2, 2, 1), x2 = c(0, 1, 0, 2, 0, 0, 1, 1))
    data <- createCyclopsData(y ~ x1 + x2 + strata(stratum), data = dat, modelType = "cpr")
    weights <- c(1, 2, 1, 1, 0.5, 1, 1, 3) # in the rows' given order; the data sorts them by stratum
    fit <- fitCyclopsModel(data, weights = weights, startingCoefficients = c(NaN, NaN),
                           fixedCoefficients = c(TRUE, TRUE))
    expect_equal(.cyclopsGetWeights(fit$interface), weights[data$sortOrder])
    expect_warning(getCyclopsProfileLogLikelihood(fit, parm = "x1", bounds = c(-2.3, 2.3)),
                   "Failing to compute likelihood at entire initial grid")
    # The refit keeps the fit's weights, in the data's order; it released them
    expect_equal(.cyclopsGetWeights(fit$interface), weights[data$sortOrder])

    # Weights the data carries are used again as they are, without "Using weights passed to fitCyclopsModel()"
    data <- createCyclopsData(y ~ x1 + x2 + strata(stratum), data = dat, weights = weights, modelType = "cpr")
    fit <- fitCyclopsModel(data, startingCoefficients = c(NaN, NaN), fixedCoefficients = c(TRUE, TRUE))
    warnings <- capture_warnings(getCyclopsProfileLogLikelihood(fit, parm = "x1", bounds = c(-2.3, 2.3)))
    expect_length(warnings, 1)
    expect_match(warnings, "Failing to compute likelihood at entire initial grid")
    expect_equal(.cyclopsGetWeights(fit$interface), weights[data$sortOrder])
})

test_that("Check adaptive profiling refines only within maxDrop of the maximum", {
    set.seed(123)
    sim <- simulateCyclopsData(nstrata = 200, nrows = 2000, ncovars = 2, effectSizeSd = 0.5,
                               zeroEffectSizeProp = 0, model = "poisson")
    data <- convertToCyclopsData(sim$outcomes, sim$covariates, modelType = "cpr",
                                 addIntercept = FALSE, quiet = TRUE)
    fit <- fitCyclopsModel(data)

    expect_error(getCyclopsProfileLogLikelihood(fit, "1", bounds = c(-3, 3), maxDrop = 0),
                 "maxDrop")

    full <- getCyclopsProfileLogLikelihood(fit, "1", bounds = c(-3, 3), tolerance = 0.1)
    drop <- getCyclopsProfileLogLikelihood(fit, "1", bounds = c(-3, 3), tolerance = 0.1,
                                           maxDrop = 5)

    expect_lt(nrow(drop), nrow(full))
    expect_equal(range(drop$point), c(-3, 3))
    expect_equal(max(drop$value), max(full$value))

    # Within maxDrop of the maximum, interpolating the profile is as accurate as without maxDrop
    near <- full$value >= max(full$value) - 5
    interpolated <- approx(drop$point, drop$value, xout = full$point[near])$y
    expect_lt(max(abs(interpolated - full$value[near])), 0.1)
})

test_that("Check profile likelihood does not depend on the number of threads", {
    set.seed(123)
    sim <- simulateCyclopsData(nstrata = 200, nrows = 2000, ncovars = 4, effectSizeSd = 0.5,
                               zeroEffectSizeProp = 0, model = "poisson")
    data <- convertToCyclopsData(sim$outcomes, sim$covariates, modelType = "cpr",
                                 addIntercept = FALSE, quiet = TRUE)
    x <- seq(-1, 1, length.out = 9)
    profiles <- lapply(c(1, 2), function(threads) {
        # Fixed coefficients stay fixed in every thread
        fit <- fitCyclopsModel(data, fixedCoefficients = c(FALSE, TRUE, FALSE, FALSE),
                               control = createControl(threads = threads), forceNewObject = TRUE)
        list(adaptive = getCyclopsProfileLogLikelihood(fit, "1", bounds = c(-3, 3), tolerance = 0.1),
             grid = getCyclopsProfileLogLikelihood(fit, "3", x = x),
             single = sapply(x, function(v) getCyclopsProfileLogLikelihood(fit, "3", x = v)$value))
    })
    expect_identical(profiles[[1]], profiles[[2]])

    # Warm starts reach the same profile as fits that each start from the estimate
    expect_equal(profiles[[1]]$grid$value, profiles[[1]]$single)
})

test_that("Check confint agrees with the bracketing search of Cyclops 3.8.0", {
    # Bounds from Cyclops 3.8.0, which bracketed each root and refined it with Brent's method (tolerance 1E-3)
    set.seed(123)
    sim <- simulateCyclopsData(nstrata = 200, nrows = 2000, ncovars = 4, effectSizeSd = 0.5,
                               zeroEffectSizeProp = 0, model = "poisson")
    data <- convertToCyclopsData(sim$outcomes, sim$covariates, modelType = "cpr",
                                 addIntercept = FALSE, quiet = TRUE)
    fit <- fitCyclopsModel(data)
    ci <- confint(fit, parm = 1:4)
    old <- matrix(c(-0.7448019, -0.2439029,
                    -0.4135118,  0.0674634,
                     0.7202323,  1.0491097,
                    -0.1687195,  0.2002380), ncol = 2, byrow = TRUE)
    expect_lt(max(abs(ci[, 2:3] - old)), 1E-3)

    # The profile log likelihood at each bound is threshold below the maximum
    threshold <- qchisq(0.95, df = 1) / 2
    for (parm in 1:4) {
        at <- getCyclopsProfileLogLikelihood(fit, parm, x = ci[parm, 2:3], returnDerivatives = TRUE)
        expect_lt(max(abs((at$value - (fit$log_likelihood - threshold)) / at$derivative)), 1E-4)
    }

    set.seed(123)
    X <- matrix(rnorm(500 * 5), 500)
    y <- rbinom(500, 1, plogis(-0.5 + X %*% c(0.8, -0.5, 0.3, 0, 0)))
    data <- createCyclopsData(y ~ X, modelType = "lr")
    fit <- fitCyclopsModel(data, prior = createPrior("laplace", variance = 0.1,
                                                     exclude = c("(Intercept)", "X1", "X2")))
    ci <- confint(fit, parm = c("X1", "X2"))
    old <- matrix(c( 0.5535003,  0.9996095,
                    -0.7544582, -0.3448097), ncol = 2, byrow = TRUE)
    expect_lt(max(abs(ci[, 2:3] - old)), 1E-3)

    test <- read.table(header=T, sep = ",", text = "
start, length, event, x1, x2
0, 4,  1,0,0
0, 3.5,1,2,0
0, 3,  0,0,1
0, 2.5,1,0,1
0, 2,  1,1,1
0, 1.5,0,1,0
0, 1,  1,1,0
")
    data <- createCyclopsData(Surv(length, event) ~ x1 + x2, data = test, modelType = "cox")
    fit <- fitCyclopsModel(data)
    ci <- confint(fit, parm = c("x1", "x2"))
    old <- matrix(c(-0.6109136, 2.9002279,
                    -1.3035896, 5.4649129), ncol = 2, byrow = TRUE)
    expect_lt(max(abs(ci[, 2:3] - old)), 1E-3)
})

test_that("Check confint does not depend on the number of threads", {
    set.seed(123)
    sim <- simulateCyclopsData(nstrata = 200, nrows = 2000, ncovars = 4, effectSizeSd = 0.5,
                               zeroEffectSizeProp = 0, model = "poisson")
    data <- convertToCyclopsData(sim$outcomes, sim$covariates, modelType = "cpr",
                                 addIntercept = FALSE, quiet = TRUE)
    cis <- lapply(c(1, 2), function(threads) {
        # Fixed coefficients stay fixed in every thread
        fit <- fitCyclopsModel(data, fixedCoefficients = c(FALSE, TRUE, FALSE, FALSE),
                               control = createControl(threads = threads), forceNewObject = TRUE)
        confint(fit, parm = c(1, 3, 4))
    })
    expect_identical(cis[[1]], cis[[2]])
})

test_that("Check confint refits a nearly flat fit under \"lange\" for that call only", {
    set.seed(4)
    frame <- data.frame(x1 = rnorm(1000), x2 = rnorm(1000) * 1e-3) # x2's curvature, about -2e-4, is flatter than -1e-3
    frame$y <- rbinom(1000, 1, plogis(-0.5 + 0.8 * frame$x1 + 300 * frame$x2))
    data <- createCyclopsData(y ~ x1 + x2, data = frame, modelType = "lr")
    # under "ccd" (a fit under "gap" is not refit: see the next test)
    fit <- fitCyclopsModel(data, control = createControl(algorithm = "ccd"))
    type <- .cyclopsGetConvergenceType(fit$interface)
    ci <- confint(fit, parm = c("x1", "x2"))
    expect_true(all(ci[, 2] < coef(fit)[c("x1", "x2")] & coef(fit)[c("x1", "x2")] < ci[, 3]))
    # the interface, which the fit shares, is again under the fit's criterion; it stayed under "lange"
    expect_equal(.cyclopsGetConvergenceType(fit$interface), type)
})

test_that("Check confint does not refit a nearly flat fit that stopped on the \"gap\" criterion", {
    set.seed(4)
    frame <- data.frame(x1 = rnorm(1000), x2 = rnorm(1000) * 1e-3, x3 = rnorm(1000)) # x2's curvature is about -2e-4
    frame$y <- rbinom(1000, 1, plogis(-0.5 + 0.8 * frame$x1 + 300 * frame$x2 + 0.3 * frame$x3))
    data <- createCyclopsData(y ~ x1 + x2 + x3, data = frame, modelType = "lr")
    # a certified stop, and the estimated stop of a Laplace fit
    priors <- list(none = createPrior("none"),
                   laplace = createPrior("laplace", variance = 0.05, exclude = c("(Intercept)", "x2")))
    for (name in names(priors)) {
        gap <- fitCyclopsModel(data, prior = priors[[name]], control = createControl(noiseLevel = "quiet"))
        expect_equal(gap$return_flag, "SUCCESS", info = name)
        # a refit under "lange" printed the fit's prior, and under Laplace "Newton steps stopped" about 25 times
        output <- capture.output(ci <- confint(gap, parm = "x2"))
        expect_false(any(grepl("Using prior|Newton steps stopped", output)), info = name)
        expect_equal(.cyclopsGetConvergenceType(gap$interface), 6, info = name)
        # as from a "ccd" fit, which is refit, to the tolerance of the profile's search
        ccd <- fitCyclopsModel(data, prior = priors[[name]],
                               control = createControl(algorithm = "ccd", noiseLevel = "quiet"))
        expect_equal(ci[, 2:3], confint(ccd, parm = "x2")[, 2:3], tolerance = 1e-3, info = name)
    }
})
