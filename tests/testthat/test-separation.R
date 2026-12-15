library("testthat")
library("survival")

# Separation contract (Newton plan 2.7, D5): with a prior "none" on every free coefficient a separated fit is
# ILLCONDITIONED; otherwise it has the flag of the fit of the other coefficients (SUCCESS once they converge). Either
# way the divergent coefficients are reported at their limit, fit$divergentCoefficients names them and the fit warns.

separatedCox <- function(seed = 1, K = 400) {
    set.seed(seed)
    frame <- data.frame(time = ceiling(rexp(K, 0.1)), y = rbinom(K, 1, 0.6), x1 = rnorm(K),
                        x2 = rbinom(K, 1, 0.3), arm = rbinom(K, 1, 0.5))
    frame$y[frame$arm == 1] <- 0 # no events in one arm: the arm's MLE is -Inf
    frame
}

test_that("a separated Cox fit without priors is ILLCONDITIONED with the divergent coefficient at its limit", {
    frame <- separatedCox()
    data <- createCyclopsData(Surv(time, y) ~ x1 + x2 + arm, data = frame, modelType = "cox")
    expect_warning(fit <- fitCyclopsModel(data), "coefficient may be infinite")
    expect_equal(fit$return_flag, "ILLCONDITIONED")
    expect_equal(fit$divergentCoefficients, "arm")
    beta <- coef(fit, ignoreConvergence = TRUE)
    expect_equal(beta[["arm"]], -40)
    expect_true(all(is.finite(beta[c("x1", "x2")])))

    # the other coefficients are those of the limit: the arm's rows never at the risk-set minimum drop out
    limit <- coxph(Surv(time, y) ~ x1 + x2, data = frame[frame$arm == 0, ], ties = "breslow")
    expect_equal(unname(beta[c("x1", "x2")]), unname(coef(limit)), tolerance = 1e-5)
    expect_equal(fit$log_likelihood, limit$loglik[2], tolerance = 1e-8)

    ci <- confint(fit, parm = c("x1", "arm"))
    expect_true(all(is.na(ci["arm", 2:3])))
    expect_true(all(is.finite(ci["x1", 2:3])))
    expect_true(ci["x1", 2] < beta[["x1"]] && beta[["x1"]] < ci["x1", 3])

    # the divergent coefficient's profile: fixed values are ordinary refits
    profile <- getCyclopsProfileLogLikelihood(fit, parm = "arm", x = c(-6, -3, 0))
    expect_true(all(is.finite(profile$value)))
    expect_true(all(diff(profile$value) < 0))
})

test_that("with a proper prior elsewhere, the fit is SUCCESS and the divergent coefficient sits at its limit", {
    frame <- separatedCox(2)
    data <- createCyclopsData(Surv(time, y) ~ x1 + x2 + arm, data = frame, modelType = "cox")
    prior <- createPrior("normal", variance = 1, exclude = "arm")
    expect_warning(fit <- fitCyclopsModel(data, prior = prior), "coefficient may be infinite")
    expect_equal(fit$return_flag, "SUCCESS")
    expect_equal(fit$divergentCoefficients, "arm")
    beta <- coef(fit)
    expect_equal(beta[["arm"]], -40)
    expect_true(all(is.finite(beta)))
})

separatedSccs <- function(inside) {
    # 30 people, each with a baseline (170 days), an exposure (covariate 10, 100 days) and a short window (covariate
    # 30, 30 days); one more person, the only one exposed to covariate 20, has their event inside that exposure (its
    # MLE is +Inf) or outside it (-Inf). Covariate 20 enters only that person's likelihood
    outcomes <- rbind(
        data.frame(stratumId = rep(1:30, each = 3), rowId = 1:90, time = rep(c(170, 100, 30), 30),
                   y = c(sapply(1:30, function(i) if (i <= 12) c(0, 1, 0) else if (i <= 15) c(0, 0, 1) else c(1, 0, 0)))),
        data.frame(stratumId = 31, rowId = 91:92, time = c(200, 100), y = if (inside) c(0, 1) else c(1, 0)))
    covariates <- rbind(
        data.frame(stratumId = rep(1:30, each = 2), rowId = c(rbind(seq(2, 89, 3), seq(3, 90, 3))),
                   covariateId = rep(c(10, 30), 30), covariateValue = 1),
        data.frame(stratumId = 31, rowId = 92, covariateId = 20, covariateValue = 1))
    convertToCyclopsData(outcomes, covariates, modelType = "cpr", addIntercept = FALSE, quiet = TRUE)
}

test_that("a divergent coefficient of a SUCCESS fit has no confidence bound towards its limit", {
    # covariate 20's profile is that one person's log likelihood, b - log(2 + exp(b)) with the event inside and
    # -log(1 + exp(b) / 2) outside: it rises all the way to its limit, and the other bound is where it is q below it
    q <- qchisq(0.95, df = 1) / 2
    prior <- createPrior("laplace", variance = 1, exclude = c(10, 20))
    for (inside in c(TRUE, FALSE)) {
        expect_warning(fit <- fitCyclopsModel(separatedSccs(inside), prior = prior,
                                              control = createControl(noiseLevel = "quiet")), "coefficient may be infinite")
        expect_equal(fit$return_flag, "SUCCESS")
        expect_equal(fit$divergentCoefficients, "20")
        expect_equal(coef(fit)[["20"]], if (inside) 40 else -40)
        # its zero curvature at the limit no longer sends the fit to the "lange" criterion, under which every later
        # refit ran Newton phases that could not stop
        output <- capture.output(ci <- confint(fit, parm = c(10, 20)))
        expect_false(any(grepl("Newton steps stopped", output)))
        expect_true(all(is.finite(ci["10", 2:3])))
        if (inside) {
            expect_equal(ci["20", 2], log(2 / (exp(q) - 1)), tolerance = 1e-3)
            expect_true(is.na(ci["20", 3]))
        } else {
            expect_true(is.na(ci["20", 2]))
            expect_equal(ci["20", 3], log(2 * (exp(q) - 1)), tolerance = 1e-3)
        }
    }
})

test_that("logistic regression: one-signed columns whose rows all have the same outcome diverge", {
    set.seed(3)
    frame <- data.frame(y = rbinom(300, 1, 0.4), x1 = rnorm(300), rare = 0)
    frame$rare[sample(which(frame$y == 1), 5)] <- 1 # every row with rare = 1 is an event: +Inf
    data <- createCyclopsData(y ~ x1 + rare, data = frame, modelType = "lr")
    expect_warning(fit <- fitCyclopsModel(data), "coefficient may be infinite")
    expect_equal(fit$return_flag, "ILLCONDITIONED")
    expect_equal(fit$divergentCoefficients, "rare")
    expect_true(all(is.finite(coef(fit, ignoreConvergence = TRUE)[c("(Intercept)", "x1")])))

    frame$rare[which(frame$y == 0)[1]] <- 1 # one non-event: no longer separated
    data <- createCyclopsData(y ~ x1 + rare, data = frame, modelType = "lr")
    fit <- fitCyclopsModel(data)
    expect_null(fit$divergentCoefficients)
    expect_equal(fit$return_flag, "SUCCESS")
})

test_that("cross-validation with a prior on no free coefficient scores separated folds at the limit", {
    # A prior can cover none of the covariates in the data (SelfControlledCaseSeries regularizes covariates that may
    # have none). Every variance then gives the same fold fits, and separated ones were ILLCONDITIONED, so the search
    # stopped: "Cross-validation failed: no fold fit converged"
    # 30 people with a baseline (170 days), an exposure (covariate 10, 100 days) and a window (covariate 30, 30 days);
    # covariate 40 marks the window of the 27 people whose event is elsewhere, so it diverges in every fold
    outcomes <- data.frame(stratumId = rep(1:30, each = 3), rowId = 1:90, time = rep(c(170, 100, 30), 30),
                           y = c(sapply(1:30, function(i) {
                               if (i <= 12) c(0, 1, 0) else if (i <= 15) c(0, 0, 1) else c(1, 0, 0)
                           })))
    window <- seq(3, 90, 3)
    covariates <- rbind(data.frame(stratumId = rep(1:30, each = 2), rowId = c(rbind(seq(2, 89, 3), window)),
                                   covariateId = rep(c(10, 30), 30), covariateValue = 1),
                        data.frame(stratumId = (1:30)[-(13:15)], rowId = window[-(13:15)], covariateId = 40,
                                   covariateValue = 1))
    data <- convertToCyclopsData(outcomes, covariates, modelType = "cpr", addIntercept = FALSE, quiet = TRUE)
    expect_warning(none <- fitCyclopsModel(data), "coefficient may be infinite")
    expect_equal(none$divergentCoefficients, "40")

    prior <- createPrior("laplace", useCrossValidation = TRUE, exclude = c(10, 30, 40))
    for (setting in list(list(cvType = "auto", threads = 1), list(cvType = "auto", threads = 2),
                         list(cvType = "grid", threads = 1))) {
        control <- createControl(cvType = setting$cvType, threads = setting$threads, seed = 1, fold = 5, minCVData = 1,
                                 selectorType = "byPid")
        expect_warning(fit <- fitCyclopsModel(data, prior = prior, control = control), "coefficient may be infinite")
        expect_equal(fit$return_flag, "ILLCONDITIONED") # as without cross-validation
        expect_equal(fit$divergentCoefficients, "40")
        expect_equal(fit$cv_failed_folds, 0)
        expect_equal(coef(fit, ignoreConvergence = TRUE), coef(none, ignoreConvergence = TRUE), tolerance = 1e-6)
    }

    # with a covariate under the prior the fit is SUCCESS, as before
    prior <- createPrior("laplace", useCrossValidation = TRUE, exclude = c(30, 40))
    control <- createControl(seed = 1, fold = 5, minCVData = 1, selectorType = "byPid")
    expect_warning(fit <- fitCyclopsModel(data, prior = prior, control = control), "coefficient may be infinite")
    expect_equal(fit$return_flag, "SUCCESS")
    expect_equal(fit$divergentCoefficients, "40")
})

test_that("the refits for out-of-fold predictions keep the separation rule of their prior", {
    # The search scores separated folds at the limit (see the test above); the refits that give out-of-fold
    # predictions are fits of the prior, as without cross-validation, so a separated fold's predictions are NA
    set.seed(7)
    frame <- data.frame(x1 = rnorm(200), x2 = rbinom(200, 1, 0.2))
    frame$y <- rbinom(200, 1, plogis(0.3 + 0.5 * frame$x1))
    frame$y[frame$x2 == 1] <- 0 # x2 diverges in every fold
    folds <- rep(1:5, length.out = 200)
    control <- createControl(seed = 1, fold = 5, minCVData = 1)
    fit <- function(prior) {
        suppressWarnings(fitCyclopsModel(createCyclopsData(y ~ x1 + x2, data = frame, modelType = "lr"), prior = prior,
                                         control = control, cvFolds = folds, returnCvPredictions = TRUE))
    }
    cv <- fit(createPrior("laplace", useCrossValidation = TRUE, exclude = c("x1", "x2")))
    fixed <- fit(createPrior("laplace", variance = cv$variance[1], exclude = c("x1", "x2")))
    expect_equal(cv$return_flag, "ILLCONDITIONED")
    expect_equal(cv$divergentCoefficients, "x2")
    expect_equal(coef(cv, ignoreConvergence = TRUE), coef(fixed, ignoreConvergence = TRUE))
    expect_true(all(is.na(cv$cvPredictions$prediction)))
    expect_equal(cv$cvPredictions, fixed$cvPredictions)
})

test_that("a separated fit with a prior has the flag of the fit of the other coefficients", {
    # D5 made such a fit SUCCESS unless the fit of the other coefficients was ILLCONDITIONED, so one stopped by
    # maxIterations read as converged. Here its flag is that of the limiting model, without the rows that x2 takes to
    # probability 0
    set.seed(7)
    frame <- data.frame(x1 = rnorm(200), x2 = rbinom(200, 1, 0.2))
    frame$y <- rbinom(200, 1, plogis(0.3 + 0.5 * frame$x1))
    frame$y[frame$x2 == 1] <- 0 # x2 diverges
    for (setting in list(list(control = createControl(maxIterations = 1), flag = "MAX_ITERATIONS"),
                         list(control = createControl(algorithm = "ccd", convergenceType = "lange", maxIterations = 1),
                              flag = "MAX_ITERATIONS"),
                         list(control = createControl(), flag = "SUCCESS"))) {
        fit <- fitCyclopsModel(createCyclopsData(y ~ x1 + x2, data = frame, modelType = "lr"),
                               prior = createPrior("laplace", variance = 1, exclude = "x2"), control = setting$control,
                               warnings = FALSE)
        limit <- fitCyclopsModel(createCyclopsData(y ~ x1, data = frame[frame$x2 == 0, ], modelType = "lr"),
                                 prior = createPrior("laplace", variance = 1), control = setting$control, warnings = FALSE)
        expect_equal(fit$divergentCoefficients, "x2")
        expect_equal(fit$return_flag, setting$flag)
        expect_equal(limit$return_flag, setting$flag)
    }
})

test_that("a separated fit with a prior is not SUCCESS short of the optimum of its other coefficients", {
    # cpr: covariate 1 diverges (no events off it), covariate 2 (Laplace) is non-zero only on rows without events, and
    # covariate 3 only in strata without events, so its gradient is 0 and it never moves
    n <- 50
    outcomes <- data.frame(stratumId = rep(1:(n + 10), each = 3), rowId = 1:(3 * n + 30),
                           time = rep(c(100, 50, 50), n + 10), y = c(rbind(0, rep(c(1, 2), length.out = n), 0), rep(0, 30)))
    covariates <- rbind(data.frame(stratumId = rep(1:n, each = 2), rowId = c(rbind(seq(2, 3 * n, 3), seq(3, 3 * n, 3))),
                                   covariateId = 1, covariateValue = 1),
                        data.frame(stratumId = 1:n, rowId = seq(3, 3 * n, 3), covariateId = 2, covariateValue = 1),
                        data.frame(stratumId = n + 1:10, rowId = 3 * n + seq(1, 30, 3), covariateId = 3, covariateValue = 1))
    fit <- function(variance, ...) {
        data <- convertToCyclopsData(outcomes, covariates, modelType = "cpr", addIntercept = FALSE, quiet = TRUE)
        suppressWarnings(fitCyclopsModel(data, prior = createPrior("laplace", variance = variance, exclude = c(1, 3)),
                                         control = createControl(algorithm = "ccd", ...)))
    }
    optimum <- fit(1, convergenceType = "lange", tolerance = 1e-10)
    expect_equal(optimum$return_flag, "SUCCESS")
    expect_equal(optimum$divergentCoefficients, "1")

    # covariate 2's moves leave the "gradient" objective, sum(y * x beta), unchanged: the first cycle's check stopped
    # the fit there, one step from the optimum, and POOR_BLR_STEP was made SUCCESS. It stays POOR_BLR_STEP, so
    # fitCyclopsModel() continues under "lange", as without separation
    gradient <- fit(1, convergenceType = "gradient")
    expect_equal(gradient$return_flag, "SUCCESS")
    expect_equal(coef(gradient)[["2"]], coef(optimum)[["2"]], tolerance = 1e-4)
    # with warnings = FALSE that refit does not warn of the separation either, and with warnings it is the refit that
    # does, once (forceNewObject: a fit on the same object would start where the last one stopped, at the optimum)
    data <- convertToCyclopsData(outcomes, covariates, modelType = "cpr", addIntercept = FALSE, quiet = TRUE)
    expect_no_warning(fitCyclopsModel(data, prior = createPrior("laplace", variance = 1, exclude = c(1, 3)),
                                      control = createControl(algorithm = "ccd", convergenceType = "gradient"),
                                      warnings = FALSE))
    warned <- character(0)
    withCallingHandlers(fitCyclopsModel(data, prior = createPrior("laplace", variance = 1, exclude = c(1, 3)),
                                        control = createControl(algorithm = "ccd", convergenceType = "gradient"),
                                        forceNewObject = TRUE),
                        warning = function(w) {
                            warned <<- c(warned, conditionMessage(w))
                            invokeRestart("muffleWarning")
                        })
    expect_equal(sum(startsWith(warned, "BLR convergence criterion failed")), 1)
    expect_equal(sum(startsWith(warned, "Separation: coefficient may be infinite (1)")), 1)

    # the kkt swindle's first active set (covariate 3) moves nothing: that POOR_BLR_STEP was made SUCCESS with
    # covariate 2 held at 0, short of its optimum. The fit now goes on to covariate 2, or is not SUCCESS
    swindle <- fit(1, convergenceType = "lange", useKKTSwindle = TRUE)
    expect_true(swindle$return_flag != "SUCCESS" ||
                abs(coef(swindle, ignoreConvergence = TRUE)[["2"]] - coef(optimum)[["2"]]) < 1e-4)

    # a prior that holds covariate 2 at 0: with covariate 1 pinned at its limit, the first cycle moves nothing because
    # the fit started at its optimum, which the optimality check confirms
    for (control in list(list(convergenceType = "lange"), list(convergenceType = "mittal"))) {
        held <- do.call(fit, c(list(1e-6), control))
        expect_equal(held$return_flag, "SUCCESS")
        expect_equal(coef(held)[["2"]], 0)
    }
    data <- convertToCyclopsData(outcomes, covariates, modelType = "cpr", addIntercept = FALSE, quiet = TRUE)
    held <- suppressWarnings(fitCyclopsModel(data, prior = createPrior("laplace", variance = 1e-6, exclude = c(1, 3)),
                                             control = createControl(algorithm = "mm", convergenceType = "lange")))
    expect_equal(held$return_flag, "SUCCESS")
})

test_that("a separated fit whose first cycle moves nothing is converged only at the optimum of the other coefficients", {
    # cpr: covariate 1 diverges and is pinned at its limit; covariate 3 is non-zero only in strata without events, so
    # only its prior moves it, and the log likelihood (the "mittal" objective) does not see those moves
    n <- 50
    outcomes <- data.frame(stratumId = rep(1:(n + 10), each = 3), rowId = 1:(3 * n + 30),
                           time = rep(c(100, 50, 50), n + 10), y = c(rbind(0, rep(c(1, 2), length.out = n), 0), rep(0, 30)))
    covariates <- rbind(data.frame(stratumId = rep(1:n, each = 2), rowId = c(rbind(seq(2, 3 * n, 3), seq(3, 3 * n, 3))),
                                   covariateId = 1, covariateValue = 1),
                        data.frame(stratumId = n + 1:10, rowId = 3 * n + seq(1, 30, 3), covariateId = 3, covariateValue = 1))
    prior <- createPrior("normal", variance = 1, exclude = 1)
    data <- function() convertToCyclopsData(outcomes, covariates, modelType = "cpr", addIntercept = FALSE, quiet = TRUE)

    # from covariate 3 at 10, the first cycle moves it by its step bound only (to 8; its optimum is 0)
    moved <- fitCyclopsModel(data(), prior = prior, startingCoefficients = c(0, 10), warnings = FALSE,
                             control = createControl(algorithm = "ccd", convergenceType = "mittal"))
    expect_equal(moved$divergentCoefficients, "1")
    expect_true(moved$return_flag != "SUCCESS" || abs(coef(moved, ignoreConvergence = TRUE)[["3"]]) < 1e-4)

    # from covariate 3 at 0, its optimum, nothing moves: converged under "gradient" without a refit under "lange", and
    # with the kkt swindle asked for (which the normal prior does not support)
    expect_silent(held <- fitCyclopsModel(data(), prior = prior, warnings = FALSE,
                                          control = createControl(algorithm = "ccd", convergenceType = "gradient")))
    expect_equal(held$return_flag, "SUCCESS")
    swindle <- fitCyclopsModel(data(), prior = prior, warnings = FALSE,
                               control = createControl(algorithm = "ccd", convergenceType = "lange", useKKTSwindle = TRUE))
    expect_equal(swindle$return_flag, "SUCCESS")
    expect_equal(coef(swindle)[["3"]], 0)
})

test_that("the optimality check of a first cycle that moves nothing counts a negative curvature as 0", {
    # covariate 4 is constant within each stratum it is in, so it carries no information: its curvature is 0, but
    # computed at 0.7 or 0.1 it rounds below 0, and the check failed a fit at its optimum (POOR_BLR_STEP) by the sign
    # of that rounding. Covariate 1 diverges and the Laplace prior holds the others at 0, so the first cycle moves
    # nothing
    n <- 50
    outcomes <- data.frame(stratumId = rep(1:(n + 10), each = 3), rowId = 1:(3 * n + 30),
                           time = rep(c(100, 50, 50), n + 10),
                           y = c(rbind(0, rep(c(1, 2), length.out = n), 0), rep(0, 30)))
    fit <- function(value, separated, ...) {
        covariates <- rbind(data.frame(stratumId = 1:n, rowId = seq(3, 3 * n, 3), covariateId = 2, covariateValue = 1),
                            data.frame(stratumId = rep(1:20, each = 3), rowId = 1:60, covariateId = 4,
                                       covariateValue = value))
        if (separated) {
            covariates <- rbind(covariates, data.frame(stratumId = rep(1:n, each = 2),
                                                       rowId = c(rbind(seq(2, 3 * n, 3), seq(3, 3 * n, 3))),
                                                       covariateId = 1, covariateValue = 1))
        }
        covariates <- covariates[order(covariates$rowId, covariates$covariateId), ]
        data <- convertToCyclopsData(outcomes, covariates, modelType = "cpr", addIntercept = FALSE, quiet = TRUE)
        suppressWarnings(fitCyclopsModel(data, prior = createPrior("laplace", variance = 1e-6, ...),
                                         control = createControl(algorithm = "ccd", convergenceType = "lange")))
    }
    for (value in c(0.7, 0.1, 1)) {
        separated <- fit(value, separated = TRUE, exclude = 1)
        expect_equal(separated$divergentCoefficients, "1")
        expect_equal(separated$return_flag, "SUCCESS")
        expect_equal(unname(coef(separated)[c("2", "4")]), c(0, 0))
        # the same check exempts a fit at its lower bounds, without separation
        bounded <- fit(value, separated = FALSE, lowerBound = 0)
        expect_equal(bounded$return_flag, "SUCCESS")
    }
})
