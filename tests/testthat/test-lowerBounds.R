library("testthat")
library("survival")

suppressWarnings(withr::local_rng_version("3.5.0"))

# Logistic data whose unconstrained L1 fit has negative coefficients
simulateBounded <- function(n = 500, p = 12, seed = 2) {
    set.seed(seed)
    x <- matrix(rnorm(n * p), n, p)
    x[, 3] <- x[, 2] + 0.2 * rnorm(n)
    beta <- c(1, -1, 0.8, -0.5, 0.5, -1.5, rep(0, p - 6))
    y <- rbinom(n, 1, plogis(0.2 + x %*% beta))
    list(x = x, y = y, n = n, p = p, data = createCyclopsData(y ~ x, modelType = "lr"))
}

boundedFit <- function(sim, prior, ...) {
    fitCyclopsModel(sim$data, prior = prior, forceNewObject = TRUE, warnings = FALSE,
                    control = createControl(noiseLevel = "silent", ...))
}

# The one-sided optimality conditions, from the data: at its bound a coefficient may have a gradient of the penalized
# objective pointing upward; elsewhere the usual conditions
boundedKktResidual <- function(sim, fit, variance, lowerBound, laplaceFraction = 1) {
    beta <- coef(fit)
    eta <- drop(beta[1] + sim$x %*% beta[-1])
    g <- drop(crossprod(sim$x, plogis(eta) - sim$y))
    lambda <- sqrt(2 / variance)
    l1 <- laplaceFraction * lambda
    l2 <- (1 - laplaceFraction) * lambda
    b <- beta[-1]
    lb <- rep_len(lowerBound, length(b))
    right <- g + l2 * b + ifelse(b >= 0, l1, -l1)
    residual <- ifelse(b <= lb, pmax(-right, 0),
                       ifelse(b == 0, pmax(abs(g) - l1, 0), abs(g + l2 * b + l1 * sign(b))))
    c(residual = max(residual) / max(abs(g), l1), intercept = abs(sum(plogis(eta) - sim$y)))
}

test_that("a lower bound of 0 holds the coefficients that would be negative at 0", {
    sim <- simulateBounded()
    variance <- 2 / (sim$n * 0.005)^2
    free <- coef(boundedFit(sim, createPrior("laplace", variance = variance),
                            convergenceType = "gap", tolerance = 1e-10))
    expect_true(sum(free[-1] < 0) >= 3)

    for (algorithm in c("auto", "ccd")) {
        fit <- boundedFit(sim, createPrior("laplace", variance = variance, lowerBound = 0),
                          algorithm = algorithm, convergenceType = "gap", tolerance = 1e-10)
        expect_equal(fit$return_flag, "SUCCESS")
        expect_equal(fit$convergence$certificate, "dual")
        beta <- coef(fit)
        expect_true(all(beta[-1] >= 0))
        expect_true(all(beta[-1][free[-1] < 0] == 0))
        kkt <- boundedKktResidual(sim, fit, variance, 0)
        expect_lt(kkt[["residual"]], 1e-6)
        expect_lt(kkt[["intercept"]], 1e-6)
    }
})

test_that("lower bounds agree across the coordinate-descent paths and thread counts", {
    sim <- simulateBounded(seed = 5)
    variance <- 2 / (sim$n * 0.004)^2
    prior <- createPrior("laplace", variance = variance, lowerBound = 0)
    reference <- coef(boundedFit(sim, prior, algorithm = "ccd", convergenceType = "kkt", tolerance = 1e-10))
    expect_equal(coef(boundedFit(sim, prior, convergenceType = "gap", tolerance = 1e-10)), reference, tolerance = 1e-7)
    expect_equal(coef(boundedFit(sim, prior, fitter = "super", convergenceType = "kkt", tolerance = 1e-10)),
                 reference, tolerance = 1e-7)
    expect_equal(coef(boundedFit(sim, prior, algorithm = "ccd", convergenceType = "gradient", tolerance = 1e-12)),
                 reference, tolerance = 1e-7)
    expect_equal(coef(boundedFit(sim, prior, algorithm = "mm", convergenceType = "lange", tolerance = 1e-13,
                                 maxIterations = 100000)),
                 reference, tolerance = 1e-5)
    expect_equal(coef(boundedFit(sim, prior, algorithm = "ccd", convergenceType = "kkt", tolerance = 1e-10, threads = 3)),
                 reference, tolerance = 1e-10)
})

test_that("negative and per-coefficient lower bounds, elastic net and normal priors", {
    sim <- simulateBounded(p = 10, seed = 7)
    variance <- 2 / (sim$n * 0.005)^2
    lowerBound <- c(-Inf, 0, -0.3, 0, -0.2, 0, -Inf, -0.1, -0.1, -0.1, -0.1) # one per covariate, the intercept first
    fit <- boundedFit(sim, createPrior("laplace", variance = variance, lowerBound = lowerBound),
                      convergenceType = "gap", tolerance = 1e-10)
    beta <- coef(fit)
    expect_true(all(beta >= lowerBound))
    expect_true(any(beta[-1] == lowerBound[-1] & lowerBound[-1] < 0))
    expect_lt(boundedKktResidual(sim, fit, variance, lowerBound[-1])[["residual"]], 1e-6)

    for (laplaceFraction in c(0.5, 0)) {
        fit <- boundedFit(sim, createPrior("elasticnet", variance = variance, laplaceFraction = laplaceFraction,
                                           lowerBound = 0), convergenceType = "gap", tolerance = 1e-10)
        expect_true(all(coef(fit)[-1] >= 0))
        expect_lt(boundedKktResidual(sim, fit, variance, 0, laplaceFraction)[["residual"]], 1e-6)
    }
    # a normal prior with variance 1 / lambda is the elastic net with laplaceFraction 0
    normal <- boundedFit(sim, createPrior("normal", variance = 1 / sqrt(2 / variance), lowerBound = 0),
                         convergenceType = "gap", tolerance = 1e-10)
    expect_equal(coef(normal), coef(fit), tolerance = 1e-7)
})

test_that("a start below a bound starts at it, and the next fit without bounds is unconstrained", {
    sim <- simulateBounded(seed = 11)
    variance <- 2 / (sim$n * 0.005)^2
    prior <- createPrior("laplace", variance = variance, lowerBound = 0)
    reference <- coef(boundedFit(sim, prior, convergenceType = "gap", tolerance = 1e-10))
    fit <- fitCyclopsModel(sim$data, prior = prior, warnings = FALSE,
                           startingCoefficients = rep(-1, sim$p + 1),
                           control = createControl(noiseLevel = "silent", convergenceType = "gap", tolerance = 1e-10))
    expect_equal(coef(fit), reference, tolerance = 1e-7)

    free <- fitCyclopsModel(sim$data, prior = createPrior("laplace", variance = variance), warnings = FALSE,
                            control = createControl(noiseLevel = "silent", convergenceType = "gap", tolerance = 1e-10))
    expect_true(any(coef(free)[-1] < 0))
})

test_that("lower bounds on a sparse indicator design (active set, zero certificates)", {
    set.seed(3)
    n <- 2000
    p <- 300
    rows <- rep(1:n, each = 6)
    columns <- sample.int(p, length(rows), replace = TRUE)
    keep <- !duplicated(cbind(rows, columns))
    covariates <- data.frame(rowId = rows[keep], covariateId = columns[keep], covariateValue = 1)
    effect <- c(rnorm(30), rep(0, p - 30))
    eta <- -1 + tapply(effect[covariates$covariateId], covariates$rowId, sum)
    outcomes <- data.frame(rowId = 1:n, y = rbinom(n, 1, plogis(eta)))
    data <- convertToCyclopsData(outcomes, covariates, modelType = "lr", addIntercept = TRUE, quiet = TRUE)
    variance <- 2 / (n * 0.002)^2
    prior <- createPrior("laplace", variance = variance, lowerBound = 0)

    reference <- coef(fitCyclopsModel(data, prior = prior, warnings = FALSE,
                                      control = createControl(noiseLevel = "silent", algorithm = "ccd",
                                                              convergenceType = "kkt", fitter = "legacy",
                                                              tolerance = 1e-10)))
    expect_true(all(reference[-1] >= 0))
    for (control in list(createControl(noiseLevel = "silent", convergenceType = "gap", tolerance = 1e-9),
                         createControl(noiseLevel = "silent", fitter = "super", threads = 2))) {
        fit <- fitCyclopsModel(data, prior = prior, control = control, warnings = FALSE)
        expect_equal(fit$return_flag, "SUCCESS")
        expect_equal(coef(fit), reference, tolerance = 1e-6)
    }
})

test_that("the duality gap under lower bounds bounds the distance to the optimum", {
    sim <- simulateBounded(p = 20, seed = 4)
    variance <- 2 / (sim$n * 0.004)^2
    lambda <- sqrt(2 / variance)
    lowerBound <- c(-Inf, rep(c(0, -0.1), 10))
    objective <- function(beta) {
        eta <- drop(beta[1] + sim$x %*% beta[-1])
        sum(log1p(exp(eta)) - sim$y * eta) + lambda * sum(abs(beta[-1]))
    }
    prior <- createPrior("laplace", variance = variance, lowerBound = lowerBound)
    optimum <- objective(coef(boundedFit(sim, prior, algorithm = "ccd", convergenceType = "kkt", tolerance = 1e-12)))
    for (iterations in c(2, 4, 8)) {
        fit <- boundedFit(sim, prior, algorithm = "ccd", convergenceType = "gap", maxIterations = iterations,
                          tolerance = 1e-12)
        expect_gte(fit$convergence$gapEstimate, objective(coef(fit, ignoreConvergence = TRUE)) - optimum - 1e-9)
    }
})

test_that("glmnet lower.limits agree (standardize = FALSE)", {
    skip_if_not_installed("glmnet")
    sim <- simulateBounded(seed = 2)
    lambda <- 0.005 # glmnet's lambda: Cyclops' variance is 2 / (n lambda)^2 for "lr"
    variance <- 2 / (sim$n * lambda)^2
    lowerBound <- c(0, -0.3, 0, -0.2, 0, -Inf, rep(-0.1, sim$p - 6))
    control <- list(thresh = 1e-14, maxit = 1e7)
    for (bounds in list(0, lowerBound)) {
        reference <- as.numeric(coef(glmnet::glmnet(sim$x, sim$y, family = "binomial", lambda = lambda,
                                                    lower.limits = bounds, standardize = FALSE, control = control)))
        free <- as.numeric(coef(glmnet::glmnet(sim$x, sim$y, family = "binomial", lambda = lambda,
                                               standardize = FALSE, control = control)))
        expect_true(any(free[-1] < rep_len(bounds, sim$p)))
        prior <- createPrior("laplace", variance = variance,
                             lowerBound = if (length(bounds) == 1) bounds else c(-Inf, bounds))
        for (algorithm in c("auto", "ccd")) {
            fit <- boundedFit(sim, prior, algorithm = algorithm, convergenceType = "gap", tolerance = 1e-10)
            expect_equal(as.numeric(coef(fit)), reference, tolerance = 1e-6)
        }
    }
})

test_that("a bounded intercept, and a start that is already the bounded optimum", {
    sim <- simulateBounded(seed = 9)
    variance <- 2 / (sim$n * 0.005)^2
    sim$y[] <- rbinom(sim$n, 1, 0.1) # an intercept that wants to be negative, bounded at 0
    sim$data <- createCyclopsData(sim$y ~ sim$x, modelType = "lr")
    bounds <- c(0, rep(0, sim$p))
    for (control in list(list(algorithm = "ccd", convergenceType = "gap", tolerance = 1e-10), list())) {
        fit <- do.call(boundedFit, c(list(sim, createPrior("laplace", variance = variance, lowerBound = bounds)), control))
        expect_equal(fit$return_flag, "SUCCESS")
        expect_true(all(coef(fit) >= 0))
        expect_equal(coef(fit)[[1]], 0)
        expect_lt(boundedKktResidual(sim, fit, variance, 0)[["residual"]], 1e-5)
    }

    # every coefficient optimal at its start (0, its bound): the first cycle moves nothing, which is convergence
    set.seed(12)
    n <- 300
    x <- matrix(rnorm(n * 3), n, 3)
    time <- rexp(n, exp(-drop(x %*% c(1, 0.8, 0.6)))) # every effect negative
    data <- createCyclopsData(Surv(time, rep(1, n)) ~ x, modelType = "cox")
    for (convergenceType in c("gradient", "lange")) {
        fit <- fitCyclopsModel(data, prior = createPrior("none", lowerBound = 0), warnings = FALSE,
                               control = createControl(algorithm = "ccd", convergenceType = convergenceType,
                                                       noiseLevel = "silent"))
        expect_equal(fit$return_flag, "SUCCESS")
        expect_equal(unname(coef(fit)), c(0, 0, 0))
    }
})

test_that("bounded pooled logistic regression equals lr on the expanded rows, at any number of threads", {
    set.seed(21)
    n <- 300
    subjects <- data.frame(rowId = 1:n, entry = 1, exit = sample(1:5, n, TRUE))
    x <- matrix(rnorm(n * 4), n, 4)
    subjects$y <- rbinom(n, 1, plogis(-1.5 + drop(x %*% c(0.8, -0.8, -0.5, 0.3))))
    covariates <- data.frame(rowId = rep(1:n, 4), covariateId = rep(1:4, each = n), covariateValue = as.vector(x))
    plr <- convertToCyclopsData(subjects, covariates, modelType = "plr")
    long <- convertToLongOutcome(subjects)
    person <- long$rowId
    long$rowId <- seq_len(nrow(long))
    lr <- convertToCyclopsData(long[, c("rowId", "y")],
                               data.frame(rowId = rep(long$rowId, 4), covariateId = rep(1:4, each = nrow(long)),
                                          covariateValue = as.vector(x[person, ])),
                               modelType = "lr", quiet = TRUE)
    prior <- createPrior("laplace", variance = 0.05, lowerBound = 0)
    fit <- function(data, ...) fitCyclopsModel(data, prior = prior, warnings = FALSE,
                                               control = createControl(noiseLevel = "silent", ...))
    reference <- coef(fit(lr, algorithm = "ccd", convergenceType = "kkt", tolerance = 1e-10))
    covariate <- names(reference) != "(Intercept)" # (one number bounds all but the intercept)
    expect_true(all(reference[covariate] >= 0))
    expect_true(sum(reference[covariate] == 0) >= 2) # the negative effects are held at 0
    bounded <- fit(plr, algorithm = "ccd", convergenceType = "kkt", tolerance = 1e-10)
    expect_equal(unname(coef(bounded)), unname(reference), tolerance = 1e-6)
    expect_identical(coef(fit(plr, algorithm = "ccd", convergenceType = "kkt", tolerance = 1e-10, threads = 2)),
                     coef(bounded))
    expect_equal(unname(coef(fit(plr))), unname(reference), tolerance = 1e-5)
})

test_that("cross-validation and multi-threaded Cox fits honour lower bounds identically across threads", {
    set.seed(23)
    n <- 400
    p <- 16
    x <- Matrix::Matrix(rnorm(n * p), n, p, sparse = TRUE)
    beta <- c(0.9, -0.9, 0.7, -0.7, 0.5, -0.5, rep(0, p - 6))
    y <- rbinom(n, 1, plogis(-0.2 + as.numeric(x %*% beta)))
    cd <- convertToCyclopsData(data.frame(rowId = seq_len(n), y = y), x,
                               modelType = "lr", addIntercept = TRUE, quiet = TRUE)
    prior <- createPrior("laplace", exclude = 0, useCrossValidation = TRUE, lowerBound = 0)
    cv1 <- fitCyclopsModel(cd, prior = prior, warnings = FALSE,
                           control = createControl(noiseLevel = "silent", cvType = "auto",
                                                   fold = 3, cvRepetitions = 1, seed = 7, threads = 1))
    cv2 <- fitCyclopsModel(cd, prior = prior, warnings = FALSE,
                           control = createControl(noiseLevel = "silent", cvType = "auto",
                                                   fold = 3, cvRepetitions = 1, seed = 7, threads = 2))
    expect_equal(cv1$return_flag, "SUCCESS")
    expect_true(all(coef(cv1)[-1] >= 0))
    expect_identical(cv2$variance, cv1$variance)
    expect_identical(coef(cv2), coef(cv1))

    xDense <- as.matrix(x)
    time <- rexp(n, exp(as.numeric(xDense %*% beta)))
    status <- rbinom(n, 1, 0.7)
    cdCox1 <- createCyclopsData(Surv(time, status) ~ xDense, modelType = "cox")
    cdCox2 <- createCyclopsData(Surv(time, status) ~ xDense, modelType = "cox")
    coxPrior <- createPrior("laplace", useCrossValidation = TRUE, lowerBound = 0)
    cox1 <- fitCyclopsModel(cdCox1, prior = coxPrior, warnings = FALSE,
                            control = createControl(noiseLevel = "silent", cvType = "auto",
                                                    fold = 3, cvRepetitions = 1, seed = 11, threads = 1))
    cox2 <- fitCyclopsModel(cdCox2, prior = coxPrior, warnings = FALSE,
                            control = createControl(noiseLevel = "silent", cvType = "auto",
                                                    fold = 3, cvRepetitions = 1, seed = 11, threads = 2))
    expect_equal(cox1$return_flag, "SUCCESS")
    expect_true(all(coef(cox1) >= 0))
    expect_identical(cox2$variance, cox1$variance)
    expect_identical(coef(cox2), coef(cox1))
})

test_that("confint and profile likelihood probe below lower bounds without clamping or hXBeta drift", {
    set.seed(31)
    n <- 400
    x1 <- rnorm(n)
    x2 <- rnorm(n)
    y <- rbinom(n, 1, plogis(-0.2 + 0.25 * x1 - 0.6 * x2))
    data <- createCyclopsData(y ~ x1 + x2, modelType = "lr")
    fit <- fitCyclopsModel(data, prior = createPrior("none", lowerBound = 0), warnings = FALSE,
                           control = createControl(noiseLevel = "silent", convergenceType = "gap", tolerance = 1e-10))
    expect_equal(fit$return_flag, "SUCCESS")
    expect_equal(unname(coef(fit)["x2"]), 0)

    # Profile x1 across points strictly below its lower bound 0: each point must match a fixed-x1 fit
    grid <- c(-0.8, -0.4, 0.0, 0.4)
    prof <- getCyclopsProfileLogLikelihood(fit, parm = "x1", x = grid)
    expected <- vapply(grid, function(val) {
        d <- createCyclopsData(y ~ x1 + x2, modelType = "lr")
        f <- fitCyclopsModel(d, prior = createPrior("none", lowerBound = c(-Inf, -Inf, 0)),
                             startingCoefficients = c(0, val, 0),
                             fixedCoefficients = c(FALSE, TRUE, FALSE), warnings = FALSE,
                             control = createControl(noiseLevel = "silent", convergenceType = "gap", tolerance = 1e-10))
        as.numeric(logLik(f))
    }, numeric(1))
    expect_equal(prof$value, expected, tolerance = 1e-5)
    expect_gt(prof$value[3] - prof$value[1], 1.0) # strictly concave left tail, not flatlined at 0

    # confint lower bound for x1 (whose true CI crosses 0) must be negative and match the profile root
    ci <- confint(fit, parm = "x1")
    expect_true(is.finite(ci[1, 2]) && ci[1, 2] < 0)
    expect_true(is.finite(ci[1, 3]) && ci[1, 3] > coef(fit)[["x1"]])
    atLower <- getCyclopsProfileLogLikelihood(fit, parm = "x1", x = ci[1, 2])$value
    expect_equal(as.numeric(logLik(fit)) - atLower, 0.5 * qchisq(0.95, 1), tolerance = 1e-4)

    # confint directly on boundary-pinned x2 (estimate = 0) and on a 1-bounded-covariate model
    ciPinned <- confint(fit, parm = "x2")
    expect_true(is.finite(ciPinned[1, 2]) && ciPinned[1, 2] < 0)
    expect_true(is.finite(ciPinned[1, 3]) && ciPinned[1, 3] > 0)
    pinnedBracket <- as.numeric(logLik(fit)) -
        getCyclopsProfileLogLikelihood(fit, parm = "x2", x = ciPinned[1, 2] + c(-1e-3, 1e-3))$value
    expect_gt(pinnedBracket[1], 0.5 * qchisq(0.95, 1))
    expect_lt(pinnedBracket[2], 0.5 * qchisq(0.95, 1))

    fitOneBound <- fitCyclopsModel(data, prior = createPrior("none", lowerBound = c(-Inf, -Inf, 0)),
                                   warnings = FALSE, control = createControl(noiseLevel = "silent",
                                                                             convergenceType = "gap", tolerance = 1e-10))
    ciOneA <- confint(fitOneBound, parm = "x2") # sole bounded covariate fixed -> chord Newton eligible
    ciOneB <- confint(fitOneBound, parm = "x1") # x2 stays bounded -> chord Newton skipped
    expect_equal(ciOneA[1, 2:3], ciPinned[1, 2:3], tolerance = 1e-4)
    expect_equal(ciOneB[1, 2:3], ci[1, 2:3], tolerance = 1e-4)

    # Robust vcov warns on bounded unpenalized fits unless overridden
    expect_warning(vcov(fit, type = "robust"), "lower bounds")
    expect_silent(vcov(fit, type = "robust", overrideNoRegularization = TRUE))
})

test_that("duality gap avoids cancellation on large active negative bounds and closes on loose inactive bounds", {
    # 1. Loose inactive negative bounds (-1e8) where true optimum is in (-2, 0): must certify cleanly via dual
    sim <- simulateBounded(p = 10, seed = 33)
    variance <- 2 / (sim$n * 0.005)^2
    loose <- c(-Inf, rep(-1e8, sim$p))
    fitLoose <- boundedFit(sim, createPrior("laplace", variance = variance, lowerBound = loose),
                           algorithm = "auto", convergenceType = "gap", tolerance = 1e-10)
    expect_equal(fitLoose$return_flag, "SUCCESS")
    expect_equal(fitLoose$convergence$certificate, "dual")
    free <- boundedFit(sim, createPrior("laplace", variance = variance),
                       convergenceType = "gap", tolerance = 1e-10)
    expect_equal(coef(fitLoose), coef(free), tolerance = 1e-7)

    # 2. Active negative bound with large offset cancelling eta: dual must remain a valid lower bound and certify
    set.seed(34)
    n <- 100
    x1 <- rep(c(1e4, 0), each = n / 2)
    x2 <- rnorm(n)
    offset <- rep(c(1e6, 0), each = n / 2)
    y <- c(rep(0L, n / 2), rbinom(n / 2, 1, plogis(0.5 * x2[(n / 2 + 1):n])))
    outcomes <- data.frame(rowId = seq_len(n), y = y, offset = offset)
    covariates <- data.frame(rowId = c(seq_len(n / 2), seq_len(n)),
                             covariateId = c(rep(1L, n / 2), rep(2L, n)),
                             covariateValue = c(x1[seq_len(n / 2)], x2))
    cd <- convertToCyclopsData(outcomes, covariates, modelType = "lr", addIntercept = TRUE, quiet = TRUE)
    prior <- createPrior("laplace", variance = 2 / 0.1^2, lowerBound = c(-Inf, -100, -100))
    fitCancel <- fitCyclopsModel(cd, prior = prior, warnings = FALSE,
                                 control = createControl(noiseLevel = "silent", convergenceType = "gap", tolerance = 1e-8))
    expect_equal(fitCancel$return_flag, "SUCCESS")
    expect_equal(fitCancel$convergence$certificate, "dual")
    expect_equal(unname(coef(fitCancel)["1"]), -100)
})

test_that("bounded intercept models optimal at warm start do not fail with POOR_BLR_STEP, and offsets work", {
    set.seed(37)
    n <- 300
    x <- matrix(rnorm(n * 3), n, 3)
    exposure <- runif(n, 0.5, 2.0)
    mu <- exposure * exp(0.2 - drop(x %*% c(0.8, 0.6, 0.5))) # all true covariate effects negative
    yPois <- rpois(n, mu)
    cdPr <- createCyclopsData(yPois ~ x + offset(log(exposure)), modelType = "pr")
    # Default control on pr (ccd + gradient) with offset and lowerBound = 0
    fitPr <- fitCyclopsModel(cdPr, prior = createPrior("none", lowerBound = 0), warnings = FALSE,
                             control = createControl(noiseLevel = "silent"))
    expect_equal(fitPr$return_flag, "SUCCESS")
    expect_true(all(coef(fitPr)[-1] == 0))
    expect_equal(unname(coef(fitPr)[1]), log(sum(yPois) / sum(exposure)), tolerance = 1e-6)

    # Logistic regression with all-negative effects under lange and gradient
    yBin <- rbinom(n, 1, plogis(-0.3 - drop(x %*% c(0.9, 0.7, 0.5))))
    cdLr <- createCyclopsData(yBin ~ x, modelType = "lr")
    for (ct in c("lange", "gradient")) {
        fitLr <- fitCyclopsModel(cdLr, prior = createPrior("none", lowerBound = 0), warnings = FALSE,
                                 control = createControl(algorithm = "ccd", convergenceType = ct, noiseLevel = "silent"))
        expect_equal(fitLr$return_flag, "SUCCESS")
        expect_true(all(coef(fitLr)[-1] == 0))
    }
})

test_that("separated unpenalized covariates, strong-convexity R, weak normal, plr threads, NaN columns, and null-model CV", {
    # 1. Separated covariate toward -Inf with lowerBound = 0 and large negative lowerBound = -1000
    set.seed(41)
    n <- 200
    x1 <- rnorm(n)
    xSep <- c(rep(1, 30), rep(0, n - 30))
    y <- c(rep(0L, 30), rbinom(n - 30, 1, plogis(0.2 + 0.6 * x1[31:n])))
    cdSep <- createCyclopsData(y ~ x1 + xSep, modelType = "lr")
    for (lb in c(0, -1000)) {
        fSep <- fitCyclopsModel(cdSep, prior = createPrior("none", lowerBound = lb), warnings = FALSE,
                                control = createControl(noiseLevel = "silent", convergenceType = "gap", tolerance = 1e-8))
        expect_equal(fSep$return_flag, "SUCCESS")
        expect_null(fSep$divergentCoefficients)
        expect_true(all(is.finite(coef(fSep))))
        expect_true(all(coef(fSep)[-1] >= lb))
    }

    # 2. Strong-convexity R certification (forceIntercept = TRUE on lr, elasticnet on cox) and weak-normal floor exit
    sim <- simulateBounded(p = 8, seed = 42)
    fitR <- boundedFit(sim, createPrior("normal", variance = 1, forceIntercept = TRUE, lowerBound = 0),
                       convergenceType = "gap", tolerance = 1e-8)
    expect_equal(fitR$return_flag, "SUCCESS")
    expect_equal(fitR$convergence$certificate, "R")
    expect_true(all(coef(fitR)[-1] >= 0))

    time <- rexp(sim$n, exp(drop(sim$x[, 1:4] %*% c(0.6, -0.6, 0.5, -0.5))))
    status <- rbinom(sim$n, 1, 0.7)
    cdCox <- createCyclopsData(Surv(time, status) ~ sim$x, modelType = "cox")
    fitCoxEn <- fitCyclopsModel(cdCox, prior = createPrior("elasticnet", variance = 0.5, laplaceFraction = 0.5, lowerBound = 0),
                                warnings = FALSE, control = createControl(noiseLevel = "silent", convergenceType = "gap", tolerance = 1e-7))
    expect_equal(fitCoxEn$return_flag, "SUCCESS")
    expect_equal(fitCoxEn$convergence$certificate, "R")
    expect_true(all(coef(fitCoxEn) >= 0))

    fitWeak <- fitCyclopsModel(cdCox, prior = createPrior("normal", variance = 1e14, lowerBound = 0),
                               warnings = FALSE, control = createControl(noiseLevel = "silent", convergenceType = "gap",
                                                                         tolerance = 1e-12, maxIterations = 300))
    expect_equal(fitWeak$return_flag, "SUCCESS")
    expect_true(all(coef(fitWeak) >= 0))

    # 3. All-NaN covariate + lowerBound = 0 + Laplace on cox (explicit gap) must not burn maxIterations
    outcomesNan <- data.frame(rowId = seq_len(sim$n), y = status, time = time)
    covsNan <- rbind(
        data.frame(rowId = rep(seq_len(sim$n), 4), covariateId = rep(1:4, each = sim$n),
                   covariateValue = as.vector(sim$x[, 1:4])),
        data.frame(rowId = 1:10, covariateId = 5L, covariateValue = NaN)
    )
    cdCoxNan <- convertToCyclopsData(outcomesNan, covsNan, modelType = "cox", quiet = TRUE)
    fitCoxNan <- fitCyclopsModel(cdCoxNan, prior = createPrior("laplace", variance = 0.1, lowerBound = 0),
                                 warnings = FALSE, control = createControl(noiseLevel = "silent", convergenceType = "gap",
                                                                           tolerance = 1e-7, maxIterations = 300))
    expect_equal(fitCoxNan$return_flag, "SUCCESS")
    expect_equal(unname(coef(fitCoxNan)["5"]), 0)

    # 4. Bounded plr indicator design under default auto + gap: bitwise identical across threads = 1 vs 2
    set.seed(43)
    ns <- 300
    subjects <- data.frame(rowId = 1:ns, entry = 1, exit = sample(1:4, ns, TRUE))
    xInd <- matrix(rbinom(ns * 24, 1, 0.2), ns, 24)
    subjects$y <- rbinom(ns, 1, plogis(-1.5 + drop(xInd[, 1:6] %*% c(0.8, -0.8, 0.6, -0.6, 0.5, -0.7))))
    idx <- which(xInd != 0, arr.ind = TRUE)
    covs <- data.frame(rowId = idx[, 1], covariateId = idx[, 2], covariateValue = 1)
    plr1 <- convertToCyclopsData(subjects, covs, modelType = "plr")
    plr2 <- convertToCyclopsData(subjects, covs, modelType = "plr")
    prPlr <- createPrior("laplace", variance = 0.05, lowerBound = 0)
    fPlr1 <- fitCyclopsModel(plr1, prior = prPlr, warnings = FALSE, control = createControl(noiseLevel = "silent", threads = 1))
    fPlr2 <- fitCyclopsModel(plr2, prior = prPlr, warnings = FALSE, control = createControl(noiseLevel = "silent", threads = 2))
    expect_identical(coef(fPlr2), coef(fPlr1))
    expect_identical(fPlr2$convergence$certificate, fPlr1$convergence$certificate)

    # 5. getNullModelVariance() under lowerBound = 0 (fitter = "super" CV)
    cvSuper <- fitCyclopsModel(sim$data, prior = createPrior("laplace", exclude = "(Intercept)",
                                                             useCrossValidation = TRUE, lowerBound = 0),
                               warnings = FALSE, control = createControl(noiseLevel = "silent", fitter = "super",
                                                                         cvType = "auto", fold = 3, cvRepetitions = 1, seed = 5))
    expect_equal(cvSuper$return_flag, "SUCCESS")
    expect_true(all(coef(cvSuper)[-1] >= 0))

    # 6. legacyCertify transition with activeSetEvery = 10 (normal + unpenalized intercept + explicit gap)
    fitLegacy <- boundedFit(sim, createPrior("normal", variance = 1, lowerBound = 0),
                            activeSetEvery = 10, convergenceType = "gap", tolerance = 1e-10)
    expect_equal(fitLegacy$return_flag, "SUCCESS")
    expect_true(all(coef(fitLegacy)[-1] >= 0))
    expect_lt(boundedKktResidual(sim, fitLegacy, 2, 0, laplaceFraction = 0)[["residual"]], 1e-5)

    # 7. Least squares with lowerBound = 0 and bounded intercept (exercises adaptive interceptIsFree path)
    set.seed(44)
    xls <- matrix(rnorm(300 * 5), 300, 5)
    yls <- -1.2 + drop(xls %*% c(0.8, -0.9, 0.5, -0.7, 0.2)) + rnorm(300, sd = 0.5)
    cdLs <- createCyclopsData(yls ~ xls, modelType = "ls")
    fitLs <- fitCyclopsModel(cdLs, prior = createPrior("none", lowerBound = c(0, rep(0, 5))), warnings = FALSE,
                             control = createControl(noiseLevel = "silent", fitter = "super",
                                                     convergenceType = "kkt", tolerance = 1e-10))
    expect_equal(fitLs$return_flag, "SUCCESS")
    expect_true(all(coef(fitLs) >= 0))
    expect_equal(unname(coef(fitLs)[1]), 0)
})

test_that("bounded Laplace and strong-convexity fits certify under default control beyond the 1e6 work floor", {
    # Matches the scale (> 1e6 entries read per certification decade) where the default 10% budget
    # previously left bounded Laplace fits uncertified after 1 dual check (issue #133).
    set.seed(1)
    n <- 3000
    p <- 60
    subjects <- data.frame(rowId = 1:n, entry = 1, exit = sample(1:5, n, TRUE))
    x <- matrix(rbinom(n * p, 1, 0.3), n, p)
    subjects$y <- rbinom(n, 1, plogis(-1 + drop(x[, 1:6] %*% c(-1, 0.8, -0.7, 0.6, -0.5, 0.5))))
    nz <- which(x != 0, arr.ind = TRUE)
    covs <- data.frame(rowId = nz[, 1], covariateId = nz[, 2], covariateValue = 1)
    plr <- convertToCyclopsData(subjects, covs, modelType = "plr", quiet = TRUE)

    fitPlr <- function(lowerBound, ...) {
        fitCyclopsModel(plr, forceNewObject = TRUE, warnings = FALSE,
                        prior = createPrior("laplace", variance = 0.5, lowerBound = lowerBound),
                        control = createControl(noiseLevel = "silent", ...))
    }

    # Active lower bound (0) on plr under default control certifies by duality gap
    f0 <- fitPlr(0)
    expect_equal(f0$return_flag, "SUCCESS")
    expect_equal(f0$algorithm, "ccd")
    expect_equal(f0$convergence$certificate, "dual")
    expect_true(f0$convergence$certified)
    expect_lte(f0$convergence$gapEstimate, f0$convergence$tauEff)
    expect_gte(f0$convergence$gapEstimate, 0)
    expect_true(all(coef(f0)[-1] >= 0))
    expect_true(sum(coef(f0)[-1] == 0) >= 10)

    # Inactive bound (-10 on covariate 1) also certifies and agrees with the unconstrained fit
    fFree <- fitPlr(NULL)
    fInactive <- fitPlr(c(-Inf, -10, rep(-Inf, p - 1)))
    expect_equal(fInactive$return_flag, "SUCCESS")
    expect_equal(fInactive$convergence$certificate, "dual")
    expect_true(fInactive$convergence$certified)
    expect_lte(fInactive$convergence$gapEstimate, fInactive$convergence$tauEff)
    expect_equal(coef(fInactive), coef(fFree), tolerance = 1e-4)

    # Plain lr on expanded rows: default control certifies bounded Laplace ("dual") and bounded
    # normal with forceIntercept ("R"), while bounded elastic-net with a free intercept stops uncertified
    long <- convertToLongOutcome(subjects)
    person <- long$rowId
    long$rowId <- seq_len(nrow(long))
    xLong <- x[person, , drop = FALSE]
    nzLong <- which(xLong != 0, arr.ind = TRUE)
    lr <- convertToCyclopsData(long[, c("rowId", "y")],
                               data.frame(rowId = nzLong[, 1], covariateId = nzLong[, 2], covariateValue = 1),
                               modelType = "lr", quiet = TRUE)

    fLr <- fitCyclopsModel(lr, forceNewObject = TRUE, warnings = FALSE,
                           prior = createPrior("laplace", variance = 0.5, lowerBound = 0),
                           control = createControl(noiseLevel = "silent"))
    expect_equal(fLr$return_flag, "SUCCESS")
    expect_equal(fLr$convergence$certificate, "dual")
    expect_true(fLr$convergence$certified)
    expect_lte(fLr$convergence$gapEstimate, fLr$convergence$tauEff)
    expect_equal(coef(fLr), coef(f0), tolerance = 1e-4)

    fLrR <- fitCyclopsModel(lr, forceNewObject = TRUE, warnings = FALSE,
                            prior = createPrior("normal", variance = 1, forceIntercept = TRUE, lowerBound = 0),
                            control = createControl(noiseLevel = "silent"))
    expect_equal(fLrR$return_flag, "SUCCESS")
    expect_equal(fLrR$convergence$certificate, "R")
    expect_true(fLrR$convergence$certified)
    expect_lte(fLrR$convergence$gapEstimate, fLrR$convergence$tauEff)
    expect_true(all(coef(fLrR)[-1] >= 0))

    fLrEn <- fitCyclopsModel(lr, forceNewObject = TRUE, warnings = FALSE,
                             prior = createPrior("elasticnet", variance = 0.5, laplaceFraction = 0.5, lowerBound = 0),
                             control = createControl(noiseLevel = "silent"))
    expect_equal(fLrEn$return_flag, "SUCCESS")
    expect_equal(fLrEn$convergence$certificate, "none")
    expect_false(fLrEn$convergence$certified)
    expect_true(all(coef(fLrEn)[-1] >= 0))

    # Cross-validation under default control certifies the final bounded Laplace fit
    fCv <- fitCyclopsModel(plr, forceNewObject = TRUE, warnings = FALSE,
                           prior = createPrior("laplace", exclude = 0, useCrossValidation = TRUE, lowerBound = 0),
                           control = createControl(noiseLevel = "silent", cvType = "auto",
                                                   fold = 3, cvRepetitions = 1, seed = 1))
    expect_equal(fCv$return_flag, "SUCCESS")
    expect_equal(fCv$convergence$certificate, "dual")
    expect_true(fCv$convergence$certified)
    expect_true(all(coef(fCv)[-1] >= 0))
})

test_that("a bounded fit whose kkt criterion floors above its tightened tolerance is still certified", {
    # 300,000 rows of 5 binary covariates: rounding keeps the kkt criterion near 1e-9, below which the tolerance tightened
    # after the first kkt stop never falls; the check on the work (when it has doubled) certifies the gap instead of the
    # fit running to the iteration limit (PR #134 review, finding 1)
    withr::local_seed(3, .rng_kind = "Mersenne-Twister", .rng_normal_kind = "Inversion", .rng_sample_kind = "Rejection")
    n <- 3e5
    x <- matrix(rbinom(n * 5, 1, 0.3), n, 5)
    y <- rbinom(n, 1, plogis(-1 + drop(x %*% c(0.5, -0.4, 0.3, 0, 0))))
    data <- createCyclopsData(y ~ x, modelType = "lr")
    for (convergenceType in c("auto", "gap")) {
        control <- if (convergenceType == "auto") createControl(noiseLevel = "silent") else
            createControl(convergenceType = "gap", noiseLevel = "silent")
        fit <- fitCyclopsModel(data, forceNewObject = TRUE, warnings = FALSE, control = control,
                               prior = createPrior("laplace", variance = 0.5, lowerBound = 0))
        expect_equal(fit$return_flag, "SUCCESS")
        expect_equal(fit$convergence$certificate, "dual")
        expect_lte(fit$convergence$gapEstimate, fit$convergence$tauEff)
        expect_lt(fit$convergence$cycles, 200)
        expect_true(all(coef(fit)[-1] >= 0))
    }

    # Unreachable tight tolerance at the kkt rounding floor exits cleanly via workCheck + noProgress
    fitTight <- fitCyclopsModel(data, forceNewObject = TRUE, warnings = FALSE,
                                prior = createPrior("laplace", variance = 0.5, lowerBound = 0),
                                control = createControl(convergenceType = "gap", tolerance = 1e-13,
                                                        maxIterations = 500, noiseLevel = "silent"))
    expect_equal(fitTight$return_flag, "SUCCESS")
    expect_equal(fitTight$convergence$certificate, "none")
    expect_lt(fitTight$convergence$cycles, 500)
    expect_gte(fitTight$convergence$gapEstimate, 0)
    expect_lt(fitTight$convergence$gapEstimate, 1e-6)

    # Under default control, hitting maxIterations after the first kkt stop still returns SUCCESS (not MAX_ITERATIONS),
    # whereas hitting maxIterations before the first kkt stop still returns MAX_ITERATIONS
    fitEarly <- fitCyclopsModel(data, forceNewObject = TRUE, warnings = FALSE,
                                prior = createPrior("laplace", variance = 0.5, lowerBound = 0),
                                control = createControl(maxIterations = 5, noiseLevel = "silent"))
    expect_equal(fitEarly$return_flag, "MAX_ITERATIONS")
    fitMid <- fitCyclopsModel(data, forceNewObject = TRUE, warnings = FALSE,
                              prior = createPrior("laplace", variance = 0.5, lowerBound = 0),
                              control = createControl(maxIterations = 20, noiseLevel = "silent"))
    expect_equal(fitMid$return_flag, "SUCCESS")
    expect_true(all(is.finite(coef(fitMid))))
    expect_true(all(coef(fitMid)[-1] >= 0))
})

test_that("a correct lr fit on many rows has a nonnegative duality gap and is certified", {
    # a plain sum of the log likelihood over 200,000 rows rounded by more than the gap's rounding floor: the gap came out
    # at -8e-8 on one platform, which the negative-gap guard rejects (PR #134 review, finding 2)
    withr::local_seed(666, .rng_kind = "Mersenne-Twister", .rng_normal_kind = "Inversion", .rng_sample_kind = "Rejection")
    sim <- simulateCyclopsData(nstrata = 1, nrows = 2e5, ncovars = 5, model = "logistic")
    data <- convertToCyclopsData(sim$outcomes, sim$covariates, modelType = "lr", addIntercept = TRUE, quiet = TRUE)
    for (lowerBound in list(NULL, c(-Inf, rep(0, 5)))) {
        fit <- fitCyclopsModel(data, forceNewObject = TRUE, warnings = FALSE, control = createControl(noiseLevel = "silent"),
                               prior = createPrior("laplace", variance = 0.2330786, exclude = "(Intercept)",
                                                   lowerBound = lowerBound))
        expect_equal(fit$return_flag, "SUCCESS")
        expect_equal(fit$convergence$certificate, "dual")
        expect_gte(fit$convergence$gapEstimate, 0)
    }

    # Outcome-sorted rows (cases before controls) + large positive offset on a subset of cases:
    # single-pass cancellation-free logLik + compensated dualObjective dots keep the duality gap >= 0 and certified
    set.seed(707)
    nOff <- 2000
    xOff <- matrix(rbinom(nOff * 6, 1, 0.3), nOff, 6)
    yOff <- rbinom(nOff, 1, plogis(-0.5 + drop(xOff[, 1:3] %*% c(0.7, -0.6, 0.5))))
    ord <- order(yOff, decreasing = TRUE)
    xOff <- xOff[ord, , drop = FALSE]
    yOff <- yOff[ord]
    off <- ifelse(seq_len(nOff) <= 200 & yOff == 1, 1000, 0)
    nzOff <- which(xOff != 0, arr.ind = TRUE)
    cdOff <- convertToCyclopsData(data.frame(rowId = seq_len(nOff), y = yOff, offset = off),
                                  data.frame(rowId = nzOff[, 1], covariateId = nzOff[, 2], covariateValue = 1),
                                  modelType = "lr", addIntercept = TRUE, quiet = TRUE)
    fitOff <- fitCyclopsModel(cdOff, forceNewObject = TRUE, warnings = FALSE,
                              prior = createPrior("laplace", variance = 0.5, lowerBound = 0),
                              control = createControl(noiseLevel = "silent"))
    expect_equal(fitOff$return_flag, "SUCCESS")
    expect_equal(fitOff$convergence$certificate, "dual")
    expect_gte(fitOff$convergence$gapEstimate, 0)
})

test_that("workCheck does not abort actively converging warm-started bounded fits or huge-variance normal bounds", {
    # Regression test: when kktTolerance is already clamped to 1e-12 after kktStops == 1 on a warm-started collinear fit,
    # an intermediate workCheck (kktDone == FALSE) must not treat kktTolerance <= 1e-12 as having reached the floor
    withr::local_seed(123, .rng_kind = "Mersenne-Twister", .rng_normal_kind = "Inversion", .rng_sample_kind = "Rejection")
    n <- 2000
    z <- rnorm(n)
    x <- cbind(z + rnorm(n, 0, 0.02), z + rnorm(n, 0, 0.02))
    y <- rbinom(n, 1, plogis(-0.5 + x[, 1] + x[, 2]))
    data <- createCyclopsData(y ~ x, modelType = "lr")
    prior <- createPrior("laplace", variance = 100, lowerBound = 0)
    fitWarm <- fitCyclopsModel(data, forceNewObject = TRUE, warnings = FALSE, prior = prior,
                               control = createControl(convergenceType = "kkt", tolerance = 1e-6,
                                                       maxIterations = 20000, noiseLevel = "silent"))
    fitTight <- fitCyclopsModel(data, forceNewObject = TRUE, warnings = FALSE, prior = prior,
                                startingCoefficients = coef(fitWarm),
                                control = createControl(convergenceType = "gap", tolerance = 1e-10,
                                                        maxIterations = 20000, noiseLevel = "silent"))
    expect_equal(fitTight$return_flag, "SUCCESS")
    expect_equal(fitTight$convergence$certificate, "dual")
    expect_lte(fitTight$convergence$gapEstimate, fitTight$convergence$tauEff)
    expect_gt(fitTight$convergence$dualChecks, 2)
    expect_true(all(coef(fitTight)[-1] >= 0))

    # Bounded lr with all-strong normal prior whose variance overflows R to +Inf tightens kktTolerance cleanly to floor
    # (two moderately collinear active covariates scaled by 1e18 keep |g| ~ 1e7 at kkt = 1e-12 across all libms/CPUs)
    withr::local_seed(1, .rng_kind = "Mersenne-Twister", .rng_normal_kind = "Inversion", .rng_sample_kind = "Rejection")
    zInf <- rnorm(n)
    xInf <- cbind(zInf + rnorm(n, 0, 0.1), zInf + rnorm(n, 0, 0.1))
    yInf <- rbinom(n, 1, plogis(-0.5 + xInf[, 1] + xInf[, 2]))
    dataScaled <- createCyclopsData(yInf ~ I(1e18 * xInf), modelType = "lr")
    fitInfR <- fitCyclopsModel(dataScaled, forceNewObject = TRUE, warnings = FALSE,
                               prior = createPrior("normal", variance = 1e308, forceIntercept = TRUE, lowerBound = 0),
                               control = createControl(convergenceType = "gap", tolerance = 1e-8,
                                                       noiseLevel = "silent"))
    expect_equal(fitInfR$return_flag, "SUCCESS")
    expect_equal(fitInfR$convergence$certificate, "none")
    expect_true(is.infinite(fitInfR$convergence$R))
    expect_true(all(coef(fitInfR)[-1] >= 0))
})

test_that("lower bounds are validated", {
    sim <- simulateBounded(seed = 2)
    expect_error(createPrior("laplace", lowerBound = 0.5), "0 or negative")
    expect_error(createPrior("laplace", lowerBound = NA), "0 or negative")
    expect_error(createPrior("laplace", lowerBound = matrix(0, 2, 2)), "0 or negative")
    expect_error(createPrior("laplace", lowerBound = 0, neighborhood = list(c(1, 2))), "hierarchical or fused")
    expect_error(createPrior("hierarchical", variance = c(1, 1), graph = "hierarchy", lowerBound = 0), "hierarchical or fused")
    # -Inf means no bound: accepted on hierarchical/fused and clears bounds cleanly
    expect_s3_class(createPrior("laplace", lowerBound = -Inf, neighborhood = list(c(1, 2))), "cyclopsPrior")
    unboundedInf <- boundedFit(sim, createPrior("laplace", variance = 2 / (sim$n * 0.005)^2, lowerBound = -Inf))
    expect_true(any(coef(unboundedInf)[-1] < 0))
    expect_error(boundedFit(sim, createPrior("laplace", lowerBound = c(0, 0))), "one bound per covariate")
    expect_error(boundedFit(sim, createPrior("laplace", lowerBound = c(-Inf, -Inf))), "one bound per covariate")
    expect_error(boundedFit(sim, createPrior("laplace", lowerBound = 0), algorithm = "newton"),
                 "Newton steps are not available with lower bounds")
    expect_error(boundedFit(sim, createPrior("laplace", lowerBound = 0), useKKTSwindle = TRUE),
                 "kkt swindle")
    expect_error(boundedFit(sim, createPrior("barupdate", lowerBound = 0)),
                 "normal, Laplace, elastic net or no prior")
    expect_error(fitCyclopsModel(sim$data, prior = createPrior("laplace", lowerBound = 0), warnings = FALSE,
                                 control = structure(utils::modifyList(createControl(noiseLevel = "silent"),
                                                                       list(algorithm = "mm", convergenceType = "gap")),
                                                     class = "cyclopsControl")),
                 "needs coordinate descent")
})
