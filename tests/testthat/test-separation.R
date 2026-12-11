library("testthat")
library("survival")

# Separation contract (Newton plan 2.7, D5): with a prior "none" on every free coefficient a separated fit is
# ILLCONDITIONED with NaN in its divergent coefficients; otherwise it is SUCCESS with the divergent coefficients
# reported at their limit. Either way fit$divergentCoefficients names them and the fit warns.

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
