library("testthat")
library(MASS)

context("test-offsetPoisson.R")

test_that("Check offset in model formula", {

    tolerance <- 1E-4
    Insurance$logHolders <- log(Insurance$Holders)

    glmFit <- glm(Claims ~ District + Group + Age + offset(logHolders),
                  data = Insurance,
                  family = poisson()) # gold standard

    dataPtr <- createCyclopsData(Claims ~ District + Group + Age + logHolders,
                                  data = Insurance,
                                  modelType = "pr")
    finalizeSqlCyclopsData(dataPtr, useOffsetCovariate = "logHolders", offsetAlreadyOnLogScale = TRUE)

    ## Test new number of covariates

    cyclopsFit <- fitCyclopsModel(dataPtr,
                          prior = createPrior("none"),
                          control = createControl(noiseLevel = "silent"))
    expect_equal(coef(cyclopsFit), coef(glmFit), tolerance = tolerance)

    dataPtr2 <- createCyclopsData(Claims ~ District + Group + Age + offset(logHolders),
                                   data = Insurance,
                                   modelType = "pr")

    cyclopsFit2 <- fitCyclopsModel(dataPtr2,
                                   startingCoefficients = rep(0.5,10),
                                   prior = createPrior("none"))

    expect_equal(coef(cyclopsFit2), coef(glmFit), tolerance = tolerance)

    # Need to test now using finalize to (1) add intercept and (2) log-transform
})

test_that("Check active set", {
    skip("Current not working")
    tolerance <- 1E-4
    Insurance$logHolders <- log(Insurance$Holders)

    dataPtr2 <- createCyclopsData(Claims ~ District + Group + Age + offset(logHolders),
                                  data = Insurance,
                                  modelType = "pr")

    out <- capture.output(cyclopsFit2 <- fitCyclopsModel(dataPtr2,
                                   control = createControl(useKKTSwindle = TRUE,
                                                           noiseLevel = "quiet",
                                                            tuneSwindle = 4),
                                   prior = createPrior("laplace", exclude=c(1,3))))

    expect_equal(length(out), 8) # Should have 3 (+ prior line) swindle sets
})

test_that("An offset has no prior: the log prior, penalized profiles and the null-model variance leave it out", {
    # An offset is a covariate with its coefficient fixed at 1. Its prior term (log(lambda / 2) - lambda under a
    # Laplace prior, -1.76 at variance 1) was in fit$log_prior and in profiles with includePenalty = TRUE, and its
    # gradient in the null-model variance of the auto-search
    Insurance$logHolders <- log(Insurance$Holders)
    data <- createCyclopsData(Claims ~ District + Group + Age + offset(logHolders), data = Insurance, modelType = "pr")
    silent <- createControl(noiseLevel = "silent")
    unregularized <- c("(Intercept)", "Age.L")
    laplace <- fitCyclopsModel(data, prior = createPrior("laplace", variance = 1, exclude = unregularized), control = silent)
    beta <- coef(laplace)[!(names(coef(laplace)) %in% unregularized)]
    expect_equal(laplace$log_prior, sum(log(sqrt(2) / 2) - sqrt(2) * abs(beta)))
    # (the penalized profile of an unregularized coefficient at its estimate is the log posterior)
    profile <- getCyclopsProfileLogLikelihood(laplace, parm = "Age.L", x = coef(laplace)["Age.L"], includePenalty = TRUE)
    expect_equal(profile$value, laplace$log_likelihood + laplace$log_prior, tolerance = 1e-6)

    normal <- fitCyclopsModel(data, prior = createPrior("normal", variance = 1, exclude = unregularized), control = silent)
    beta <- coef(normal)[!(names(coef(normal)) %in% unregularized)]
    expect_equal(normal$log_prior, sum(dnorm(beta, sd = 1, log = TRUE)))

    # every covariate excluded: no log prior, and the profiles with and without the penalty are the same
    excluded <- fitCyclopsModel(data, prior = createPrior("laplace", variance = 1, exclude = names(coef(laplace))),
                                control = silent)
    expect_equal(excluded$log_prior, 0)
    x <- coef(excluded)["Age.L"] + c(-0.5, 0, 0.5)
    expect_equal(getCyclopsProfileLogLikelihood(excluded, parm = "Age.L", x = x, includePenalty = TRUE)$value,
                 getCyclopsProfileLogLikelihood(excluded, parm = "Age.L", x = x, includePenalty = FALSE)$value)

    # the same with time as the offset (conditional Poisson, as in SelfControlledCaseSeries)
    outcomes <- data.frame(stratumId = rep(1:20, each = 2), rowId = 1:40, time = rep(c(300, 65), 20),
                           y = rep(c(1, 0, 1, 1, 2, 1, 0, 1), 5))
    covariates <- data.frame(stratumId = 1:20, rowId = seq(2, 40, 2), covariateId = 1, covariateValue = 1)
    cpr <- convertToCyclopsData(outcomes, covariates, modelType = "cpr", addIntercept = FALSE, quiet = TRUE)
    fit <- fitCyclopsModel(cpr, prior = createPrior("laplace", variance = 1, exclude = 1), control = silent)
    expect_equal(fit$log_prior, 0)
    expect_equal(getCyclopsProfileLogLikelihood(fit, parm = 1, x = 0, includePenalty = TRUE)$value,
                 getCyclopsProfileLogLikelihood(fit, parm = 1, x = 0, includePenalty = FALSE)$value)

    # the null-model variance: the largest |gradient| of a penalized covariate at the fit of the intercept and the
    # offset (the offset's own gradient was larger here, 698 against 202)
    covariateMatrix <- model.matrix(Claims ~ District + Group + Age, data = Insurance)[, -1]
    nullFit <- glm(Claims ~ 1 + offset(logHolders), data = Insurance, family = poisson())
    nullVariance <- 2 / max(abs(colSums(covariateMatrix * (Insurance$Claims - fitted(nullFit)))))^2
    log <- capture.output(fitCyclopsModel(data, prior = createPrior("laplace", useCrossValidation = TRUE), warnings = FALSE,
                                          control = createControl(cvType = "auto", fold = 5, seed = 1, minCVData = 1,
                                                                  cvNullModelBound = TRUE, noiseLevel = "quiet")))
    reported <- as.numeric(sub(".*null-model variance ([0-9.eE+-]+).*", "\\1", grep("null-model variance", log, value = TRUE)))
    expect_equal(reported / nullVariance, 1, tolerance = 1e-4) # (a ratio: all.equal compares numbers this small absolutely)
})

test_that("startingCoefficients on data with an offset carry over to the \"lange\" refit after POOR_BLR_STEP", {
    # The offset is the engine's first coefficient, so the starting values it gets have a 1 in front. The refits
    # received that longer vector and stopped with "Must provide a value for each coefficient"
    set.seed(1)
    n <- 200
    outcomes <- data.frame(rowId = 1:n, y = rpois(n, 2), time = runif(n, 1, 3))
    covariates <- data.frame(rowId = rep(1:n, 2), covariateId = rep(1:2, each = n),
                             covariateValue = rbinom(2 * n, 1, 0.5))
    covariates <- covariates[covariates$covariateValue != 0, ]
    covariates <- covariates[order(covariates$rowId, covariates$covariateId), ]
    data <- function() convertToCyclopsData(outcomes, covariates, modelType = "pr", addIntercept = FALSE, quiet = TRUE)

    # a prior that holds both coefficients at 0: the first cycle moves nothing, so the fit returns POOR_BLR_STEP under
    # "gradient" and is refit under "lange"
    fit <- fitCyclopsModel(data(), prior = createPrior("laplace", variance = 1e-8),
                           control = createControl(algorithm = "ccd", convergenceType = "gradient",
                                                   noiseLevel = "silent"),
                           startingCoefficients = c(0, 0), warnings = FALSE)
    expect_equal(fit$control$convergenceType, "lange")
    expect_equal(unname(coef(fit, ignoreConvergence = TRUE)), c(0, 0))

    # the same after cross-validation (a grid of the one variance)
    fit <- fitCyclopsModel(data(), prior = createPrior("laplace", useCrossValidation = TRUE),
                           control = createControl(algorithm = "ccd", convergenceType = "gradient", cvType = "grid",
                                                   lowerLimit = 1e-8, upperLimit = 1e-8, gridSteps = 1, fold = 5,
                                                   seed = 1, noiseLevel = "silent"),
                           startingCoefficients = c(0, 0), warnings = FALSE)
    expect_equal(fit$control$convergenceType, "lange")
    expect_equal(unname(coef(fit, ignoreConvergence = TRUE)), c(0, 0))
})
