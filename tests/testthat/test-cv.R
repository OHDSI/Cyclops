library("testthat")

context("test-cv.R")
suppressWarnings(withr::local_rng_version("3.5.0"))

# ### COX ERROR
#
# library(Cyclops)
# set.seed(100)
# data <- simulateCyclopsData(nstrata=1,nrows=1000,ncovars=200,model="survival")
# cyclopsData <- convertToCyclopsData(data$outcomes,data$covariates,modelType = "cox")
#
# prior <- createPrior("laplace", useCrossValidation = TRUE)
# control <- createControl(noiseLevel = "quiet",lowerLimit = 0.000001,upperLimit = 100,
#                          cvType = "auto", startingVariance = 0.1,
#                          seed = 100,
#                          selectorType = "default")
# fit <- fitCyclopsModel(cyclopsData,prior=prior,control=control)
#
#
# fit <- fitCyclopsModel(cyclopsData,
#                        prior = createPrior("laplace", variance = 0.0464159),
#                        control=control)
#
# # This generates nan on first eval
# library(Cyclops)
# set.seed(100)
# data <- simulateCyclopsData(nstrata=1,nrows=1000,ncovars=200,model="survival")
# cyclopsData <- convertToCyclopsData(data$outcomes,data$covariates,modelType = "cox")
# prior <- createPrior("laplace", useCrossValidation = TRUE)
# control <- createControl(noiseLevel = "quiet",lowerLimit = 0.0464159,upperLimit = 0.0464159,gridSteps=1,
#                          seed = 100,
#                          selectorType = "default")
# fit <- fitCyclopsModel(cyclopsData,prior=prior,control=control)

test_that("Grid in R and auto-search in C++", {
    skip_on_cran() # Do not run on CRAN
    skip("Do not run")

    seed <- 666
    set.seed(seed)

    nrows <- 1000
    ncovars <- 200

    data <- simulateCyclopsData(nstrata = 1,
                                nrows = nrows,
                                ncovars = ncovars,
                                model = "logistic")

    cyclopsData <- convertToCyclopsData(data$outcomes,
                                        data$covariates,
                                        modelType = "lr",
                                        addIntercept = TRUE)

    prior <- createPrior("laplace", exclude = c(0), useCrossValidation = TRUE)

    control <- createControl(noiseLevel = "quiet",
                              cvType = "auto",
                              cvRepetitions = 1,
                              seed = seed)

    out <- capture.output(fit <- fitCyclopsModel(cyclopsData, prior, control))

    cv <- Cyclops:::getCrossValidationInfo(fit)

    printValue <- as.numeric(gsub(".* log likelihood \\((.*)\\) estimated.*", "\\1",
                                  capture.output(cat(out))))

    expect_equal(cv$ordinate, printValue)

    outerGrid <- c(0.5, 1, 2)
    expect_error(createAutoGridCrossValidationControl(outerGrid, autoPosition = 0), "Auto-position")
    expect_error(createAutoGridCrossValidationControl(outerGrid, autoPosition = 3), "Auto-position")

    expect_error(
        fitCyclopsModel(cyclopsData,
                        prior = prior,
                        control = createAutoGridCrossValidationControl(outerGrid)),
        "Auto-grid"
    )

    prior <-
        createParameterizedPrior(
            c("none", rep("laplace", ncovars)),
            parameterize = function(x) {
                lapply(1:(ncovars + 1),
                       function(i) {
                           if (i < (ncovars / 2)) {
                               return(c(0, x[1]))
                           } else {
                               return(c(0, x[1] * x[2]))
                           }
                       })
            },
            values = c(1, 0.5),
            useCrossValidation = TRUE
        )

    fit <- fitCyclopsModel(cyclopsData,
                    prior = prior,
                    control = createAutoGridCrossValidationControl(outerGrid,
                                                                   autoPosition = 1))
    expect_equal(length(fit$searchResults), 3)
    expect_equal(length(Cyclops:::getCrossValidationInfo(fit)$point), 2)

})

test_that("Auto-grid cross-validation takes the first of grid points that tie for the best score", {
    set.seed(1)
    n <- 200
    x <- matrix(rbinom(2 * n, 1, 0.5), n, 2)
    y <- rbinom(n, 1, 0.4)
    # holds both coefficients at 0 wherever the search looks, so every grid point has exactly the same score
    prior <- createParameterizedPrior(c("laplace", "laplace"), function(x) { list(c(0, 1e-8), c(0, x[2])) },
                                      values = c(1, 1), useCrossValidation = TRUE)
    fit <- fitCyclopsModel(createCyclopsData(y ~ x - 1, modelType = "lr"), prior = prior,
                           control = createAutoGridCrossValidationControl(outerGrid = c(1e-8, 1e-7), fold = 5,
                                                                          cvRepetitions = 1, seed = 1,
                                                                          algorithm = "ccd", convergenceType = "lange",
                                                                          noiseLevel = "silent"))
    scores <- sapply(fit$searchResults, function(result) { result$cvInfo$ordinate })
    expect_identical(scores[1], scores[2])
    expect_equal(Cyclops:::getCrossValidationInfo(fit)$point[2], 1e-8)
    expect_equal(unname(coef(fit, ignoreConvergence = TRUE)), c(0, 0))
})

test_that("Auto-grid cross-validation with refitAtMaximum = FALSE returns the fit at the selected parameters", {
    set.seed(3)
    n <- 400
    x <- matrix(rbinom(2 * n, 1, 0.5), n, 2)
    y <- rbinom(n, 1, plogis(-1 + x[, 1] + 0.8 * x[, 2]))
    prior <- createParameterizedPrior(c("none", "laplace", "laplace"),
                                      function(x) { list(c(0, 1), c(0, x[1]), c(0, x[2])) },
                                      values = c(1, 1), useCrossValidation = TRUE)
    # the best grid point is not the last, whose fit the data object holds after the search
    fit <- function(refitAtMaximum) {
        log <- capture.output(
            fit <- fitCyclopsModel(createCyclopsData(y ~ x, modelType = "lr"), prior = prior,
                                   control = createAutoGridCrossValidationControl(outerGrid = c(1, 1e-4),
                                                                                  refitAtMaximum = refitAtMaximum,
                                                                                  fold = 5, cvRepetitions = 1, seed = 1,
                                                                                  noiseLevel = "quiet")))
        list(fit = fit, searches = length(grep("Maximum predicted log likelihood", log)))
    }
    refit <- fit(TRUE)
    single <- fit(FALSE)
    expect_equal(Cyclops:::getCrossValidationInfo(single$fit)$point[2], 1)
    expect_equal(refit$searches, 3)
    expect_equal(single$searches, 2) # one per grid point
    expect_s3_class(single$fit, "cyclopsFit")
    expect_equal(single$fit$cross_validation, refit$fit$cross_validation)
    expect_equal(coef(single$fit), coef(refit$fit), tolerance = 1e-6)
    expect_equal(predict(single$fit), predict(refit$fit), tolerance = 1e-6)
    expect_equal(vcov(single$fit), vcov(refit$fit), tolerance = 1e-6)

    # The fit of the last grid point has the same coefficients. Without an intercept, a fit that starts from them moves
    # nothing and returns POOR_BLR_STEP
    set.seed(7)
    n <- 2000
    y <- rbinom(n, 1, 0.3)
    x <- cbind(ifelse(y == 0, rbinom(n, 1, 0.3), 0), rbinom(n, 1, 0.3))
    prior <- createParameterizedPrior(c("laplace", "laplace"), function(x) { list(c(0, 1e-4), c(0, x[2])) },
                                      values = c(1, 1), useCrossValidation = TRUE)
    fit <- fitCyclopsModel(createCyclopsData(y ~ x - 1, modelType = "lr"), prior = prior,
                           control = createAutoGridCrossValidationControl(outerGrid = c(1e-4, 1e-8),
                                                                          refitAtMaximum = FALSE, fold = 5,
                                                                          cvRepetitions = 1, seed = 1,
                                                                          algorithm = "ccd", convergenceType = "lange",
                                                                          noiseLevel = "silent"))
    expect_equal(fit$return_flag, "SUCCESS")
    expect_equal(coef(fit), coef(fit$searchResults[[2]]$fit), tolerance = 1e-6)
})

test_that("The fits that a control with a setHook runs use computeDevice", {
    x <- rep(c(0, 1), 50)
    y <- rep(c(0, 0, 1, 1), 25)
    # a device that does not exist: an error shows that the fit asked for it, without needing a GPU
    fit <- function(prior, control, ...) {
        fitCyclopsModel(createCyclopsData(y ~ x - 1, modelType = "lr"), prior = prior, control = control,
                        computeDevice = "no such device", ...)
    }
    expect_error(fit(createPrior("laplace"), createControl()), "listGPUDevices")

    gridPrior <- createParameterizedPrior("laplace", function(x) { list(c(0, x[1] * x[2])) }, values = c(1, 1),
                                          useCrossValidation = TRUE)
    expect_error(fit(gridPrior, createAutoGridCrossValidationControl(outerGrid = 1, noiseLevel = "silent")),
                 "listGPUDevices")
    expect_error(fit(createPrior("laplace", useCrossValidation = TRUE),
                     createWeightBasedSearchControl(noiseLevel = "silent"), weights = rep(c(1, 1, 1, 0), 25)),
                 "listGPUDevices")
})

test_that("Specify starting variance with auto-search", {
    skip_on_cran() # Do not run on CRAN
    skip("Do not run")
    seed <- 666
    set.seed(seed)
    ntrain <- 100
    data <- simulateCyclopsData(nstrata = 1,
                         nrows = ntrain,
                         ncovars = 2000,
                         model = "logistic")
    cyclopsData <- convertToCyclopsData(data$outcomes,
                                        data$covariates,
                                        modelType = "lr",
                                        addIntercept = TRUE)
    prior <- createPrior("laplace", exclude = c(0), useCrossValidation = TRUE)
    control1 <- createControl(noiseLevel = "quiet",
                              cvType = "auto",
                              cvRepetitions = 1,
                              seed = seed)
    out1 <- capture.output(fit1 <- fitCyclopsModel(cyclopsData,
                            prior = prior,
                            control = control1))

    control2 <- createControl(noiseLevel = "quiet",
                              cvType = "auto",
                              cvRepetitions = 1,
                              seed = seed,
                              startingVariance = 0.1)

    out2 <- capture.output(fit2 <- fitCyclopsModel(cyclopsData,
                                                   prior = prior,
                                                   control = control2))

    expect_true(grep("default", out1[3]) == 1)
    expect_true(length(grep("default", out2[3])) == 0)
    expect_false(out1[3] == out2[3])
})

test_that("Using multi-core CV", {
    skip_on_cran() # Do not run on CRAN
    skip("Do not run")
    ntest <- 1000
    ntrain <- 1000

    set.seed(666)

    data <- simulateCyclopsData(nstrata=1,nrows=ntest+ntrain,ncovars=2000,model="logistic")
    test <- list(outcomes = data$outcomes[1:ntest,], covariates = data$covariates[data$covariates$rowId %in% data$outcomes$rowId[1:ntest],])
    train <- list(outcomes = data$outcomes[(ntest+1):(ntest+ntrain),], covariates = data$covariates[data$covariates$rowId %in% data$outcomes$rowId[(ntest+1):(ntest+ntrain)],])
    cyclopsData <- convertToCyclopsData(train$outcomes,train$covariates,modelType = "lr",addIntercept = TRUE)
    prior <- createPrior("laplace", exclude = c(0), useCrossValidation = TRUE)

    # 1 thread, cold start
    control <- createControl(noiseLevel = "silent", cvType = "auto", cvRepetitions = 1, seed = 666, threads = 1, resetCoefficients = TRUE)
    time1 <- system.time(fit1 <- fitCyclopsModel(cyclopsData,prior=prior,control=control, forceNewObject = TRUE))

    # 4 thread, cold start
    control <- createControl(noiseLevel = "silent", cvType = "auto", cvRepetitions = 1, seed = 666, threads = 4, resetCoefficients = TRUE)
    time2 <- system.time(fit2 <- fitCyclopsModel(cyclopsData,prior=prior,control=control, forceNewObject = TRUE))

    # 1 thread, warm start
    control <- createControl(noiseLevel = "silent", cvType = "auto", cvRepetitions = 1, seed = 666, threads = 1)
    time3 <- system.time(fit3 <- fitCyclopsModel(cyclopsData,prior=prior,control=control, forceNewObject = TRUE))

    # 4 thread, warm start
    control <- createControl(noiseLevel = "silent", cvType = "auto", cvRepetitions = 1, seed = 666, threads = 4)
    time4 <- system.time(fit4 <- fitCyclopsModel(cyclopsData,prior=prior,control=control,  forceNewObject = TRUE))

    cat("Variance estimates\n")
    cat(fit1$variance,"\n")
    cat(fit2$variance,"\n")
    cat(fit3$variance,"\n")
    cat(fit4$variance,"\n")

    # Cold starting each model fit will return equal single- to multi-core estimates
    expect_equal(fit1$variance, fit2$variance)

    cat("Times\n")
    cat(time1,"\n")
    cat(time2,"\n")
    cat(time3,"\n")
    cat(time4,"\n")

    # Multi-core should be faster
    expect_less_than(time2[3], time1[3])
    # Warm starting should be faster
    expect_less_than(time3[3], time1[3])
})

test_that("Seed gets returned", {
    y <- 0
    x <- 1
    data <- createCyclopsData(y ~ x, modelType = "lr")
    fit <- fitCyclopsModel(data, control = createControl(seed = 123), warnings = FALSE)
    expect_equal(fit$seed, 123)

    fit <- fitCyclopsModel(data, forceNewObject = TRUE,
                           control = createControl(seed = NULL), warnings = FALSE)
    expect_true(!is.null(fit$seed))
})

test_that("Auto cvRepetitions", {
    data <- simulateCyclopsData(nstrata = 1, nrows = 1000, ncovars = 10, model = "logistic")
    cyclopsData <- convertToCyclopsData(data$outcomes,
                                        data$covariates,
                                        modelType = "lr",
                                        addIntercept = TRUE)

    prior <- createPrior("laplace", exclude = c(0), useCrossValidation = TRUE)

    control <- createControl(noiseLevel = "quiet",
                             cvType = "auto",
                             cvRepetitions = "auto")

    fit <- fitCyclopsModel(cyclopsData,
                           prior = prior,
                           control = control)

    expect_equal(fit$cvRepetitions, 4)
})

test_that("warnings = FALSE holds for the fits that a control with a setHook runs", {
    set.seed(1)
    n <- 200
    x <- rnorm(n)
    y <- rbinom(n, 1, plogis(0.5 * x))
    fit <- function(prior, control, ...) {
        fitCyclopsModel(createCyclopsData(y ~ x, modelType = "lr"), prior = prior, control = control, ...)
    }
    # both priors cover the intercept, so each fit warns that it excludes it
    gridPrior <- createParameterizedPrior(c("laplace", "laplace"), function(x) { list(c(0, x[1]), c(0, x[1] * x[2])) },
                                          values = c(1, 1), useCrossValidation = TRUE)
    gridControl <- createAutoGridCrossValidationControl(outerGrid = c(0.5, 1), fold = 5, cvRepetitions = 1, seed = 1,
                                                        noiseLevel = "silent")
    expect_warning(fit(gridPrior, gridControl), "Excluding intercept")
    expect_no_warning(fit(gridPrior, gridControl, warnings = FALSE))

    weightPrior <- createPrior("laplace", useCrossValidation = TRUE)
    weightControl <- createWeightBasedSearchControl(noiseLevel = "silent")
    weights <- rep(c(1, 1, 1, 0), n / 4)
    expect_warning(fit(weightPrior, weightControl, weights = weights), "Excluding intercept")
    expect_no_warning(fit(weightPrior, weightControl, weights = weights, warnings = FALSE))
})
