library("testthat")

suppressWarnings(withr::local_rng_version("3.5.0"))

test_that("kkt convergence and active-set cycling find the tight optimum", {
    set.seed(123)
    sim <- simulateCyclopsData(nstrata = 1, nrows = 2000, ncovars = 200, model = "logistic")
    data <- convertToCyclopsData(sim$outcomes, sim$covariates, modelType = "lr", quiet = TRUE)
    fitWith <- function(prior, ...) {
        fitCyclopsModel(data, prior = prior, forceNewObject = TRUE, warnings = FALSE,
                        control = createControl(noiseLevel = "silent", ...))
    }
    for (prior in list(createPrior("laplace", 0.05, exclude = 0), createPrior("normal", 0.5, exclude = 0))) {
        tight <- fitWith(prior, convergenceType = "lange", tolerance = 1E-13, maxIterations = 10000)
        kkt <- fitWith(prior, convergenceType = "kkt", tolerance = 1E-6)
        expect_equal(kkt$return_flag, "SUCCESS")
        expect_equal(coef(kkt), coef(tight), tolerance = 1E-5)
        if (prior$priorType[1] == "laplace") {
            for (threshold in c(0, 0.01)) {
                active <- fitWith(prior, convergenceType = "kkt", tolerance = 1E-6, activeSetEvery = 10,
                                  activeSetThreshold = threshold)
                expect_equal(active$return_flag, "SUCCESS")
                expect_equal(coef(active), coef(tight), tolerance = 1E-5)
                expect_equal(coef(active) != 0, coef(tight) != 0)
            }
        }
    }
    expect_error(fitWith(createPrior("laplace", 0.05, exclude = 0), activeSetEvery = 10), "convergenceType")
    expect_error(createControl(convergenceType = "kkt", activeSetEvery = 1))
    expect_error(createControl(convergenceType = "kkt", activeSetEvery = -1))
    expect_error(createControl(activeSetThreshold = 1))
    expect_error(createControl(cvSearchDirection = "sideways"))
    expect_error(createControl(cvConvergenceType = "newton"))
})

test_that("A tolerance of 0 runs maxIterations cycles", {
    set.seed(123)
    sim <- simulateCyclopsData(nstrata = 1, nrows = 500, ncovars = 20, model = "logistic")
    data <- convertToCyclopsData(sim$outcomes, sim$covariates, modelType = "lr", quiet = TRUE)
    for (convergenceType in c("gradient", "kkt")) {
        fit <- fitCyclopsModel(data, prior = createPrior("laplace", 0.1, exclude = 0), forceNewObject = TRUE,
                               warnings = FALSE, control = createControl(convergenceType = convergenceType,
                                                                         tolerance = 0, maxIterations = 7))
        expect_equal(fit$return_flag, "MAX_ITERATIONS")
        expect_equal(fit$iterations, 7)
    }
    expect_error(createControl(tolerance = -1E-6))
})

test_that("Adaptive intercept steps reach the tight optimum", {
    set.seed(321)
    sim <- simulateCyclopsData(nstrata = 1, nrows = 3000, ncovars = 300, eCovarsPerRow = 30, model = "logistic")
    data <- convertToCyclopsData(sim$outcomes, sim$covariates, modelType = "lr", addIntercept = TRUE, quiet = TRUE)
    prior <- createPrior("laplace", 0.05, exclude = 0)
    fitWith <- function(...) {
        fitCyclopsModel(data, prior = prior, forceNewObject = TRUE, warnings = FALSE,
                        control = createControl(...))
    }
    tight <- fitWith(convergenceType = "lange", tolerance = 1E-13, maxIterations = 10000)
    log <- capture.output(adaptive <- fitWith(convergenceType = "kkt", tolerance = 1E-6, adaptiveIntercept = TRUE,
                                              noiseLevel = "noisy"))
    steps <- as.numeric(sub(".*: ", "", grep("Extra intercept steps", log, value = TRUE)))
    expect_gt(steps, 0)
    expect_equal(adaptive$return_flag, "SUCCESS")
    expect_equal(coef(adaptive), coef(tight), tolerance = 1E-5)
    expect_equal(coef(adaptive) != 0, coef(tight) != 0)
    expect_error(fitWith(adaptiveIntercept = TRUE), "convergenceType")
    expect_error(createControl(adaptiveIntercept = "yes"))
})

test_that("The super fitter changes logistic regression and Cox models, and createControl() arguments override it", {
    resolve <- function(modelType, nCovariates, ..., algorithm = "ccd") { # super's coordinate-descent settings
        Cyclops:::.resolveControl(createControl(fitter = "super", algorithm = algorithm, ...), modelType, nCovariates)
    }
    lr <- resolve("lr", 999)
    expect_equal(lr[c("convergenceType", "tolerance", "maxIterations", "cvConvergenceType", "cvTolerance",
                      "cvSearchDirection", "cvRefine", "cvNullModelBound", "cvWarmStart", "activeSetEvery",
                      "adaptiveIntercept")],
                 list(convergenceType = "kkt", tolerance = 1E-4, maxIterations = 5000, cvConvergenceType = "kkt",
                      cvTolerance = 3E-3, cvSearchDirection = "down", cvRefine = TRUE, cvNullModelBound = TRUE,
                      cvWarmStart = TRUE, activeSetEvery = 0, adaptiveIntercept = TRUE))
    expect_false(Cyclops:::.resolveControl(createControl(), "lr", 999)$cvNullModelBound)
    # plr gets lr's settings
    expect_equal(resolve("plr", 999), lr)

    # Under "auto" (the default) and "newton" the final fit uses the "gap" criterion, and super's "kkt" fold settings,
    # which go with its "kkt" fit, do not apply: the fold fits follow the final fit (they ran coordinate descent to
    # kkt 3e-3). Its search settings still apply; a given cvConvergenceType still wins
    foldNames <- c("algorithm", "convergenceType", "cvConvergenceType", "cvTolerance", "cvMaxIterations",
                   "cvSearchDirection", "cvRefine", "cvNullModelBound", "cvWarmStart", "activeSetEvery",
                   "adaptiveIntercept")
    gapFolds <- list(convergenceType = "gap", cvConvergenceType = "gap", cvTolerance = 1E-5, cvMaxIterations = 5000,
                     cvSearchDirection = "down", cvRefine = TRUE, cvNullModelBound = TRUE, cvWarmStart = TRUE,
                     activeSetEvery = 10, adaptiveIntercept = TRUE) # "gap" decides after full sweeps too
    expect_equal(Cyclops:::.resolveControl(createControl(fitter = "super"), "lr", 5000)[foldNames],
                 c(list(algorithm = "auto"), gapFolds))
    expect_equal(resolve("lr", 5000, algorithm = "newton")[foldNames], # "newton" sweeps every coordinate
                 c(list(algorithm = "newton"), modifyList(gapFolds, list(activeSetEvery = 0, adaptiveIntercept = FALSE))))
    expect_equal(resolve("lr", 5000, algorithm = "auto", convergenceType = "gap")[foldNames],
                 c(list(algorithm = "auto"), gapFolds))
    given <- resolve("lr", 5000, algorithm = "auto", cvConvergenceType = "kkt")
    expect_equal(given[c("algorithm", "convergenceType", "cvConvergenceType", "cvTolerance")],
                 list(algorithm = "auto", convergenceType = "gap", cvConvergenceType = "kkt", cvTolerance = 3E-3))

    # Least squares: "kkt", active sets, adaptive intercept steps and a search up from the null model under both
    # fitters; super adds looser fold fits; legacy keeps the earlier settings
    lsNames <- c("convergenceType", "tolerance", "cvConvergenceType", "cvTolerance", "cvSearchDirection", "cvRefine",
                 "cvNullModelBound", "activeSetEvery", "adaptiveIntercept")
    expect_equal(Cyclops:::.resolveControl(createControl(), "ls", 5000)[lsNames],
                 list(convergenceType = "kkt", tolerance = 1E-4, cvConvergenceType = NULL, cvTolerance = NULL,
                      cvSearchDirection = "up", cvRefine = TRUE, cvNullModelBound = TRUE, activeSetEvery = 10,
                      adaptiveIntercept = TRUE))
    expect_equal(Cyclops:::.resolveControl(createControl(), "ls", 999)$activeSetEvery, 0)
    expect_equal(resolve("ls", 5000)[lsNames],
                 list(convergenceType = "kkt", tolerance = 1E-4, cvConvergenceType = "kkt", cvTolerance = 0.1,
                      cvSearchDirection = "up", cvRefine = TRUE, cvNullModelBound = TRUE, activeSetEvery = 10,
                      adaptiveIntercept = TRUE))
    expect_equal(resolve("ls", 999)$activeSetEvery, 0)
    expect_equal(Cyclops:::.resolveControl(createControl(fitter = "legacy"), "ls", 5000)[c("convergenceType",
                                                                                           "cvSearchDirection")],
                 list(convergenceType = "gradient", cvSearchDirection = "auto"))
    # a given tolerance applies to the "kkt" criterion of least squares (in standard-error units)
    expect_silent(ls <- Cyclops:::.resolveControl(createControl(tolerance = 1E-8), "ls", 10))
    expect_equal(ls[c("convergenceType", "tolerance")], list(convergenceType = "kkt", tolerance = 1E-8))
    expect_silent(ls <- resolve("ls", 10, tolerance = 1E-8))
    expect_equal(ls$tolerance, 1E-8)
    expect_equal(resolve("lr", 1000)$activeSetEvery, 10)
    for (modelType in c("cpr", "clr")) {
        expect_equal(resolve(modelType, 5000)[c("convergenceType", "tolerance", "maxIterations", "activeSetEvery",
                                                "adaptiveIntercept")],
                     list(convergenceType = "gradient", tolerance = 1E-6, maxIterations = 1000,
                          activeSetEvery = 0, adaptiveIntercept = FALSE))
    }
    # By default every model with second-order kernels runs "auto" with the "gap" criterion (Newton plan D1, D8, D9),
    # and a fit that cannot take Newton steps falls back to the coordinate-descent settings above
    for (modelType in c("cox", "cox_counting", "cpr", "sccs", "clr", "lr")) {
        fallback <- if (modelType == "lr") list("kkt", 1E-4) else list("gradient", 1E-6)
        expect_equal(resolve(modelType, 5000, algorithm = NULL)[c("algorithm", "convergenceType", "tolerance",
                                                                  "maxIterations", "fallbackConvergenceType",
                                                                  "fallbackTolerance")],
                     list(algorithm = "auto", convergenceType = "gap", tolerance = 1E-6, maxIterations = 5000,
                          fallbackConvergenceType = fallback[[1]], fallbackTolerance = fallback[[2]]))
        expect_equal(resolve(modelType, 5000, convergenceType = "gradient", algorithm = NULL)$algorithm, "ccd")
    }
    expect_equal(Cyclops:::.resolveControl(createControl(), "pr", 10)$algorithm, "ccd") # no second-order kernels
    expect_equal(Cyclops:::.resolveControl(createControl(fitter = "legacy"), "lr", 10)$algorithm, "ccd")
    expect_equal(resolve("lr", 10, convergenceType = "lange", maxIterations = 50)[c("convergenceType",
                                                                                 "tolerance", "maxIterations")],
                 list(convergenceType = "lange", tolerance = 1E-6, maxIterations = 50))
    expect_equal(resolve("cpr", 10, convergenceType = "kkt")[c("tolerance", "maxIterations")],
                 list(tolerance = 1E-4, maxIterations = 5000))

    # Arguments win over the fitter, and fold fits with their own rule get its defaults
    explicit <- resolve("lr", 5000, cvWarmStart = FALSE, cvRefine = FALSE, cvNullModelBound = FALSE,
                        cvSearchDirection = "auto", activeSetEvery = 0, cvConvergenceType = "lange")
    expect_equal(explicit[c("cvWarmStart", "cvRefine", "cvNullModelBound", "cvSearchDirection", "activeSetEvery",
                            "cvConvergenceType", "cvTolerance", "cvMaxIterations")],
                 list(cvWarmStart = FALSE, cvRefine = FALSE, cvNullModelBound = FALSE, cvSearchDirection = "auto",
                      activeSetEvery = 0, cvConvergenceType = "lange", cvTolerance = 1E-6, cvMaxIterations = 1000))
    expect_error(createControl(cvNullModelBound = "yes"))
    default <- Cyclops:::.resolveControl(createControl(cvConvergenceType = "kkt", activeSetEvery = 20, algorithm = "ccd"),
                                         "lr", 10)
    expect_equal(default[c("convergenceType", "tolerance", "cvTolerance", "cvMaxIterations", "activeSetEvery",
                           "cvWarmStart")],
                 list(convergenceType = "gradient", tolerance = 1E-6, cvTolerance = 3E-3, cvMaxIterations = 5000,
                      activeSetEvery = 20, cvWarmStart = TRUE)) # resetCoefficients = FALSE
    expect_null(Cyclops:::.resolveControl(createControl(cvTolerance = 1E-8, algorithm = "ccd"), "lr", 10)$cvConvergenceType)

    # Without "kkt", the fitter's settings that need it lapse
    lapsed <- resolve("lr", 5000, convergenceType = "lange", cvConvergenceType = "lange")
    expect_equal(lapsed[c("activeSetEvery", "adaptiveIntercept")], list(activeSetEvery = 0, adaptiveIntercept = FALSE))
    expect_error(resolve("lr", 5000, convergenceType = "lange", cvConvergenceType = "lange", activeSetEvery = 10),
                 "activeSetEvery")
    expect_error(resolve("lr", 5000, convergenceType = "lange", cvConvergenceType = "lange", adaptiveIntercept = TRUE),
                 "adaptiveIntercept")

    # A tolerance without its convergence type would be read in the units of "kkt"
    expect_warning(control <- resolve("lr", 10, tolerance = 1E-8), "tolerance is ignored")
    expect_equal(control$tolerance, 1E-4)
    expect_warning(resolve("lr", 10, tolerance = 1E-8, convergenceType = "gradient"), NA)
    expect_warning(resolve("cpr", 10, tolerance = 1E-8), NA)
})

test_that("The super fitter reaches the optimum of logistic regression", {
    set.seed(123)
    sim <- simulateCyclopsData(nstrata = 1, nrows = 2000, ncovars = 1200, eCovarsPerRow = 4, model = "logistic")
    data <- convertToCyclopsData(sim$outcomes, sim$covariates, modelType = "lr", quiet = TRUE)
    prior <- createPrior("laplace", 0.05, exclude = 0)
    tight <- fitCyclopsModel(data, prior = prior, forceNewObject = TRUE, warnings = FALSE,
                             control = createControl(convergenceType = "lange", tolerance = 1E-13,
                                                     maxIterations = 10000))
    super <- fitCyclopsModel(data, prior = prior, forceNewObject = TRUE,
                             control = createControl(fitter = "super"))
    expect_equal(super$return_flag, "SUCCESS")
    expect_equal(coef(super), coef(tight), tolerance = 1E-3)
    expect_equal(super$log_likelihood + super$log_prior, tight$log_likelihood + tight$log_prior,
                 tolerance = 1E-7)
})

test_that("a covariate with NaN values held at 0 by a Laplace prior does not make the kkt stop ill-conditioned", {
    # (FeatureExtraction can give a value covariate NaN in every row; the default criterion never reads its gradient)
    set.seed(3)
    n <- 400
    x <- matrix(rbinom(n * 5, 1, 0.3), n)
    y <- rbinom(n, 1, plogis(x %*% c(1, -1, 0.5, 0, 0) - 0.5))
    entries <- which(x != 0, arr.ind = TRUE)
    covariates <- data.frame(rowId = entries[, 1], covariateId = entries[, 2], covariateValue = 1)
    withNaN <- rbind(covariates, data.frame(rowId = 1:n, covariateId = 99, covariateValue = NaN))
    outcomes <- data.frame(rowId = 1:n, y = y)
    prior <- createPrior("laplace", variance = 0.1, exclude = 0)
    fit <- function(covariates, ...) fitCyclopsModel(convertToCyclopsData(outcomes, covariates, modelType = "lr", quiet = TRUE),
                                                     prior, createControl(noiseLevel = "silent", ...), warnings = FALSE)
    reference <- fit(covariates, algorithm = "ccd", convergenceType = "gap", tolerance = 1e-12)
    for (control in list(list(), list(algorithm = "ccd", fitter = "super"),
                         list(algorithm = "ccd", fitter = "super", convergenceType = "kkt", tolerance = 1e-8))) {
        nan <- do.call(fit, c(list(withNaN), control))
        expect_equal(nan$return_flag, "SUCCESS")
        expect_equal(unname(coef(nan)["99"]), 0)
        expect_equal(coef(nan)[names(coef(reference))], coef(reference), tolerance = 1e-4)
    }
})
