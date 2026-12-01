library("testthat")

context("test-threadsOneFit.R")

# Threads inside one lr or plr fit: a large column's coordinate-descent gradient and update, and the second-order
# kernels' passes over rows, run on the threads with results the same bit for bit on any number of threads. The
# designs are just large enough for those paths: plr columns of at least 4096 subjects, lr fits of more than two
# blocks of 8192 rows

# 5000 subjects with up to 3 intervals (implicit rows, or explicit ones with row offsets), 15 indicators (two in about
# 95% of subjects), a linear and a 0/1 time basis, and an interaction of the first dense indicator with the linear basis
threadPlr <- function(link = "logit", explicit = FALSE) {
    set.seed(31)
    n <- 5000
    subjects <- data.frame(rowId = 1:n, entry = 1, exit = sample(1:3, n, TRUE), y = rbinom(n, 1, 0.2))
    X <- matrix(rbinom(n * 15, 1, 0.1), n, 15)
    X[, 1:2] <- rbinom(2 * n, 1, 0.95)
    covariates <- data.frame(rowId = row(X)[X == 1], covariateId = col(X)[X == 1], covariateValue = 1)
    timeBasis <- rbind(data.frame(interval = 1:3, covariateId = 1000, covariateValue = (1:3) / 3),
                       data.frame(interval = 1, covariateId = 1001, covariateValue = 1))
    map <- data.frame(covariateId = 1, timeCovariateId = 1000, interactionId = 2000)
    outcomes <- subjects
    if (explicit) {
        outcomes <- convertToLongOutcome(transform(subjects, y = 0))
        outcomes$y <- rbinom(nrow(outcomes), 1, 0.1)
        outcomes$offset <- rnorm(nrow(outcomes), 0, 0.3)
    }
    convertToCyclopsData(outcomes, covariates, modelType = "plr", timeBasis = timeBasis, timeEffectMap = map,
                         link = link, quiet = TRUE)
}

# 20000 rows, 30 indicators (two in about 90% of rows) and an offset
threadLr <- function() {
    set.seed(32)
    n <- 20000
    X <- matrix(rbinom(n * 30, 1, 0.05), n, 30)
    X[, 1:2] <- rbinom(2 * n, 1, 0.9)
    outcomes <- data.frame(rowId = 1:n, y = rbinom(n, 1, 0.2), offset = rnorm(n, 0, 0.3))
    covariates <- data.frame(rowId = row(X)[X == 1], covariateId = col(X)[X == 1], covariateValue = 1)
    convertToCyclopsData(outcomes, covariates, modelType = "lr", addIntercept = TRUE, quiet = TRUE)
}

threadFit <- function(data, threads, algorithm = "auto", weights = NULL, maxIterations = 50, exclude = c(0, 1000, 1001),
                      variance = 0.05, tolerance = NULL, convergenceType = NULL) {
    fitCyclopsModel(data, prior = createPrior("laplace", variance = variance, exclude = exclude), weights = weights,
                    control = createControl(algorithm = algorithm, maxIterations = maxIterations, threads = threads,
                                            tolerance = tolerance, convergenceType = convergenceType,
                                            noiseLevel = "silent"),
                    forceNewObject = TRUE)
}

# The parent form of threadPlr(): 2500 parents with 1-3 pieces (about 5000 subjects) that cut the parent's intervals
# (1 to 1-3), the event (if any) in the last piece; parent indicators 1-12 (1 and 2 in about 95% of parents, whose 2400
# entries stand for about 5000 pieces; the others sparse, so some parents have none), a subject indicator 13, the
# linear and 0/1 bases and the interaction of parent indicator 1 with the linear basis. "copied": the parents'
# values on each of their pieces
threadPlrParents <- function(form = c("parent", "copied")) {
    form <- match.arg(form)
    set.seed(35)
    nParents <- 2500
    pieces <- sample(1:3, nParents, TRUE)
    k <- sequence(pieces)
    n <- rep(pieces, pieces)
    last <- rep(pmax(pieces, sample(1:3, nParents, TRUE)), pieces)
    outcomes <- data.frame(rowId = seq_along(k), parentId = rep(seq_len(nParents), pieces),
                           entry = 1 + floor((k - 1) * last / n), exit = floor(k * last / n))
    outcomes$y <- rep(rbinom(nParents, 1, 0.3), pieces) * (k == n)
    X <- matrix(rbinom(nParents * 12, 1, 0.1), nParents, 12)
    X[, 1:2] <- rbinom(2 * nParents, 1, 0.95)
    baseline <- data.frame(parentId = row(X)[X == 1], covariateId = col(X)[X == 1], covariateValue = 1)
    covariates <- data.frame(rowId = outcomes$rowId, covariateId = 13, covariateValue = rbinom(nrow(outcomes), 1, 0.3))
    covariates <- covariates[covariates$covariateValue == 1, ]
    timeBasis <- rbind(data.frame(interval = 1:3, covariateId = 1000, covariateValue = (1:3) / 3),
                       data.frame(interval = 1, covariateId = 1001, covariateValue = 1))
    map <- data.frame(covariateId = 1, timeCovariateId = 1000, interactionId = 2000)
    if (form == "copied") {
        copies <- merge(outcomes[, c("rowId", "parentId")], baseline)
        return(convertToCyclopsData(outcomes, rbind(covariates, copies[, c("rowId", "covariateId", "covariateValue")]),
                                    modelType = "plr", timeBasis = timeBasis, timeEffectMap = map, quiet = TRUE))
    }
    convertToCyclopsData(outcomes, covariates, modelType = "plr", timeBasis = timeBasis, timeEffectMap = map,
                         quiet = TRUE, parentCovariates = baseline)
}

expectSameFit <- function(a, b) {
    expect_identical(coef(a, ignoreConvergence = TRUE), coef(b, ignoreConvergence = TRUE))
    expect_identical(a$log_likelihood, b$log_likelihood)
}

plr <- threadPlr()

test_that("plr: one fit on 1 and 3 threads is the same", {
    expectSameFit(threadFit(plr, 3), threadFit(plr, 1))
})

test_that("plr: coordinate descent on 1 and 3 threads is the same, with the same certified zero steps", {
    # a small variance: the dense indicators stay at 0, and their visits are certified from Hessians computed on
    # the threads
    Sys.setenv(CYCLOPS_ZVERIFY = "1") # every certified visit checked, and counted
    on.exit(Sys.unsetenv("CYCLOPS_ZVERIFY"))
    one <- threadFit(plr, 1, algorithm = "ccd", variance = 0.001)
    three <- threadFit(plr, 3, algorithm = "ccd", variance = 0.001)
    expectSameFit(three, one)
    expect_gt(one$zeroCertificates, 0)
    expect_identical(three$zeroCertificates, one$zeroCertificates)
})

test_that("plr parent rows: one fit on 1 and 3 threads is the same, and equals the copied pieces", {
    fit <- function(data, threads) threadFit(data, threads, tolerance = 1E-11, convergenceType = "gap")
    parent <- threadPlrParents("parent")
    one <- fit(parent, 1)
    expect_gt(one$convergence$newtonIterations, 0)
    expectSameFit(fit(parent, 3), one)
    expect_equal(coef(one), coef(fit(threadPlrParents("copied"), 1)), tolerance = 1E-10)
})

test_that("plr parent rows: coordinate descent with certified zero steps", {
    # 1 and 3 threads (the dense parent columns' gradients and updates on the threads), every certified visit checked
    Sys.setenv(CYCLOPS_ZVERIFY = "1")
    on.exit(Sys.unsetenv("CYCLOPS_ZVERIFY"))
    fit <- function(data, threads) {
        threadFit(data, threads, algorithm = "ccd", variance = 0.001, maxIterations = 1000, tolerance = 1E-12,
                  convergenceType = "gradient")
    }
    parent <- threadPlrParents("parent")
    one <- fit(parent, 1)
    three <- fit(parent, 3)
    expectSameFit(three, one)
    expect_gt(one$zeroCertificates, 0)
    expect_identical(three$zeroCertificates, one$zeroCertificates)
    copied <- fit(threadPlrParents("copied"), 1)
    expect_gt(copied$zeroCertificates, 0)
    expect_equal(coef(one), coef(copied), tolerance = 1E-10)
})

lr <- threadLr()

test_that("lr: one fit on 1 and 3 threads is the same", {
    expectSameFit(threadFit(lr, 3, exclude = 0), threadFit(lr, 1, exclude = 0))
})

test_that("lr: one fit on 2 and 7 threads (uneven parts) is the same", {
    expectSameFit(threadFit(lr, 7, exclude = 0), threadFit(lr, 2, exclude = 0))
})

test_that("plr under the cloglog link: coordinate descent on 1 and 3 threads is the same", {
    data <- threadPlr(link = "cloglog")
    expectSameFit(threadFit(data, 3, algorithm = "ccd", maxIterations = 30),
                  threadFit(data, 1, algorithm = "ccd", maxIterations = 30))
})

test_that("plr with zero weights and row offsets: 1 and 3 threads give the same fit", {
    data <- threadPlr(explicit = TRUE)
    set.seed(33)
    weights <- rbinom(5000, 1, 0.9)
    expectSameFit(threadFit(data, 3, weights = weights), threadFit(data, 1, weights = weights))
})

test_that("lr with zero weights: 1 and 3 threads give the same fit", {
    set.seed(34)
    weights <- rbinom(20000, 1, 0.9)
    expectSameFit(threadFit(lr, 3, weights = weights, exclude = 0), threadFit(lr, 1, weights = weights, exclude = 0))
})
