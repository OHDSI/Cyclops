# @file PooledLogistic.R
#
# Copyright 2026 Observational Health Data Sciences and Informatics
#
# This file is part of cyclops
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

#' @title Expand subjects to their person-interval rows
#'
#' @description
#' \code{convertToLongOutcome} expands the outcomes of a pooled logistic regression (\code{modelType = "plr"})
#' given as one row per subject (implicit rows) into one row per subject and interval at risk (explicit rows),
#' as \code{\link{convertToCyclopsData}} takes either. Covariates stay one row per subject.
#'
#' @param outcomes A data frame with one row per subject and columns \code{rowId}, \code{entry} and \code{exit}
#'                 (the first and last intervals at risk, positive integers) and \code{y} (1 if the event is in
#'                 interval \code{exit}), and optionally \code{weights}, \code{offset}, \code{subjectId} and
#'                 \code{parentId}.
#'
#' @return A data frame with one row per subject and interval, sorted by \code{rowId} and \code{interval}, with
#' columns \code{rowId}, \code{interval}, \code{y} (1 in the event's interval only) and the subject's \code{weights},
#' \code{offset}, \code{subjectId} and \code{parentId}, if given.
#'
#' @examples
#' outcomes <- data.frame(rowId = 1:3, entry = c(1, 1, 2), exit = c(3, 1, 4), y = c(1, 0, 0))
#' convertToLongOutcome(outcomes)
#' @export
convertToLongOutcome <- function(outcomes) {
    .checkPooledSubjects(outcomes)
    outcomes <- outcomes[order(outcomes$rowId), , drop = FALSE]
    n <- outcomes$exit - outcomes$entry + 1
    subject <- rep(seq_len(nrow(outcomes)), n)
    interval <- outcomes$entry[subject] + sequence(n) - 1
    long <- data.frame(rowId = outcomes$rowId[subject],
                       interval = interval,
                       y = as.numeric(outcomes$y[subject] == 1 & interval == outcomes$exit[subject]))
    for (column in intersect(c("weights", "offset", "subjectId", "parentId"), colnames(outcomes))) {
        long[[column]] <- outcomes[[column]][subject]
    }
    long
}

.checkPooledSubjects <- function(outcomes) {
    if (!all(c("rowId", "entry", "exit", "y") %in% colnames(outcomes))) {
        stop("Implicit plr outcomes need columns rowId, entry, exit and y", call. = FALSE)
    }
    if (anyDuplicated(outcomes$rowId)) {
        stop("Implicit plr outcomes need one row per subject (rowId)", call. = FALSE)
    }
    if (any(outcomes$entry < 1 | outcomes$exit < outcomes$entry | outcomes$entry != round(outcomes$entry) |
            outcomes$exit != round(outcomes$exit))) {
        stop("entry and exit must be integers with 1 <= entry <= exit", call. = FALSE)
    }
}

# With parents, the parent (its run in `parents`, the parentIds by subject) of each parentId of parentCovariates. An
# integer column is matched with the parentIds as integers when they are, the same match without a copy of the column
# as numbers (the parentIds are compared as numbers)
.parentIndex <- function(parentId, parents) {
    if (is.integer(parentId) && all(parents == round(parents) & abs(parents) <= .Machine$integer.max)) {
        return(match(parentId, as.integer(parents)))
    }
    match(as.numeric(parentId), parents)
}

# convertToCyclopsData() for modelType = "plr": one row of the data per subject (rowId), with the subject's
# person-interval rows, the time basis and the time x covariate interactions loaded beside it (PooledRows.h). With
# parentCovariates, each parent's values (and the time-basis columns and interactions) are stored once, at the
# parent's first subject
.convertToPooledCyclopsData <- function(outcomes, covariates, timeBasis, timeEffectMap, addIntercept,
                                        checkRowIds, normalize, quiet, floatingPoint, link = "logit",
                                        parentCovariates = NULL) {
    link <- match.arg(link, c("logit", "cloglog"))
    outcomes <- as.data.frame(outcomes)
    covariates <- as.data.frame(covariates)
    if (!all(outcomes$y %in% c(0, 1))) {
        stop("The outcomes y of plr models must be 0 or 1", call. = FALSE)
    }
    for (column in intersect(c("weights", "offset"), colnames(outcomes))) {
        if (any(!is.finite(outcomes[[column]])) || (column == "weights" && any(outcomes$weights < 0))) {
            stop("The ", column, " of plr outcomes must be finite", if (column == "weights") " and non-negative",
                 call. = FALSE)
        }
    }
    implicitRows <- all(c("entry", "exit") %in% colnames(outcomes))
    rowWeight <- numeric(0)
    rowOffset <- numeric(0)
    subjectOffset <- numeric(0)
    if (implicitRows) {
        .checkPooledSubjects(outcomes)
        outcomes <- outcomes[order(outcomes$rowId), , drop = FALSE]
        subjects <- outcomes$rowId
        ySubject <- outcomes$y
        rowsPerSubject <- outcomes$exit - outcomes$entry + 1
        interval <- outcomes$entry
        lastInterval <- max(outcomes$exit)
        event <- integer(0)
        if ("offset" %in% colnames(outcomes)) subjectOffset <- outcomes$offset
    } else {
        if (!"interval" %in% colnames(outcomes)) {
            if (!is.null(timeBasis)) stop("Explicit plr rows with a time basis need an interval column", call. = FALSE)
            outcomes$interval <- 1
        }
        if (any(outcomes$interval < 1 | outcomes$interval != round(outcomes$interval))) {
            stop("plr intervals must be positive integers", call. = FALSE)
        }
        outcomes <- outcomes[order(outcomes$rowId, outcomes$interval), , drop = FALSE]
        runs <- rle(as.numeric(outcomes$rowId))
        subjects <- runs$values
        rowsPerSubject <- runs$lengths
        ySubject <- as.numeric(rowsum(outcomes$y, rep(seq_along(subjects), rowsPerSubject))[, 1] > 0)
        interval <- outcomes$interval
        lastInterval <- max(outcomes$interval)
        event <- outcomes$y
        if ("weights" %in% colnames(outcomes)) rowWeight <- outcomes$weights
        if ("offset" %in% colnames(outcomes)) rowOffset <- outcomes$offset
    }
    subjectId <- NULL
    if ("subjectId" %in% colnames(outcomes)) { # one per subject
        subjectId <- outcomes$subjectId[!duplicated(outcomes$rowId)]
        if (!implicitRows && any(outcomes$subjectId != rep(subjectId, rowsPerSubject))) {
            stop("subjectId must be constant within a rowId", call. = FALSE)
        }
    }

    piecesPerParent <- integer(0)
    firstRow <- NULL # each parent's first subject
    parentIds <- numeric(0)
    if (!is.null(parentCovariates)) {
        parentCovariates <- as.data.frame(parentCovariates)
        if (!all(c("parentId", "covariateId", "covariateValue") %in% colnames(parentCovariates))) {
            stop("parentCovariates needs columns parentId, covariateId and covariateValue", call. = FALSE)
        }
        if (!is.null(normalize)) {
            stop("normalize is not available with parentCovariates", call. = FALSE)
        }
        if (!"parentId" %in% colnames(outcomes)) {
            stop("parentCovariates need an outcome column parentId", call. = FALSE)
        }
        parentIdMessage <- "parentId must be given for every subject and be constant within a rowId"
        if (anyNA(outcomes$parentId)) stop(parentIdMessage, call. = FALSE)
        # (explicit rows: each row's parentId is compared with its subject's in the column's own type, so the column
        # is not copied as numbers)
        parentOf <- if (implicitRows) outcomes$parentId else
            outcomes$parentId[cumsum(rowsPerSubject) - rowsPerSubject + 1]
        if (!implicitRows && any(outcomes$parentId != rep(parentOf, rowsPerSubject))) {
            stop(parentIdMessage, call. = FALSE)
        }
        runs <- rle(as.numeric(parentOf))
        if (anyDuplicated(runs$values)) {
            stop("The subjects (rowIds) of a parentId must be consecutive", call. = FALSE)
        }
        piecesPerParent <- runs$lengths
        firstRow <- as.numeric(subjects[cumsum(runs$lengths) - runs$lengths + 1])
        parentCovariates$covariateId <- as.numeric(parentCovariates$covariateId)
        parentIndex <- .parentIndex(parentCovariates$parentId, runs$values) # (each value's row: firstRow[parentIndex])
        if (anyNA(parentIndex)) {
            if (!checkRowIds) stop("parentCovariates has parentIds that are not in outcomes", call. = FALSE)
            if (!quiet) writeLines("Removing parent covariate values with parentIds that are not in outcomes")
            parentCovariates <- parentCovariates[!is.na(parentIndex), , drop = FALSE]
            parentIndex <- parentIndex[!is.na(parentIndex)]
        }
        if (anyNA(parentCovariates$covariateId)) {
            stop("With parentCovariates, covariateIds cannot be NA", call. = FALSE)
        }
        parentIdCounts <- .distinctIdCounts(parentCovariates$covariateId) # (the loader below takes the counts)
        parentIds <- parentIdCounts$ids
        if (any(parentIds %in% as.numeric(unique(covariates$covariateId)))) {
            stop("A covariateId cannot be both in covariates and in parentCovariates", call. = FALSE)
        }
        if (!is.null(timeEffectMap) && !all(as.numeric(as.data.frame(timeEffectMap)$covariateId) %in% parentIds)) {
            stop("With parentCovariates, timeEffectMap can name only parent covariates: the covariates of the ",
                 "subjects enter as main effects", call. = FALSE)
        }
    }

    basisIds <- numeric(0)
    basis <- matrix(0, 0, 0)
    if (!is.null(timeBasis)) {
        timeBasis <- as.data.frame(timeBasis)
        if (!all(c("interval", "covariateId", "covariateValue") %in% colnames(timeBasis))) {
            stop("timeBasis needs columns interval, covariateId and covariateValue", call. = FALSE)
        }
        if (any(timeBasis$interval < 1 | timeBasis$interval != round(timeBasis$interval)) ||
            anyDuplicated(timeBasis[, c("interval", "covariateId")])) {
            stop("timeBasis intervals must be positive integers, with one value per interval and covariateId",
                 call. = FALSE)
        }
        basisIds <- sort(unique(timeBasis$covariateId))
        basis <- matrix(0, max(lastInterval, timeBasis$interval), length(basisIds))
        basis[cbind(timeBasis$interval, match(timeBasis$covariateId, basisIds))] <- timeBasis$covariateValue
    }

    if (checkRowIds && any(!covariates$rowId %in% subjects)) {
        if (!quiet) writeLines("Removing covariate values with rowIds that are not in outcomes")
        covariates <- covariates[covariates$rowId %in% subjects, , drop = FALSE]
    }
    if (!is.null(parentCovariates) && anyNA(covariates$covariateId)) {
        stop("With parentCovariates, covariateIds cannot be NA", call. = FALSE)
    }
    covariates <- covariates[order(covariates$covariateId, covariates$rowId), , drop = FALSE]
    covariateIds <- unique(covariates$covariateId)
    if (!is.null(parentCovariates)) { # (the parent values join the subjects' in the loader, below)
        covariateIds <- sort(unique(c(covariateIds, parentIds)))
        if (any(as.numeric(covariateIds) != trunc(as.numeric(covariateIds)))) { # (the loader reads ids as integers)
            stop("With parentCovariates, covariateIds must be whole numbers", call. = FALSE)
        }
    }

    interactions <- NULL
    if (!is.null(timeEffectMap)) {
        timeEffectMap <- as.data.frame(timeEffectMap)
        if (!all(c("covariateId", "timeCovariateId", "interactionId") %in% colnames(timeEffectMap))) {
            stop("timeEffectMap of plr models needs columns covariateId, timeCovariateId and interactionId",
                 call. = FALSE)
        }
        if (!all(timeEffectMap$covariateId %in% covariateIds) || !all(timeEffectMap$timeCovariateId %in% basisIds)) {
            stop("timeEffectMap names a covariate or a time-basis column that is not in the data", call. = FALSE)
        }
        timeEffectMap <- timeEffectMap[order(timeEffectMap$interactionId), , drop = FALSE]
        if (is.null(parentCovariates)) { # (with parents, the loader gives the values, below)
            # the covariates are sorted by covariateId: each one's values are a run (one pass, not one per interaction)
            runs <- rle(as.numeric(covariates$covariateId))
            last <- cumsum(runs$lengths)
            first <- last - runs$lengths + 1
            run <- match(as.numeric(timeEffectMap$covariateId), runs$values)
            interactions <- lapply(seq_len(nrow(timeEffectMap)), function(m) {
                rows <- first[run[m]]:last[run[m]]
                list(rowId = covariates$rowId[rows], covariateValue = covariates$covariateValue[rows])
            })
        }
    }
    allIds <- c(if (addIntercept) 0, covariateIds, basisIds, timeEffectMap$interactionId)
    if (anyDuplicated(allIds)) {
        stop("Covariate, time-basis and interaction ids must be distinct (and not 0 with an intercept)", call. = FALSE)
    }

    dataPtr <- createSqlCyclopsData(modelType = "plr", floatingPoint = floatingPoint)
    loadNewSqlCyclopsDataY(object = dataPtr, rowId = subjects, y = ySubject)
    if (addIntercept) {
        loadNewSqlCyclopsDataX(dataPtr, 0, NULL, NULL, name = "(Intercept)")
    }
    if (is.null(firstRow)) {
        loadNewSqlCyclopsDataMultipleX(object = dataPtr,
                                       covariateId = covariates$covariateId,
                                       rowId = covariates$rowId,
                                       covariateValue = covariates$covariateValue,
                                       name = covariateIds)
    } else if (length(covariateIds) > 0) { # the subjects' values and each parent value at its parent's first subject,
        # merged and loaded in one step (no merged columns in R: the parent values are most of the data)
        effectIds <- unique(as.numeric(timeEffectMap$covariateId))
        loaded <- .loadCyclopsDataParentCovariates(dataPtr, as.numeric(covariateIds), parentIds, parentIdCounts$counts,
                                                   as.numeric(covariates$rowId), as.numeric(covariates$covariateId),
                                                   as.numeric(covariates$covariateValue), firstRow, parentIndex,
                                                   parentCovariates$covariateId,
                                                   as.numeric(parentCovariates$covariateValue), effectIds)
        rm(parentIndex, parentCovariates)
        if (is.null(loaded$index)) {
            stop("parentCovariates has more than one value for a parentId and covariateId", call. = FALSE)
        }
        if (is.null(dataPtr$coefficientNames)) { # (as loadNewSqlCyclopsDataMultipleX() names the columns)
            dataPtr$coefficientNames <- as.character(c())
        }
        dataPtr$coefficientNames[loaded$index + seq_along(covariateIds)] <- as.character(covariateIds)
        interactions <- loaded$interactions[match(as.numeric(timeEffectMap$covariateId), effectIds)]
        rm(loaded)
    }
    for (id in basisIds) { # every subject (with parents, every parent): the time basis gives the values
        loadNewSqlCyclopsDataX(dataPtr, id, if (is.null(firstRow)) subjects else firstRow, NULL,
                               name = as.character(id))
    }
    for (m in seq_along(interactions)) { # the covariate's values: the time basis multiplies them
        loadNewSqlCyclopsDataX(dataPtr, timeEffectMap$interactionId[m], interactions[[m]]$rowId,
                               interactions[[m]]$covariateValue, name = as.character(timeEffectMap$interactionId[m]))
    }
    .loadCyclopsDataPooledRows(dataPtr, implicitRows, as.integer(rowsPerSubject), as.integer(interval),
                               as.integer(event), as.numeric(rowWeight), as.numeric(rowOffset),
                               as.numeric(subjectOffset), as.vector(basis), nrow(basis),
                               bit64::as.integer64(c(basisIds, timeEffectMap$interactionId)),
                               c(seq_along(basisIds), match(timeEffectMap$timeCovariateId, basisIds)),
                               link == "cloglog", as.integer(piecesPerParent),
                               bit64::as.integer64(if (is.null(firstRow)) numeric(0) else
                                   c(parentIds, basisIds, timeEffectMap$interactionId)))
    dataPtr$numberOfPooledRows <- sum(rowsPerSubject)
    dataPtr$numberOfPooledEvents <- if (implicitRows) sum(ySubject) else sum(event)
    dataPtr$pooledLink <- link
    if (!is.null(subjectId)) {
        .loadCyclopsDataSubjectId(dataPtr, bit64::as.integer64(subjectId))
    }

    if (!is.null(normalize)) {
        .normalizeCovariates(dataPtr, normalize)
    }
    if (implicitRows && "weights" %in% colnames(outcomes)) {
        dataPtr$weights <- outcomes$weights # one per subject; explicit rows carry theirs in the rows
    }
    dataPtr
}
