/*
 * PooledRows.h
 *
 * Person-interval rows of pooled logistic regression ("plr"). A row of the data (of X, y and the
 * weights) is a subject; subject i has rows [rowStart[i], rowStart[i + 1]), one per interval at
 * risk. Explicit rows store each row's interval and outcome; implicit rows store only the first
 * interval of each subject, its rows being consecutive intervals, with the event (y of the subject)
 * in the last. The link is the logit or the complementary log-log. Time-basis columns and time x covariate interactions multiply a column's values in a
 * row by the time basis at the row's interval.
 *
 * Parents (convertToCyclopsData(parentCovariates =)): consecutive subjects may share a parent, and a parent column
 * stores each parent's value once, at the parent's first subject; the entry stands for every subject of that
 * parent. Every column with a time-basis column is then a parent column. The engine passes over a parent's rows (all
 * its subjects' at once), so with parents each row's subject, interval and outcome are stored here at load, once for
 * every engine that fits the data (cross-validation and bootstrap threads each clone the engine).
 */

#ifndef POOLEDROWS_H_
#define POOLEDROWS_H_

#include <cstdint>
#include <cstddef>
#include <utility>
#include <vector>

namespace bsccs {

struct PooledRows {
    bool loaded = false;
    bool implicitRows = false;
    bool cloglog = false;               // link: complementary log-log (else logit)
    std::vector<size_t> rowStart;       // subjects + 1
    std::vector<int> interval;          // explicit (implicit with parents too): 0-based interval of each row
    std::vector<char> event;            // explicit (implicit with parents too): outcome of each row
    std::vector<int> entry;             // implicit: 0-based first interval of each subject
    std::vector<double> rowWeight;      // empty, or one per row
    std::vector<double> rowOffset;      // empty, or one per row
    std::vector<double> subjectOffset;  // empty, or one per subject
    int intervals = 0;                  // rows of the time basis
    int basisColumns = 0;               // columns of the time basis
    std::vector<double> basis;          // intervals x basisColumns, by interval
    std::vector<std::pair<int64_t, int>> timeColumns; // covariate id -> its time-basis column
    std::vector<size_t> parentStart;    // empty (no parents), or parents + 1: parent p has subjects
                                        // [parentStart[p], parentStart[p + 1])
    std::vector<int> parentOf;          // empty, or one per subject: its parent
    std::vector<int> rowSubject;        // empty, or with parents one per row: its subject
    std::vector<int64_t> parentColumns; // ids of the columns stored once per parent, at its first subject

    size_t rows() const { return rowStart.empty() ? 0 : rowStart.back(); }

    bool hasParents() const { return !parentStart.empty(); }

    // the end of the subjects an entry of a parent column at subject i stands for
    size_t parentEnd(size_t i) const { return hasParents() ? parentStart[parentOf[i] + 1] : i + 1; }

    int intervalOf(size_t i, size_t r) const {
        return implicitRows ? entry[i] + static_cast<int>(r - rowStart[i]) : interval[r];
    }

    bool eventOf(size_t i, size_t r, double y) const {
        return implicitRows ? (y != 0.0 && r + 1 == rowStart[i + 1]) : event[r] != 0;
    }
};

} // namespace bsccs

#endif /* POOLEDROWS_H_ */
