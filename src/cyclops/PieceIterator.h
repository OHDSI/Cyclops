/*
 * PieceIterator.h
 *
 * Column j of X by subject, for pooled logistic regression with parents (PooledRows.h): an entry of a parent column,
 * stored at its parent's first subject, is visited at each subject of that parent, with its value. Without parents
 * (nullptr) it walks the column as GenericIterator does.
 */

#ifndef PIECEITERATOR_H_
#define PIECEITERATOR_H_

#include <cstddef>

#include "Iterators.h"
#include "PooledRows.h"

namespace bsccs {

template <typename RealType>
class PieceIterator {
public:
    PieceIterator(const CompressedDataMatrix<RealType>& X, int j, const PooledRows* parents /* nullptr: not a parent column */)
        : it(X, j), pooled(parents) { start(); }

    PieceIterator& operator++() {
        if (++i == end) {
            ++it;
            start();
        }
        return *this;
    }

    operator bool() const { return it; }

    int index() const { return static_cast<int>(i); }

    RealType value() const { return it.value(); }

private:
    void start() {
        if (it) {
            i = static_cast<size_t>(it.index());
            end = pooled ? pooled->parentEnd(i) : i + 1;
        }
    }

    GenericIterator<RealType> it;
    const PooledRows* pooled;
    size_t i = 0, end = 0;
};

} // namespace bsccs

#endif /* PIECEITERATOR_H_ */
