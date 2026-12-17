// 2.62     Nov 10, 05  hyperparameter autosearch: observations weighted by inverse stddev
// 3.02     Sep 01, 11  watch for denormal or infinite limits during autosearch
// MAS      Jan 02, 15  changed first step direction if hyperparameter is very small

#define  _USE_MATH_DEFINES
#include <cmath>
#include <stdexcept>
#include <limits>
#include <iostream>

#include <Eigen/Dense>

//#include "tnt_array2d.h"
//#include "tnt_array2d_utils.h"
//#include "jama_lu.h"
//
//#include "logging.h"

#include "HParSearch.h"

//observations weighted by inverse stddev
QuadrCoefs QuadrLogFit( const map<double,UniModalSearch::MS> & y_by_x )
{
    QuadrCoefs ret;
    ret.c0 = ret.c1 = ret.c2 = numeric_limits<double>::quiet_NaN();
    unsigned n = y_by_x.size();
    if (n < 3) {
        return ret;
    }

    //prepare for case weights: inverse of stddev; beware of zero or non-finite stddev
    double minstddev = numeric_limits<double>::max();
    double t_sum = 0.0;
    const double y0 = y_by_x.begin()->second.m;
    double y_diff_sum = 0.0;
    for (map<double,UniModalSearch::MS>::const_iterator itr=y_by_x.begin(); itr!=y_by_x.end(); itr++) {
        if (!(itr->first > 0.0) || !std::isfinite(itr->first) || !std::isfinite(itr->second.m)) {
            return ret;
        }
        if (0 < itr->second.s && std::isfinite(itr->second.s) && itr->second.s < minstddev) {
            minstddev = itr->second.s;
        }
        t_sum += log( itr->first );
        y_diff_sum += itr->second.m - y0;
    }
    const double zeroadjust = minstddev < numeric_limits<double>::max() ? 100.0 / minstddev //non-zeroes present
        : 1.0; //all weights will be equal
    const double t_ref = t_sum / static_cast<double>(n);
    const double y_ref = y0 + y_diff_sum / static_cast<double>(n);

    // Center both log(x) and y and solve via rank-revealing weighted QR so identical y stays exact (c2 == 0)
    // and collinear log(x) is detected instead of producing spurious curvature from normal-equation cancellation.
    Eigen::VectorXd weights( n );
    double max_weight = 0.0;
    int i = 0;
    for (map<double,UniModalSearch::MS>::const_iterator itr=y_by_x.begin();
        itr!=y_by_x.end(); itr++, i++) {
        const double w = (itr->second.s > 0.0 && std::isfinite(itr->second.s)) ? (1.0 / itr->second.s) : zeroadjust;
        if (!(w > 0.0) || !std::isfinite(w)) {
            return ret;
        }
        weights(i) = w;
        if (w > max_weight) max_weight = w;
    }

    Eigen::MatrixXd A( n, 3 );
    Eigen::VectorXd b( n );
    i = 0;
    for (map<double,UniModalSearch::MS>::const_iterator itr=y_by_x.begin();
        itr!=y_by_x.end(); itr++, i++) {
        const double sw = std::sqrt(weights(i) / max_weight);
        const double u = log( itr->first ) - t_ref;
        A(i,0) = sw;
        A(i,1) = sw * u;
        A(i,2) = sw * u * u;
        b(i) = sw * (itr->second.m - y_ref);
    }

    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(A);
    if (qr.rank() < 3) {
        return ret;
    }
    const Eigen::Vector3d d = qr.solve(b);

    const double c2 = d(2);
    const double c1 = d(1) - 2.0 * d(2) * t_ref;
    const double c0 = y_ref + d(0) - d(1) * t_ref + d(2) * t_ref * t_ref;
    if (!std::isfinite(c0) || !std::isfinite(c1) || !std::isfinite(c2)) {
        return ret;
    }
    ret.c2 = c2;
    ret.c1 = c1;
    ret.c0 = c0;
    return ret;
}

StepValue UniModalSearch::step() //recommend: do/not next step, and the next x value
{
    StepValue ret(true,0,0);
    switch( y_by_x.size() ) {
    case 0: ret.second = 1; break;
    case 1:
        if (y_by_x.begin()->first < m_first_cut)
            ret.second = y_by_x.begin()->first * m_upstep;
        else
            ret.second = y_by_x.begin()->first / m_stdstep;
            //we divide here because step with more penalty is safer numerically
        break;
    case 2:
        if( better( y_by_x.begin()->second.m, y_by_x.rbegin()->second.m ) )
            ret.second = y_by_x.begin()->first / m_stdstep;
        else
            ret.second = y_by_x.rbegin()->first * m_upstep;
        break;
    default: // 3 or more
		if( y_by_x.begin()->first==best->first ) {  //max is at the left - move to the left
            ret.second = best->first / m_stdstep;
			if( !(best->first > numeric_limits<double>::denorm_min()) ) { //inf or nan
				ret.first = false;
			    ret.expected = best->second.m;
			}
		}else if( y_by_x.rbegin()->first==best->first ) { //max is at the right - move to the right
            ret.second = best->first * m_upstep;
			if( !(best->first < numeric_limits<double>::infinity()) ) { //inf or nan
				ret.first = false;
			    ret.expected = best->second.m;
			}
		}else { //max is 'bracketed'
            // m_local_fit: the best point and its two neighbours, as points far from the maximum (as the null
            // model) would tilt a fit to all of them
            const auto left_it = std::prev(best);
            const auto right_it = std::next(best);
            if( !better( best->second.m, left_it->second.m ) && !better( best->second.m, right_it->second.m ) ) {
                // Flat/tied bracket within m_tie: keep the best evaluated point
                return StepValue(false, best->first, best->second.m);
            }
            const double left_x = left_it->first;
            const double right_x = right_it->first;
            const double log_left = log( left_x );
            const double log_right = log( right_x );
            auto fitLocal = [&]() {
                return QuadrLogFit( map<double,UniModalSearch::MS>( left_it, std::next(right_it) ) );
            };
            auto validFit = [&]( const QuadrCoefs& c, double& log_argmax_out, double& next_x_out, double& expected_out ) {
                if( !std::isfinite(c.c0) || !std::isfinite(c.c1) || !std::isfinite(c.c2) || !(c.c2 < 0.0) ) {
                    return false;
                }
                const double la = - c.c1 / c.c2 / 2.0;
                if( !(la > log_left && la < log_right) ) {
                    return false;
                }
                const double nx = exp( la );
                if( !(nx > left_x && nx < right_x) ) { // avoid rounding onto an already-evaluated endpoint
                    return false;
                }
                const double em = - c.c1 * c.c1 / c.c2 / 4.0 + c.c0;
                if( !std::isfinite(em) ) {
                    return false;
                }
                log_argmax_out = la;
                next_x_out = nx;
                expected_out = em;
                return true;
            };
            QuadrCoefs coefs = m_local_fit ? fitLocal() : QuadrLogFit( y_by_x );
            double log_argmax = 0.0, next_x = 0.0, expected_max = 0.0;
            bool ok = validFit( coefs, log_argmax, next_x, expected_max );
            if( !m_local_fit && !ok ) {
                // Global fit tilted convex, degenerate, or outside the bracket: fall back to the local 3-point bracket
                coefs = fitLocal();
                ok = validFit( coefs, log_argmax, next_x, expected_max );
            }
            if( !ok ) {
                // Not concave or plateau/tie inside the bracket: keep the best evaluated point
                return StepValue(false, best->first, best->second.m);
            }

			double maxval = best->second.m;
            if( 0==maxval )  ret.first=false;
            else if( (expected_max-maxval)/fabs(maxval) < m_stop_by_y )  ret.first=false;
            else if( fabs(log_argmax-log(best->first)) < m_stop_by_x )  ret.first=false;

            ret.second = next_x;
            ret.expected = expected_max;
        }
    }
    return ret;
}

//void UniModalSearch::dump(std::ostream& stream) const {
//    int i = 0;
//    for (map<double,UniModalSearch::MS>::const_iterator itr=y_by_x.begin(); itr!=y_by_x.end();
//        itr++, i++) {
//    	stream << "search[ " << itr->first << " ] = " << itr->second << std::endl;
//    }
//}


std::ostream& operator<< (std::ostream& stream, const UniModalSearch& search) {
//	search.dump(stream);

    for (map<double,UniModalSearch::MS>::const_iterator itr=search.y_by_x.begin(); itr!=search.y_by_x.end();
        itr++) {
    	stream << "search[ " << itr->first << " ] = " << itr->second.m
    			<< "(" << itr->second.s << ")" << std::endl;
    }

	return stream;
}

#ifdef UNITTEST_
#include <iostream>
void main() {
    map<double,double> y_by_x;
    //example llkl.d001145.b prepared in R
    y_by_x[ 2.000000e+04 ] = -408.199;
    y_by_x[ 2.002884e+03 ] = -328.581;
    y_by_x[ 2.000000e+02 ] = -281.788;
    y_by_x[ 2.002884e+01 ] = -229.966;
    y_by_x[ 2.000000e+00 ] = -184.908;
    y_by_x[ 2.002884e-01 ] = -150.792;
    y_by_x[ 2.000000e-02 ] = -132.081;
    y_by_x[ 2.002884e-03 ] = -127.708;
    y_by_x[ 2.000000e-04 ] = -146.397;
    y_by_x[ 2.002884e-05 ] = -183.208;
    QuadrCoefs c = QuadrLogFit( y_by_x );
    //R results:
    // (Intercept)     logvar2      logvar
    // -171.030466   -1.186039  -12.662184
    cout<<"c0="<<c.c0<<"  c1="<<c.c1<<"  c2="<<c.c2<<endl;

    UniModalSearch s;
    for( map<double,double>::const_iterator itr=y_by_x.begin(); itr!=y_by_x.end(); itr++ )
        s.tried( itr->first, itr->second );
    //R result: 0.004805411
    cout<<"step="<<s.step().second<<endl;
}
#endif //UNITTEST_


/*
    Copyright (c) 2002, 2003, 2004, 2005, 2006, 2007, Rutgers University, New Brunswick, NJ, USA.

    Permission is hereby granted, free of charge, to any person obtaining
    a copy of this software and associated documentation files (the
    "Software"), to deal in the Software without restriction, including
    without limitation the rights to use, copy, modify, merge, publish,
    distribute, sublicense, and/or sell copies of the Software, and to
    permit persons to whom the Software is furnished to do so, subject to
    the following conditions:

    The above copyright notice and this permission notice shall be
    included in all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
    EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
    MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
    NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
    BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
    ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
    CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

    Except as contained in this notice, the name(s) of the above
    copyright holders, DIMACS, and the software authors shall not be used
    in advertising or otherwise to promote the sale, use or other
    dealings in this Software without prior written authorization.
*/
