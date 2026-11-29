#![allow(clippy::suspicious_operation_groupings)]
#[cfg(feature = "serde-serialize-no-std")]
use serde::{Deserialize, Serialize};

use approx::AbsDiffEq;
use num_complex::Complex as NumComplex;
use num_traits::identities::{One, Zero};
use simba::scalar::{ComplexField, RealField};
use std::cmp;

use crate::allocator::Allocator;
use crate::base::dimension::{Const, Dim, DimDiff, DimSub, Dyn, U1, U2};
use crate::base::storage::Storage;
use crate::base::{DefaultAllocator, OMatrix, OVector, SquareMatrix, Unit, Vector2, Vector3};

use crate::geometry::Reflection;
use crate::linalg::Hessenberg;
use crate::linalg::givens::GivensRotation;
use crate::linalg::householder;
use crate::{Matrix, UninitVector};
use std::mem::MaybeUninit;

/// Schur decomposition of a square matrix.
///
/// If this is a real matrix, this will be a `RealField` Schur decomposition.
#[cfg_attr(feature = "serde-serialize-no-std", derive(Serialize, Deserialize))]
#[cfg_attr(
    feature = "serde-serialize-no-std",
    serde(bound(serialize = "DefaultAllocator: Allocator<D, D>,
         OMatrix<T, D, D>: Serialize"))
)]
#[cfg_attr(
    feature = "serde-serialize-no-std",
    serde(bound(deserialize = "DefaultAllocator: Allocator<D, D>,
         OMatrix<T, D, D>: Deserialize<'de>"))
)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[derive(Clone, Debug)]
pub struct Schur<T: ComplexField, D: Dim>
where
    DefaultAllocator: Allocator<D, D>,
{
    q: OMatrix<T, D, D>,
    t: OMatrix<T, D, D>,
}

impl<T: ComplexField, D: Dim> Copy for Schur<T, D>
where
    DefaultAllocator: Allocator<D, D>,
    OMatrix<T, D, D>: Copy,
{
}

impl<T: ComplexField, D: Dim> Schur<T, D>
where
    D: DimSub<U1>, // For Hessenberg.
    DefaultAllocator:
        Allocator<D, DimDiff<D, U1>> + Allocator<DimDiff<D, U1>> + Allocator<D, D> + Allocator<D>,
{
    /// Computes the Schur decomposition of a square matrix.
    pub fn new(m: OMatrix<T, D, D>) -> Self {
        Self::try_new(m, T::RealField::default_epsilon(), 0).unwrap()
    }

    /// Attempts to compute the Schur decomposition of a square matrix.
    ///
    /// If only eigenvalues are needed, it is more efficient to call the matrix method
    /// `.eigenvalues()` instead.
    ///
    /// # Arguments
    ///
    /// * `eps`       − tolerance used to determine when a value converged to 0.
    /// * `max_niter` − maximum total number of iterations performed by the algorithm. If this
    ///   number of iteration is exceeded, `None` is returned. If `niter == 0`, then the algorithm
    ///   continues indefinitely until convergence.
    pub fn try_new(m: OMatrix<T, D, D>, eps: T::RealField, max_niter: usize) -> Option<Self> {
        let mut work = Matrix::zeros_generic(m.shape_generic().0, Const::<1>);

        Self::do_decompose(m, &mut work, eps, max_niter, true)
            .map(|(q, t)| Schur { q: q.unwrap(), t })
    }

    fn do_decompose(
        mut m: OMatrix<T, D, D>,
        work: &mut OVector<T, D>,
        eps: T::RealField,
        max_niter: usize,
        compute_q: bool,
    ) -> Option<(Option<OMatrix<T, D, D>>, OMatrix<T, D, D>)> {
        assert!(
            m.is_square(),
            "Unable to compute the eigenvectors and eigenvalues of a non-square matrix."
        );

        let dim = m.shape_generic().0;

        if !eps.is_finite() || eps < T::RealField::zero() || m.iter().any(|x| !x.is_finite()) {
            return None;
        }

        // Specialization would make this easier.
        if dim.value() == 0 {
            let vecs = Some(OMatrix::from_element_generic(dim, dim, T::zero()));
            let vals = OMatrix::from_element_generic(dim, dim, T::zero());
            return Some((vecs, vals));
        } else if dim.value() == 1 {
            if compute_q {
                let q = OMatrix::from_element_generic(dim, dim, T::one());
                return Some((Some(q), m));
            } else {
                return Some((None, m));
            }
        } else if dim.value() == 2 {
            return decompose_2x2(m, compute_q);
        }

        // Normalize only when required to leave headroom for the reduction
        // or when the entire matrix is tiny. Dividing every matrix by its
        // largest entry can erase isolated, representable small blocks.
        // A zero matrix is never scaled (see #1291).
        let amax = m.iter().fold(T::RealField::zero(), |a, x| {
            RealField::max(a, householder::component_max(x))
        });
        let mut scale = T::RealField::one();
        if let Some(max) = T::RealField::max_value() {
            let n: T::RealField = crate::convert(dim.value() as f64);
            let headroom: T::RealField = crate::convert(64.0);
            let limit = max.clone() / headroom / n.clone() / n;
            let low = (T::RealField::one() / max).sqrt();
            if amax > limit {
                scale = amax / limit;
            } else if !amax.is_zero() && amax < low {
                scale = amax;
            }
        }
        if scale != T::RealField::one() {
            // Fail explicitly if scaling would annihilate a nonzero entry.
            // This is preferable to claiming convergence to a different
            // matrix. It is not a guarantee of componentwise relative accuracy.
            for x in m.iter() {
                let y = x.clone().unscale(scale.clone());
                if !y.is_finite() || (!x.is_zero() && y.is_zero()) {
                    return None;
                }
            }
            m.unscale_mut(scale.clone());
        }

        let hess = Hessenberg::new_with_workspace(m, work);
        let mut q;
        let mut t;

        if compute_q {
            // TODO: could we work without unpacking? Using only the internal representation of
            // hessenberg decomposition.
            let (vecs, vals) = hess.unpack();
            q = Some(vecs);
            t = vals;
        } else {
            q = None;
            t = hess.unpack_h()
        }

        // Implicit double-shift QR method.
        let mut niter = 0;
        // Number of QR steps since the active window last shrank due to a deflation.
        let mut kdefl: usize = 0;
        // Apply Wilkinson's exceptional shift every kexsh stalled QR steps.
        let kexsh: usize = 10;
        // This is used by the exceptional shift algorithm as mentioned in
        // Wilkinson, J. H., & Reinsch, C. (1971).
        // Handbook for automatic computation (Vol. 2: Linear algebra)
        // P.373
        let exceptional_shift_a: T::RealField = crate::convert(0.75);
        let exceptional_shift_b: T::RealField = crate::convert(-0.4375);
        let (mut start, mut end) = Self::delimit_subproblem(&mut t, eps.clone(), dim.value() - 1);

        while end != start {
            if max_niter != 0 && niter == max_niter {
                return None;
            }
            niter += 1;
            let prev_start = start;
            let prev_end = end;
            let subdim = end - start + 1;

            if subdim > 2 {
                let m = end - 1;
                let n = end;

                let h11 = t[(start, start)].clone();
                let h12 = t[(start, start + 1)].clone();
                let h21 = t[(start + 1, start)].clone();
                let h22 = t[(start + 1, start + 1)].clone();
                let h32 = t[(start + 2, start + 1)].clone();

                // Express the shift block relative to the leading diagonal entry.
                // This avoids cancellation in H^2 - trace(S) H + det(S) I.
                let (dnn, dmm, hnm, hmn) = if kdefl != 0 && kdefl % kexsh == 0 {
                    let s = h21.clone().norm1() + h32.clone().norm1();
                    let delta = T::from_real(exceptional_shift_a.clone() * s.clone());
                    // When the implicit QR step stalls, replace the trailing 2x2 Wilkinson shift
                    // with the exceptional-shift coefficients from Wilkinson & Reinsch. This
                    // perturbs the bulge start enough to escape the non-convergent cycle.
                    // The shift is centered at h11 + delta; keep delta directly instead of
                    // adding and subtracting h11.
                    (
                        delta.clone(),
                        delta,
                        T::from_real(exceptional_shift_b.clone() * s.clone()),
                        T::from_real(s),
                    )
                } else {
                    (
                        t[(n, n)].clone() - h11.clone(),
                        t[(m, m)].clone() - h11.clone(),
                        t[(n, m)].clone(),
                        t[(m, n)].clone(),
                    )
                };

                // Only the direction of the first column of the shift
                // polynomial matters. Scale one factor of every product
                // before multiplying, then normalize the resulting direction
                // before reflection_axis_mut squares its norm. In particular,
                // an isolated small block in an f32 matrix may otherwise
                // produce a zero squared norm even with nonzero entries.
                let scale = RealField::max(
                    RealField::max(dnn.clone().norm1(), h21.clone().norm1()),
                    hnm.clone().norm1(),
                );
                let mut axis = if scale.is_zero() {
                    Vector3::zeros()
                } else {
                    let h21 = h21.unscale(scale.clone());
                    Vector3::new(
                        dnn.clone().unscale(scale.clone()) * dmm.clone() + h12 * h21.clone()
                            - hnm.unscale(scale) * hmn,
                        h21.clone() * (h22 - h11 - dnn - dmm),
                        h21 * h32,
                    )
                };
                let axis_scale = axis.camax();
                if !axis_scale.is_zero() {
                    axis.unscale_mut(axis_scale);
                }

                for k in start..n - 1 {
                    let (norm, not_zero) = householder::reflection_axis_mut(&mut axis);

                    if not_zero {
                        if k > start {
                            t[(k, k - 1)] = norm;
                            t[(k + 1, k - 1)] = T::zero();
                            t[(k + 2, k - 1)] = T::zero();
                        }

                        let refl = Reflection::new(Unit::new_unchecked(axis.clone()), T::zero());

                        {
                            let krows = cmp::min(k + 4, end + 1);
                            let mut work = work.rows_mut(0, krows);
                            refl.reflect(
                                &mut t.generic_view_mut((k, k), (Const::<3>, Dyn(dim.value() - k))),
                            );
                            refl.reflect_rows(
                                &mut t.generic_view_mut((0, k), (Dyn(krows), Const::<3>)),
                                &mut work,
                            );
                        }

                        if let Some(ref mut q) = q {
                            refl.reflect_rows(
                                &mut q.generic_view_mut((0, k), (dim, Const::<3>)),
                                work,
                            );
                        }
                    }

                    axis.x = t[(k + 1, k)].clone();
                    axis.y = t[(k + 2, k)].clone();

                    if k < n - 2 {
                        axis.z = t[(k + 3, k)].clone();
                    }
                }

                let mut axis = Vector2::new(axis.x.clone(), axis.y.clone());
                let (norm, not_zero) = householder::reflection_axis_mut(&mut axis);

                if not_zero {
                    let refl = Reflection::new(Unit::new_unchecked(axis), T::zero());

                    t[(m, m - 1)] = norm;
                    t[(n, m - 1)] = T::zero();

                    {
                        let mut work = work.rows_mut(0, end + 1);
                        refl.reflect(
                            &mut t.generic_view_mut((m, m), (Const::<2>, Dyn(dim.value() - m))),
                        );
                        refl.reflect_rows(
                            &mut t.generic_view_mut((0, m), (Dyn(end + 1), Const::<2>)),
                            &mut work,
                        );
                    }

                    if let Some(ref mut q) = q {
                        refl.reflect_rows(&mut q.generic_view_mut((0, m), (dim, Const::<2>)), work);
                    }
                }
            } else {
                // Decouple the 2x2 block if it has real eigenvalues.
                if let Some(rot) = compute_2x2_basis(&t.fixed_view::<2, 2>(start, start)) {
                    let inv_rot = rot.inverse();
                    inv_rot.rotate(
                        &mut t.generic_view_mut(
                            (start, start),
                            (Const::<2>, Dyn(dim.value() - start)),
                        ),
                    );
                    rot.rotate_rows(
                        &mut t.generic_view_mut((0, start), (Dyn(end + 1), Const::<2>)),
                    );
                    t[(end, start)] = T::zero();

                    if let Some(ref mut q) = q {
                        rot.rotate_rows(&mut q.generic_view_mut((0, start), (dim, Const::<2>)));
                    }
                }

                // Check if we reached the beginning of the matrix.
                if end > 2 {
                    end -= 2;
                } else {
                    break;
                }
            }

            let sub = Self::delimit_subproblem(&mut t, eps.clone(), end);

            start = sub.0;
            end = sub.1;
            if end != prev_end || start != prev_start {
                // A split or deflation changed the active window, so restart the stall counter.
                kdefl = 0;
            } else {
                // No deflation occurred: count another QR step toward an exceptional shift.
                kdefl += 1;
            }
        }

        t.scale_mut(scale);
        if t.iter().any(|x| !x.is_finite()) {
            return None;
        }

        Some((q, t))
    }

    /// Computes the eigenvalues of the decomposed matrix.
    fn do_eigenvalues(t: &OMatrix<T, D, D>, out: &mut OVector<T, D>) -> bool {
        let dim = t.nrows();
        let mut m = 0;

        while m + 1 < dim {
            let n = m + 1;

            if t[(n, m)].is_zero() {
                out[m] = t[(m, m)].clone();
                m += 1;
            } else {
                // Complex eigenvalue.
                return false;
            }
        }

        if m < dim {
            out[m] = t[(m, m)].clone();
        }

        true
    }

    /// Computes the complex eigenvalues of the decomposed matrix.
    fn do_complex_eigenvalues(t: &OMatrix<T, D, D>, out: &mut UninitVector<NumComplex<T>, D>)
    where
        T: RealField,
        DefaultAllocator: Allocator<D>,
    {
        let dim = t.nrows();
        let mut m = 0;

        while m + 1 < dim {
            let n = m + 1;

            if t[(n, m)].is_zero() {
                out[m] = MaybeUninit::new(NumComplex::new(t[(m, m)].clone(), T::zero()));
                m += 1;
            } else {
                // Solve the 2x2 eigenvalue subproblem.
                let ([hmm, hmn, hnm, hnn], block_scale) =
                    scaled_2x2_entries(&t.fixed_view::<2, 2>(m, m));
                let half_tra = half_sum(hmm.clone(), hnn.clone());
                let delta = half_sum(hmm, -hnn);
                let (discr, scale) = scaled_discriminant(delta, hnm, hmn);
                let sqrt_discr = if discr < T::zero() {
                    NumComplex::new(T::zero(), (-discr).sqrt() * scale)
                } else {
                    // A real discriminant may result from rounding a nearly
                    // repeated pair after the block has been rescaled.
                    NumComplex::new(discr.sqrt() * scale, T::zero())
                };
                let rescale = |z: NumComplex<T>| match &block_scale {
                    Some(s) => NumComplex::new(z.re * s.clone(), z.im * s.clone()),
                    None => z,
                };
                out[m] = MaybeUninit::new(rescale(
                    NumComplex::new(half_tra.clone(), T::zero()) + sqrt_discr.clone(),
                ));
                out[m + 1] =
                    MaybeUninit::new(rescale(NumComplex::new(half_tra, T::zero()) - sqrt_discr));

                m += 2;
            }
        }

        if m < dim {
            out[m] = MaybeUninit::new(NumComplex::new(t[(m, m)].clone(), T::zero()));
        }
    }

    // Local, conservative form of the Ahues--Tisseur product test. The
    // tolerance controls a relative perturbation, not an absolute eps^2
    // threshold on the globally scaled matrix. Compare geometric means to
    // avoid squaring tiny values (or multiplying large ones).
    fn can_deflate(t: &OMatrix<T, D, D>, eps: &T::RealField, j: usize, end: usize) -> bool {
        let sub = t[(j, j - 1)].clone().modulus();
        if sub.is_zero() {
            return true;
        }
        let a = t[(j - 1, j - 1)].clone();
        let d = t[(j, j)].clone();
        let mut u = a.clone().modulus();
        let mut v = d.clone().modulus();
        if u.is_zero() && v.is_zero() {
            if j >= 2 {
                u = t[(j - 1, j - 2)].clone().modulus();
            }
            if j < end {
                v = t[(j + 1, j)].clone().modulus();
            }
        }
        let local = RealField::max(u.clone(), v.clone());
        if local.is_zero()
            || sub > local
            || sub.clone() / local.clone() > eps.clone() * (u / local.clone() + v / local)
        {
            return false;
        }
        let superdiag = t[(j - 1, j)].clone().modulus();
        let diff = (a - d.clone()).modulus();
        let lhs = sub.sqrt() * superdiag.sqrt();
        let rhs = eps.clone().sqrt() * (d.modulus().sqrt() * diff.sqrt());
        lhs <= rhs
    }

    fn delimit_subproblem(t: &mut OMatrix<T, D, D>, eps: T::RealField, end: usize) -> (usize, usize)
    where
        D: DimSub<U1>,
        DefaultAllocator: Allocator<DimDiff<D, U1>>,
    {
        let mut n = end;
        while n > 0 && Self::can_deflate(t, &eps, n, end) {
            t[(n, n - 1)] = T::zero();
            n -= 1;
        }
        if n == 0 {
            return (0, 0);
        }
        let mut start = n - 1;
        while start > 0 {
            if Self::can_deflate(t, &eps, start, n) {
                t[(start, start - 1)] = T::zero();
                break;
            }
            start -= 1;
        }
        (start, n)
    }

    /// Retrieves the unitary matrix `Q` and the upper-quasitriangular matrix `T` such that the
    /// decomposed matrix equals `Q * T * Q.transpose()`.
    pub fn unpack(self) -> (OMatrix<T, D, D>, OMatrix<T, D, D>) {
        (self.q, self.t)
    }

    /// Computes the real eigenvalues of the decomposed matrix.
    ///
    /// Return `None` if some eigenvalues are complex.
    #[must_use]
    pub fn eigenvalues(&self) -> Option<OVector<T, D>> {
        let mut out = Matrix::zeros_generic(self.t.shape_generic().0, Const::<1>);
        if Self::do_eigenvalues(&self.t, &mut out) {
            Some(out)
        } else {
            None
        }
    }

    /// Computes the complex eigenvalues of the decomposed matrix.
    #[must_use]
    pub fn complex_eigenvalues(&self) -> OVector<NumComplex<T>, D>
    where
        T: RealField,
        DefaultAllocator: Allocator<D>,
    {
        let mut out = Matrix::uninit(self.t.shape_generic().0, Const::<1>);
        Self::do_complex_eigenvalues(&self.t, &mut out);
        // Safety: out has been fully initialized by do_complex_eigenvalues.
        unsafe { out.assume_init() }
    }
}

fn decompose_2x2<T: ComplexField, D: Dim>(
    mut m: OMatrix<T, D, D>,
    compute_q: bool,
) -> Option<(Option<OMatrix<T, D, D>>, OMatrix<T, D, D>)>
where
    DefaultAllocator: Allocator<D, D>,
{
    let dim = m.shape_generic().0;
    let mut q = None;
    match compute_2x2_basis(&m.fixed_view::<2, 2>(0, 0)) {
        Some(rot) => {
            let scale = tiny_2x2_scale(&m.fixed_view::<2, 2>(0, 0));
            if let Some(s) = &scale {
                m.unscale_mut(s.clone());
            }
            {
                let mut block = m.fixed_view_mut::<2, 2>(0, 0);
                let inv_rot = rot.inverse();
                inv_rot.rotate(&mut block);
                rot.rotate_rows(&mut block);
                block[(1, 0)] = T::zero();
            }
            if let Some(s) = scale {
                m.scale_mut(s);
            }

            if compute_q {
                // XXX: we have to build the matrix manually because
                // rot.to_rotation_matrix().unwrap() causes an ICE.
                let c = T::from_real(rot.c());
                q = Some(OMatrix::from_column_slice_generic(
                    dim,
                    dim,
                    &[c.clone(), rot.s(), -rot.s().conjugate(), c],
                ));
            }
        }
        None => {
            if compute_q {
                q = Some(OMatrix::identity_generic(dim, dim));
            }
        }
    };

    if !m.iter().all(|x| x.is_finite())
        || q.as_ref().is_some_and(|q| q.iter().any(|x| !x.is_finite()))
    {
        return None;
    }
    Some((q, m))
}

// Halve before addition/subtraction only when the unscaled operation
// overflows. The ordinary path preserves tiny, representable differences.
fn half_sum<T: ComplexField>(a: T, b: T) -> T {
    let sum = a.clone() + b.clone();
    let half: T::RealField = crate::convert(0.5);
    if sum.is_finite() {
        sum.scale(half)
    } else {
        a.scale(half.clone()) + b.scale(half)
    }
}

// Only normalize a uniformly tiny block. In particular, do not scale a
// heterogeneous block down by its largest entry: a small off-diagonal may
// be essential to its eigenvalues. A block is tiny when its largest
// component is below sqrt(1 / max_value).
fn tiny_2x2_scale<T: ComplexField, S: Storage<T, U2, U2>>(
    m: &SquareMatrix<T, U2, S>,
) -> Option<T::RealField> {
    let max = T::RealField::max_value()?;
    let low = (T::RealField::one() / max).sqrt();
    let amax = m.iter().fold(T::RealField::zero(), |a, x| {
        RealField::max(a, householder::component_max(x))
    });
    (!amax.is_zero() && amax < low).then_some(amax)
}

// Row-major entries in working coordinates, and the factor by which to
// multiply a computed eigenvalue to return to the original coordinates.
fn scaled_2x2_entries<T: ComplexField, S: Storage<T, U2, U2>>(
    m: &SquareMatrix<T, U2, S>,
) -> ([T; 4], Option<T::RealField>) {
    let mut entries = [
        m[(0, 0)].clone(),
        m[(0, 1)].clone(),
        m[(1, 0)].clone(),
        m[(1, 1)].clone(),
    ];
    let scale = tiny_2x2_scale(m);
    if let Some(s) = &scale {
        for x in &mut entries {
            *x = x.clone().unscale(s.clone());
        }
    }
    (entries, scale)
}

// Return a discriminant and a scale such that sqrt(discriminant) * scale
// equals sqrt(delta^2 + b*c). Keep the usual arithmetic when safe, and
// rescale each factor separately otherwise; b and c can have very different
// magnitudes even when their product is well within range.
fn scaled_discriminant<T: ComplexField>(delta: T, b: T, c: T) -> (T, T::RealField) {
    let bc = b.clone() * c.clone();
    let dd = delta.clone() * delta.clone();
    let discr = bc.clone() + dd.clone();
    let floor = T::RealField::max_value()
        .map(|max| {
            let invmax = T::RealField::one() / max;
            let eps = T::RealField::default_epsilon();
            if eps.is_zero() { invmax } else { invmax / eps }
        })
        .unwrap_or_else(T::RealField::zero);
    let safe_product = |p: &T, x: &T, y: &T| {
        p.is_finite()
            && (x.is_zero()
                || y.is_zero()
                || (!p.is_zero() && householder::component_max(p) >= floor))
    };
    if discr.is_finite() && safe_product(&bc, &b, &c) && safe_product(&dd, &delta, &delta) {
        return (discr, T::RealField::one());
    }
    let bm = householder::component_max(&b);
    let cm = householder::component_max(&c);
    let geo = bm.clone().sqrt() * cm.clone().sqrt();
    let scale = RealField::max(householder::component_max(&delta), geo.clone());
    if scale.is_zero() {
        return (T::zero(), T::RealField::one());
    }
    let prod = if bm.is_zero() || cm.is_zero() {
        T::zero()
    } else {
        let ratio = geo / scale.clone();
        (b.unscale(bm) * c.unscale(cm))
            .scale(ratio.clone())
            .scale(ratio)
    };
    let d = delta.unscale(scale.clone());
    (d.clone() * d + prod, scale)
}

// Compute x*y/z without first forming a potentially unrepresentable product.
// Try the ordinary divided-product path, then a geometric-scale fallback.
fn divided_product<T: ComplexField>(mut x: T, mut y: T, z: &T) -> Option<T> {
    if x.is_zero() || y.is_zero() {
        return Some(T::zero());
    }
    let scale = householder::component_max(z);
    if scale.is_zero() || !scale.is_finite() {
        return None;
    }
    let zn = z.clone().unscale(scale.clone());
    if householder::component_max(&x) < householder::component_max(&y) {
        std::mem::swap(&mut x, &mut y);
    }
    let floor = T::RealField::max_value()
        .map(|max| {
            let invmax = T::RealField::one() / max;
            let eps = T::RealField::default_epsilon();
            if eps.is_zero() { invmax } else { invmax / eps }
        })
        .unwrap_or_else(T::RealField::zero);
    for (a, b) in [(&x, &y), (&y, &x)] {
        let ratio = a.clone().unscale(scale.clone()) / zn.clone();
        let value = ratio.clone() * b.clone();
        if ratio.is_finite()
            && !ratio.is_zero()
            && householder::component_max(&ratio) >= floor
            && value.is_finite()
        {
            return Some(value);
        }
    }
    let xm = householder::component_max(&x);
    let ym = householder::component_max(&y);
    let factor = (xm.clone().sqrt() * ym.clone().sqrt()) / scale.sqrt();
    let value = ((x.unscale(xm) * y.unscale(ym)) / zn)
        .scale(factor.clone())
        .scale(factor);
    value.is_finite().then_some(value)
}

// A trace-minus-root subtraction can erase a small eigenvalue. The
// determinant divided by the larger eigenvalue avoids that cancellation
// when the determinant itself is well resolved. This does not guarantee
// high relative accuracy for an intrinsically ill-conditioned determinant.
fn refine_small_root<T: ComplexField>(a: T, b: T, c: T, d: T, large: &T, small: &T) -> Option<T> {
    let half: T::RealField = crate::convert(0.5);
    if !large.is_finite()
        || large.is_zero()
        || householder::component_max(small) >= householder::component_max(large) * half
    {
        return None;
    }
    let v = divided_product(a, d, large)? - divided_product(b, c, large)?;
    v.is_finite().then_some(v)
}

fn compute_2x2_eigvals<T: ComplexField, S: Storage<T, U2, U2>>(
    m: &SquareMatrix<T, U2, S>,
) -> Option<(T, T)> {
    if m[(0, 1)].is_zero() || m[(1, 0)].is_zero() {
        return Some((m[(0, 0)].clone(), m[(1, 1)].clone()));
    }
    // Form the half-trace and half-difference only after normalizing a
    // tiny block; either expression could otherwise round to zero.
    //
    // NOTE: this discriminant computation is more stable than the
    // one based on the trace and determinant: 0.25 * tra * tra - det
    // because it ensures positiveness for symmetric matrices.
    let ([a, b, c, d], block_scale) = scaled_2x2_entries(m);
    let delta = half_sum(a.clone(), -d.clone());
    let (discr, scale) = scaled_discriminant(delta, b.clone(), c.clone());
    discr.try_sqrt().map(|root| {
        let root = root.scale(scale);
        let h = half_sum(a.clone(), d.clone());
        let mut plus = h.clone() + root.clone();
        let mut minus = h - root;
        if householder::component_max(&plus) >= householder::component_max(&minus) {
            if let Some(v) = refine_small_root(a, b, c, d, &plus, &minus) {
                minus = v;
            }
        } else if let Some(v) = refine_small_root(a, b, c, d, &minus, &plus) {
            plus = v;
        }
        if let Some(s) = block_scale {
            (plus.scale(s.clone()), minus.scale(s))
        } else {
            (plus, minus)
        }
    })
}

// Computes the 2x2 transformation that upper-triangulates a block with
// eigenvalues representable by T. Use lambda-d in shifted coordinates to
// avoid subtracting two nearly equal large diagonal terms.
fn compute_2x2_basis<T: ComplexField, S: Storage<T, U2, U2>>(
    m: &SquareMatrix<T, U2, S>,
) -> Option<GivensRotation<T>> {
    if m[(1, 0)].is_zero() {
        return None;
    }
    let ([a, b, c, d], _) = scaled_2x2_entries(m);
    let delta = half_sum(a, -d);
    let (discr, scale) = scaled_discriminant(delta.clone(), b, c.clone());
    let root = discr.try_sqrt()?.scale(scale);
    let scale = RealField::max(
        RealField::max(
            householder::component_max(&delta),
            householder::component_max(&root),
        ),
        householder::component_max(&c),
    );
    let delta = delta.unscale(scale.clone());
    let root = root.unscale(scale.clone());
    let c = c.unscale(scale);
    let x1 = delta.clone() + root.clone();
    let x2 = delta - root;
    let x = if x1.clone().norm1() > x2.clone().norm1() {
        x1
    } else {
        x2
    };
    Some(GivensRotation::new(x, c).0)
}

impl<T: ComplexField, D: Dim, S: Storage<T, D, D>> SquareMatrix<T, D, S>
where
    D: DimSub<U1>, // For Hessenberg.
    DefaultAllocator:
        Allocator<D, DimDiff<D, U1>> + Allocator<DimDiff<D, U1>> + Allocator<D, D> + Allocator<D>,
{
    /// Computes the eigenvalues of this matrix.
    #[must_use]
    pub fn eigenvalues(&self) -> Option<OVector<T, D>> {
        self.try_eigenvalues(T::RealField::default_epsilon(), 0)
    }

    /// Attempts to compute eigenvalues without computing Schur vectors.
    ///
    /// Returns `None` on nonconvergence, nonfinite input or output, invalid
    /// tolerance, or when the eigenvalues cannot be represented by `T`
    /// (for example, non-real eigenvalues of a real matrix). A zero
    /// iteration budget means unlimited iteration, as in [`Schur::try_new`].
    #[must_use]
    pub fn try_eigenvalues(&self, eps: T::RealField, max_niter: usize) -> Option<OVector<T, D>> {
        assert!(
            self.is_square(),
            "Unable to compute eigenvalues of a non-square matrix."
        );

        let mut work = Matrix::zeros_generic(self.shape_generic().0, Const::<1>);

        if !eps.is_finite() || eps < T::RealField::zero() || self.iter().any(|x| !x.is_finite()) {
            return None;
        }

        // Special case for 2x2 matrices.
        if self.nrows() == 2 {
            // TODO: can we avoid this slicing
            // (which is needed here just to transform D to U2)?
            let me = self.fixed_view::<2, 2>(0, 0);
            return match compute_2x2_eigvals(&me) {
                Some((a, b)) if a.is_finite() && b.is_finite() => {
                    work[0] = a;
                    work[1] = b;
                    Some(work)
                }
                _ => None,
            };
        }

        // TODO: add balancing?
        let schur = Schur::do_decompose(self.clone_owned(), &mut work, eps, max_niter, false)?;

        if Schur::do_eigenvalues(&schur.1, &mut work) && work.iter().all(|x| x.is_finite()) {
            Some(work)
        } else {
            None
        }
    }

    /// Computes the eigenvalues of this matrix.
    ///
    /// # Panics
    ///
    /// Panics if the matrix has non-finite entries, or if its eigenvalues are
    /// not representable by `T`. Use [`Self::try_complex_eigenvalues`] to
    /// handle these cases.
    #[must_use]
    pub fn complex_eigenvalues(&self) -> OVector<NumComplex<T>, D>
    where
        T: RealField,
        DefaultAllocator: Allocator<D>,
    {
        self.try_complex_eigenvalues(T::default_epsilon(), 0)
            .unwrap()
    }

    /// Attempts to compute the complex eigenvalues without computing Schur vectors.
    ///
    /// For a finite square matrix, returns `None` if the Schur iteration does
    /// not converge within `max_niter` total iterations. As with
    /// [`Schur::try_new`], zero means no iteration limit. `eps` is the
    /// tolerance used to determine when an entry has converged to zero.
    /// Returns `None` for nonfinite input/output or invalid tolerance.
    /// A successful call returns an empty vector for an empty matrix.
    #[must_use]
    pub fn try_complex_eigenvalues(
        &self,
        eps: T,
        max_niter: usize,
    ) -> Option<OVector<NumComplex<T>, D>>
    where
        T: RealField,
        DefaultAllocator: Allocator<D>,
    {
        let dim = self.shape_generic().0;
        let mut work = Matrix::zeros_generic(dim, Const::<1>);
        // TODO: add balancing?
        let schur = Schur::do_decompose(self.clone_owned(), &mut work, eps, max_niter, false)?;
        let mut eig = Matrix::uninit(dim, Const::<1>);
        Schur::do_complex_eigenvalues(&schur.1, &mut eig);
        // Safety: eig has been fully initialized by do_complex_eigenvalues.
        let eig = unsafe { eig.assume_init() };
        eig.iter()
            .all(|x| x.re.is_finite() && x.im.is_finite())
            .then_some(eig)
    }
}
