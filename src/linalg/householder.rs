//! Construction of householder elementary reflections.

use crate::allocator::Allocator;
use crate::base::{DefaultAllocator, OMatrix, OVector, Unit, Vector};
use crate::dimension::Dim;
use crate::storage::StorageMut;
use approx::AbsDiffEq;
use num::{One, Zero};
use simba::scalar::{ComplexField, RealField};

use crate::geometry::Reflection;

// Scale using real components, not a squared complex modulus.
#[inline]
pub(crate) fn component_max<T: ComplexField>(x: &T) -> T::RealField {
    RealField::max(x.clone().real().abs(), x.clone().imaginary().abs())
}

/// Replaces `column` by the axis of the householder reflection that transforms `column` into
/// `(+/-|column|, 0, ..., 0)`.
///
/// The unit-length axis is output to `column`. Returns what would be the first component of
/// `column` after reflection and `false` if no reflection was necessary.
#[doc(hidden)]
#[inline(always)]
pub fn reflection_axis_mut<T: ComplexField, D: Dim, S: StorageMut<T, D>>(
    column: &mut Vector<T, D, S>,
) -> (T, bool) {
    let mut scale = T::RealField::one();
    let mut reflection_sq_norm = column.norm_squared();
    // Most reflections are comfortably within the normal exponent range.
    // Keep the original one-pass norm calculation for those cases.
    let safe = T::RealField::max_value().is_some_and(|max| {
        let eps = T::RealField::default_epsilon();
        let invmax = T::RealField::one() / max.clone();
        let floor = if eps.is_zero() { invmax } else { invmax / eps };
        let eight: T::RealField = crate::convert(8.0);
        reflection_sq_norm.is_finite()
            && !reflection_sq_norm.is_zero()
            && reflection_sq_norm >= floor
            && reflection_sq_norm <= max / eight
    });
    if !safe {
        scale = column.iter().fold(T::RealField::zero(), |a, x| {
            RealField::max(a, component_max(x))
        });
        if scale.is_zero() {
            return (T::zero(), false);
        }
        // Work on a unit-scale vector when the original squared norm or
        // subsequent normalization could underflow or overflow.
        column.unscale_mut(scale.clone());
        reflection_sq_norm = column.norm_squared();
    }
    let reflection_norm = reflection_sq_norm.clone().sqrt();
    let (modulus, sign) = column[0].clone().to_exp();
    let signed_norm = sign.scale(reflection_norm.clone());
    let factor = (reflection_sq_norm + modulus * reflection_norm) * crate::convert(2.0);
    column[0] += signed_norm.clone();
    column.unscale_mut(factor.sqrt());

    // Normalize again, making sure the vector is unit-sized.
    // If `factor` had a very small value, the first normalization
    // (dividing by `factor.sqrt()`) might end up with a slightly
    // non-unit vector (especially when using 32-bits float).
    // Decompositions strongly rely on that unit-vector property,
    // so we run a second normalization (that is much more numerically
    // stable since the norm is close to 1) to ensure it has a unit
    // size.
    let _ = column.normalize_mut();
    // Only the reflection direction is scaled. The returned leading entry
    // must have its original magnitude for Hessenberg and bulge chasing.
    (-signed_norm.scale(scale), true)
}

/// Uses an householder reflection to zero out the `icol`-th column, starting with the `shift + 1`-th
/// subdiagonal element.
///
/// Returns the signed norm of the column.
#[doc(hidden)]
#[must_use]
pub fn clear_column_unchecked<T: ComplexField, R: Dim, C: Dim>(
    matrix: &mut OMatrix<T, R, C>,
    icol: usize,
    shift: usize,
    bilateral: Option<&mut OVector<T, R>>,
) -> T
where
    DefaultAllocator: Allocator<R, C> + Allocator<R>,
{
    let (mut left, mut right) = matrix.columns_range_pair_mut(icol, icol + 1..);
    let mut axis = left.rows_range_mut(icol + shift..);

    let (reflection_norm, not_zero) = reflection_axis_mut(&mut axis);

    if not_zero {
        let refl = Reflection::new(Unit::new_unchecked(axis), T::zero());
        let sign = reflection_norm.clone().signum();
        if let Some(work) = bilateral {
            refl.reflect_rows_with_sign(&mut right, work, sign.clone());
        }
        refl.reflect_with_sign(&mut right.rows_range_mut(icol + shift..), sign.conjugate());
    }

    reflection_norm
}

/// Uses an householder reflection to zero out the `irow`-th row, ending before the `shift + 1`-th
/// superdiagonal element.
///
/// Returns the signed norm of the column.
#[doc(hidden)]
#[must_use]
pub fn clear_row_unchecked<T: ComplexField, R: Dim, C: Dim>(
    matrix: &mut OMatrix<T, R, C>,
    axis_packed: &mut OVector<T, C>,
    work: &mut OVector<T, R>,
    irow: usize,
    shift: usize,
) -> T
where
    DefaultAllocator: Allocator<R, C> + Allocator<R> + Allocator<C>,
{
    let (mut top, mut bottom) = matrix.rows_range_pair_mut(irow, irow + 1..);
    let mut axis = axis_packed.rows_range_mut(irow + shift..);
    axis.tr_copy_from(&top.columns_range(irow + shift..));

    let (reflection_norm, not_zero) = reflection_axis_mut(&mut axis);
    axis.conjugate_mut(); // So that reflect_rows actually cancels the first row.

    if not_zero {
        let refl = Reflection::new(Unit::new_unchecked(axis), T::zero());
        refl.reflect_rows_with_sign(
            &mut bottom.columns_range_mut(irow + shift..),
            &mut work.rows_range_mut(irow + 1..),
            reflection_norm.clone().signum().conjugate(),
        );
        top.columns_range_mut(irow + shift..)
            .tr_copy_from(refl.axis());
    } else {
        top.columns_range_mut(irow + shift..).tr_copy_from(&axis);
    }

    reflection_norm
}

/// Computes the orthogonal transformation described by the elementary reflector axii stored on
/// the lower-diagonal element of the given matrix.
/// matrices.
#[doc(hidden)]
pub fn assemble_q<T: ComplexField, D: Dim>(m: &OMatrix<T, D, D>, signs: &[T]) -> OMatrix<T, D, D>
where
    DefaultAllocator: Allocator<D, D>,
{
    assert!(m.is_square());
    let dim = m.shape_generic().0;

    // NOTE: we could build the identity matrix and call p_mult on it.
    // Instead we don't so that we take in account the matrix sparseness.
    let mut res = OMatrix::identity_generic(dim, dim);

    for i in (0..dim.value() - 1).rev() {
        let axis = m.view_range(i + 1.., i);
        let refl = Reflection::new(Unit::new_unchecked(axis), T::zero());

        let mut res_rows = res.view_range_mut(i + 1.., i..);
        refl.reflect_with_sign(&mut res_rows, signs[i].clone().signum());
    }

    res
}
