use na::{Complex, DMatrix, Matrix3, Matrix4, Schur};

#[test]
#[rustfmt::skip]
fn schur_simpl_mat3() {
    let m = Matrix3::new(-2.0, -4.0, 2.0,
                         -2.0,  1.0, 2.0,
                         4.0,  2.0, 5.0);

    let schur = m.schur();
    let (vecs, vals) = schur.unpack();

    assert!(relative_eq!(vecs * vals * vecs.transpose(), m, epsilon = 1.0e-7));
}

#[cfg(feature = "proptest-support")]
mod proptest_tests {
    macro_rules! gen_tests(
        ($module: ident, $scalar: expr, $scalar_type: ty) => {
            mod $module {
                use na::DMatrix;
                #[allow(unused_imports)]
                use crate::core::helper::{RandScalar, RandComplex};
                use crate::proptest::*;
                use proptest::{prop_assert, proptest};

                proptest! {
                    #[test]
                    fn schur(n in PROPTEST_MATRIX_DIM) {
                        let m  = DMatrix::<$scalar_type>::new_random(n, n).map(|e| e.0);
                        let (vecs, vals) = m.clone().schur().unpack();
                        prop_assert!(relative_eq!(&vecs * vals * vecs.adjoint(), m, epsilon = 1.0e-7));
                    }

                    #[test]
                    fn schur_static_mat2(m in matrix2_($scalar)) {
                        let (vecs, vals) = m.clone().schur().unpack();
                        prop_assert!(relative_eq!(vecs * vals * vecs.adjoint(), m, epsilon = 1.0e-7));
                    }

                    #[test]
                    fn schur_static_mat3(m in matrix3_($scalar)) {
                        let (vecs, vals) = m.clone().schur().unpack();
                        prop_assert!(relative_eq!(vecs * vals * vecs.adjoint(), m, epsilon = 1.0e-7));
                    }

                    #[test]
                    fn schur_static_mat4(m in matrix4_($scalar)) {
                        let (vecs, vals) = m.clone().schur().unpack();
                        prop_assert!(relative_eq!(vecs * vals * vecs.adjoint(), m, epsilon = 1.0e-7));
                    }
                }
            }
        }
    );

    gen_tests!(complex, complex_f64(), RandComplex<f64>);
    gen_tests!(f64, PROPTEST_F64, RandScalar<f64>);
}

#[test]
#[rustfmt::skip]
fn schur_static_mat4_fail() {
    let m = Matrix4::new(
         33.32699857679677,  46.794945978960044, -20.792148817005838,   84.73945485997737,
        -53.04896234480401,  -4.031523330630989,  19.022858300892366,   -93.2258351951158,
        -94.61793793643038,  -18.64216213611094,   88.32376703241675,  -99.30169870309795,
         90.62661897246733,   96.74200696130146,    34.7421322611369,   84.86773307198098);

    let (vecs, vals) = m.clone().schur().unpack();
    assert!(relative_eq!(vecs * vals * vecs.transpose(), m, epsilon = 1.0e-7))
}

#[test]
#[rustfmt::skip]
fn schur_static_mat4_fail2() {
    let m = Matrix4::new(
        14.623586538485966, 7.646156622760756, -52.11923331576265, -97.50030223503413,
        53.829398131426785, -33.40560799661168, 70.31168286972388, -81.25248138434173,
        27.932377940728202, 82.94220150938, -35.5898884705951, 67.56447552434219,
        55.66754906908682, -42.14328890569226, -20.684709585152206, -87.9456949841046);

    let (vecs, vals) = m.clone().schur().unpack();
    assert!(relative_eq!(vecs * vals * vecs.transpose(), m, epsilon = 1.0e-7))
}

#[test]
#[rustfmt::skip]
fn schur_static_mat3_fail() {
    let m = Matrix3::new(
        -21.58457553143394,   -67.3881542667948, -14.619829849784338,
        -7.525423104386547, -17.827350599642287,  11.297377444555849,
        38.080736654870464,  -84.27428302131528,  -95.88198590331922);

    let (vecs, vals) = m.clone().schur().unpack();
    assert!(relative_eq!(vecs * vals * vecs.transpose(), m, epsilon = 1.0e-7))
}

// Test proposed on the issue #176 of rulinalg.
#[test]
#[rustfmt::skip]
fn schur_singular() {
    let m = DMatrix::from_row_slice(24, 24, &[
        1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  0.0,  1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
        -1.0, -1.0, -1.0, -1.0, -1.0,  0.0,  1.0,  0.0,  0.0,  1.0,  1.0,  1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
        0.0,  0.0,  0.0,  0.0,  0.0, -1.0, -1.0, -1.0, -1.0,  0.0,  0.0,  0.0,  0.0,  1.0,  1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
        0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0, -1.0, -1.0, -1.0,  0.0,  0.0,  0.0,  0.0,  1.0,  1.0,  1.0,  1.0,  0.0,  0.0,  0.0,  0.0,
        0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,  0.0,  1.0,  1.0,  1.0,
        0.0, -4.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
        0.0,  0.0, -4.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
        0.0,  0.0,  0.0, -4.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
        0.0,  0.0,  0.0,  0.0, -4.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
        0.0,  0.0,  0.0,  0.0,  0.0, -4.0,  4.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
        0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  4.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
        0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  4.0,  0.0, -4.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
        0.0,  0.0,  0.0,  0.0,  0.0, -4.0,  0.0,  0.0,  0.0,  4.0,  0.0,  0.0,  0.0, -4.0,  0.0,  0.0,  4.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
        0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  4.0,  0.0,  0.0,  0.0, -4.0,  0.0,  0.0,  4.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
        0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0, -4.0,  4.0,  0.0,  0.0,  0.0, -4.0,  0.0,  0.0,  4.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
        0.0,  0.0,  0.0,  0.0,  0.0, -4.0,  0.0,  0.0,  0.0,  4.0,  0.0,  0.0,  0.0,  0.0, -4.0,  0.0,  4.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
        0.0,  0.0,  0.0,  0.0,  0.0, -4.0,  0.0,  0.0,  0.0,  4.0,  0.0,  0.0,  0.0,  0.0, -4.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
        0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  4.0,  0.0,  0.0,  0.0,  0.0, -4.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
        0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0, -4.0,  4.0,  0.0,  0.0,  0.0,  0.0, -4.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
        0.0,  0.0,  0.0,  0.0,  0.0, -4.0,  0.0,  0.0,  0.0,  4.0,  0.0,  0.0,  0.0,  0.0,  0.0, -4.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
        0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  4.0,  0.0,  0.0,  0.0,  0.0,  0.0, -4.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
        0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0, -4.0,  4.0,  0.0,  0.0,  0.0,  0.0,  0.0, -4.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
        0.0,  0.0,  0.0,  0.0,  0.0, -4.0,  0.0,  0.0,  0.0,  4.0,  0.0,  0.0,  0.0, -4.0,  0.0,  0.0,  0.0,  0.0,  4.0,  0.0,  0.0,  0.0,  0.0,  0.0,
        0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  4.0,  0.0,  0.0,  0.0, -4.0,  0.0,  0.0,  0.0,  0.0,  4.0,  0.0,  0.0,  0.0,  0.0,  0.0]);

    let (vecs, vals) = m.clone().schur().unpack();
    assert!(relative_eq!(&vecs * vals * vecs.transpose(), m, epsilon = 1.0e-7))
}

// Regression test for issue #1291
// where Schur hangs on a zero matrix due to a bad 0/0
#[test]
fn schur_zero() {
    // use max_niter as this hangs if the workaround isn't triggered
    let (q, t) = Schur::try_new(Matrix3::<f64>::zeros(), f64::EPSILON, 128)
        .unwrap()
        .unpack();
    assert!(q == Matrix3::<f64>::identity());
    assert!(t == Matrix3::<f64>::zeros())
}

// Stronger check of the fixture from #611: all roots, reconstruction and
// orthogonality, with a bounded iteration count.
#[test]
#[rustfmt::skip]
fn schur_issue_611_all_roots() {
    let a = Matrix4::<f64>::new(
        0.0, 0.0, 0.0, -0.8286,
        1.0, 0.0, 0.0,  0.0,
        0.0, 1.0, 0.0,  1.7094,
        0.0, 0.0, 1.0,  0.0,
    );
    // Characteristic polynomial x^4 - 1.7094 x^2 + 0.8286.
    let u = ((0.8286_f64.sqrt() + 1.7094 / 2.0) / 2.0).sqrt();
    let v = ((0.8286_f64.sqrt() - 1.7094 / 2.0) / 2.0).sqrt();
    let expected = [(u, v), (u, -v), (-u, v), (-u, -v)];
    let s = Schur::try_new(a, f64::EPSILON, 300).expect("issue #611 did not converge");
    let values = s.complex_eigenvalues();
    let mut used = [false; 4];
    for z in values.iter() {
        let i = expected
            .iter()
            .enumerate()
            .position(|(i, &(re, im))| !used[i] && (z.re - re).hypot(z.im - im) < 1e-12)
            .expect("unexpected eigenvalue");
        used[i] = true;
    }
    assert!(used.into_iter().all(|b| b));
    let (q, t) = s.unpack();
    assert!((a - q * t * q.transpose()).norm() / a.norm() < 1e-12);
    assert!((q.transpose() * q - Matrix4::identity()).norm() < 1e-12);
}

// Balanced 7x7 colleague matrix (Chebyshev-basis companion matrix) from a
// polynomial root-finding problem, as exact binary64 words. The reference
// values come from its rational characteristic polynomial, evaluated at
// 90 digits.
#[test]
#[rustfmt::skip]
fn schur_colleague_matrix_converges() {
    let bits: [u64; 49] = [
        0xbfb0095f36f9984e, 0x4000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
        0x3fcf57790344bfd3, 0x0000000000000000, 0x3ff0000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
        0xbf865a08c31ed97b, 0x3fd0000000000000, 0x0000000000000000, 0x3fe0000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
        0x3fc86ff40d2d28f9, 0x0000000000000000, 0x3fe0000000000000, 0x0000000000000000, 0x3fe0000000000000, 0x0000000000000000, 0x0000000000000000,
        0xbf8dd4ef2c962521, 0x0000000000000000, 0x0000000000000000, 0x3fe0000000000000, 0x0000000000000000, 0x3ff0000000000000, 0x0000000000000000,
        0xbfedf25fdbd4a2b9, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x3fd0000000000000, 0x0000000000000000, 0x3fe0000000000000,
        0xbf9063cf4a0301a9, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x3fe0000000000000, 0x0000000000000000,
    ];
    let expected: [(f64, f64); 7] = [
        (-0.0056289910265936377, 0.0),
        (-1.0608574286151042, -0.24988555931252318),
        (-1.0608574286151042, 0.24988555931252318),
        (1.0398460233063205, -0.26287174740897729),
        (1.0398460233063205, 0.26287174740897729),
        (-0.007495601349257407, 0.57753781800171122),
        (-0.007495601349257407, -0.57753781800171122),
    ];
    let matrix = DMatrix::from_row_slice(7, 7, &bits.map(f64::from_bits));
    let schur = Schur::try_new(matrix.clone(), f64::EPSILON, 300)
        .expect("Schur QR stagnated on a well-conditioned colleague matrix");

    let values = schur.complex_eigenvalues();
    assert_eq!(values.len(), expected.len());
    let mut used = [false; 7];
    for value in values.iter() {
        let matches: Vec<_> = expected
            .iter()
            .enumerate()
            .filter(|(i, (re, im))| !used[*i] && (value.re - re).hypot(value.im - im) < 1e-12)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(matches.len(), 1, "unexpected eigenvalue {value:?}");
        used[matches[0]] = true;
    }
    assert!(used.into_iter().all(|b| b));

    let (q, t) = schur.unpack();
    let relative_residual = (&matrix - &q * &t * q.transpose()).norm() / matrix.norm();
    let orthogonality = (q.transpose() * &q - DMatrix::identity(7, 7)).norm();
    assert!(relative_residual < 1e-12, "Schur residual {relative_residual}");
    assert!(orthogonality < 1e-12, "Schur orthogonality {orthogonality}");
    for i in 1usize..7 {
        for j in 0..i.saturating_sub(1) {
            assert!(t[(i, j)].abs() < 1e-12);
        }
    }
}

// Normal, scaled three-cycle plus an isolated unit eigenvalue. The unit
// eigenvalue prevents whole-matrix scaling from hiding the small block.
#[test]
fn schur_scaled_cycle_f32() {
    for exponent in [-32, -36, -40, -41, -42] {
        let s = 2.0_f32.powi(exponent);
        let a = Matrix4::new(
            0.0, 0.0, s, 0.0, s, 0.0, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        );
        let schur =
            Schur::try_new(a, f32::EPSILON, 500).expect("scaled normal cycle did not converge");
        let values = schur.complex_eigenvalues();
        let half = s * 0.5;
        let imag = half * 3.0_f32.sqrt();
        let expected = [(1.0, 0.0), (s, 0.0), (-half, imag), (-half, -imag)];
        let mut used = [false; 4];
        for z in values.iter() {
            let i = expected
                .iter()
                .enumerate()
                .position(|(i, &(re, im))| {
                    // Scale the error by the magnitude of the particular root,
                    // not by the largest eigenvalue of the entire matrix.
                    let tolerance = if i == 0 { 1e-5 } else { 5e-4 * s };
                    !used[i] && (z.re - re).hypot(z.im - im) <= tolerance
                })
                .expect("scaled cycle eigenvalue mismatch");
            used[i] = true;
        }
        assert!(used.into_iter().all(|b| b));
        let (q, t) = schur.unpack();
        assert!((q.transpose() * q - Matrix4::identity()).norm() < 1e-4);
        // Block-local reconstruction detects losing the small block entirely.
        let residual = a - q * t * q.transpose();
        assert!(residual.fixed_view::<3, 3>(0, 0).norm() < 5e-4 * s);
    }
}

#[test]
fn schur_scaled_cycle_complex32() {
    let s = 2.0_f32.powi(-41);
    // Genuine complex matrix: multiply the three-cycle by i. Its three
    // small eigenvalues are i times the three real-cycle eigenvalues.
    let z = Complex::new(0.0_f32, 0.0);
    let v = Complex::new(0.0, s);
    let a = Matrix4::new(
        z,
        z,
        v,
        z,
        v,
        z,
        z,
        z,
        z,
        v,
        z,
        z,
        z,
        z,
        z,
        Complex::new(1.0, 0.0),
    );
    let schur = Schur::try_new(a, f32::EPSILON, 500).expect("complex cycle did not converge");
    let values = schur
        .eigenvalues()
        .expect("complex Schur must be triangular");
    let expected = [
        Complex::new(1.0, 0.0),
        Complex::new(0.0, s),
        Complex::new(-s * 0.5 * 3.0_f32.sqrt(), -s * 0.5),
        Complex::new(s * 0.5 * 3.0_f32.sqrt(), -s * 0.5),
    ];
    let mut used = [false; 4];
    for actual in values.iter() {
        let i = expected
            .iter()
            .enumerate()
            .position(|(i, expected)| {
                let tolerance = if i == 0 { 1e-5 } else { 5e-4 * s };
                !used[i] && (*actual - *expected).norm() <= tolerance
            })
            .expect("complex scaled-cycle eigenvalue mismatch");
        used[i] = true;
    }
    assert!(used.into_iter().all(|b| b));
    let (q, t) = schur.unpack();
    assert!((q.adjoint() * q - Matrix4::identity()).norm() < 1e-4);
    let residual = a - q * t * q.adjoint();
    assert!(residual.fixed_view::<3, 3>(0, 0).norm() < 5e-4 * s);
}

// A normal three-cycle scaled by 2^-150 next to a unit eigenvalue. A
// global eps^2 deflation threshold would erase the small block.
#[test]
fn schur_local_small_normal_block_is_not_erased() {
    let s = 2.0_f64.powi(-150);
    let a = Matrix4::new(
        0.0, 0.0, s, 0.0, s, 0.0, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    );
    let schur = Schur::try_new(a, f64::EPSILON, 500).expect("small cycle did not converge");
    let values = schur.complex_eigenvalues();
    let expected = [
        (1.0, 0.0),
        (s, 0.0),
        (-s / 2.0, s * 3.0_f64.sqrt() / 2.0),
        (-s / 2.0, -s * 3.0_f64.sqrt() / 2.0),
    ];
    let mut used = [false; 4];
    for z in values.iter() {
        let i = expected
            .iter()
            .enumerate()
            .position(|(i, &(re, im))| {
                let scale = if i == 0 { 1.0 } else { s };
                !used[i] && ((z.re - re) / scale).hypot((z.im - im) / scale) < 1e-12
            })
            .expect("local block root lost");
        used[i] = true;
    }
    let (q, t) = schur.unpack();
    let r = a - q * t * q.transpose();
    assert!((r.fixed_view::<3, 3>(0, 0) / s).norm() < 1e-12);
}

// A subdiagonal entry of 2^-60 next to a repeated diagonal moves the
// eigenvalues by 2^-30. It must not be deflated.
#[test]
fn schur_small_subdiagonal_coupling_is_not_deflated() {
    let s = 2.0_f64.powi(-60);
    let a = Matrix3::new(1.0, 1.0, 0.0, s, 1.0, 0.0, 0.0, 0.0, 3.0);
    let schur = Schur::try_new(a, f64::EPSILON, 500).unwrap();
    let values = schur.complex_eigenvalues();
    let d = s.sqrt();
    for expected in [1.0 - d, 1.0 + d, 3.0] {
        assert!(
            values
                .iter()
                .any(|z| (z.re - expected).abs() < 1e-13 && z.im.abs() < 1e-13)
        );
    }
}
