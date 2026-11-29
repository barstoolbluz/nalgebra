use na::DMatrix;

// The Householder reflector is shared by QR, Hessenberg and bidiagonal
// decompositions. Its squared norm must not underflow or overflow for
// representable columns.
#[test]
fn qr_reflectors_keep_representable_small_and_large_norms() {
    for exponent in [-900, -600, 600, 900] {
        let s = 2.0_f64.powi(exponent);
        let a = DMatrix::from_row_slice(3, 2, &[s, 2.0 * s, -s, s, 2.0 * s, -s]);
        let (q, r) = a.clone().qr().unpack();
        assert!(q.iter().all(|x| x.is_finite()));
        assert!(r.iter().all(|x| x.is_finite()));
        assert!((q.transpose() * &q - DMatrix::identity(2, 2)).norm() < 1e-12);
        // Rescale before taking norms: the check itself must not underflow.
        assert!((a / s - &q * (r / s)).norm() < 1e-12);
    }
}
