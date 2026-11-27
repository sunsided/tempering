//! Three-component vector arithmetic on arrays.

use femto_core::Scalar;

/// A point or vector in space, `[x, y, z]`.
pub type Vec3<S> = [S; 3];

/// Returns `a + b`.
pub(crate) fn add<S: Scalar>(a: Vec3<S>, b: Vec3<S>) -> Vec3<S> {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Returns `a - b`.
pub(crate) fn sub<S: Scalar>(a: Vec3<S>, b: Vec3<S>) -> Vec3<S> {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Returns `factor * a`.
pub(crate) fn scale<S: Scalar>(a: Vec3<S>, factor: S) -> Vec3<S> {
    [a[0] * factor, a[1] * factor, a[2] * factor]
}

/// Returns `a . b`.
pub(crate) fn dot<S: Scalar>(a: Vec3<S>, b: Vec3<S>) -> S {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Returns `a x b`.
pub(crate) fn cross<S: Scalar>(a: Vec3<S>, b: Vec3<S>) -> Vec3<S> {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Returns the Euclidean length.
pub(crate) fn norm<S: Scalar>(a: Vec3<S>) -> S {
    dot(a, a).sqrt()
}

#[cfg(test)]
mod tests {
    use super::{add, cross, dot, norm, scale, sub};

    /// The helpers compute what their names say.
    #[test]
    fn arithmetic() {
        let a = [1.0, 2.0, 2.0];
        let b = [0.0, 1.0, 0.0];

        assert_eq!(add(a, b), [1.0, 3.0, 2.0]);
        assert_eq!(sub(a, b), [1.0, 1.0, 2.0]);
        assert_eq!(scale(a, 2.0), [2.0, 4.0, 4.0]);
        assert_eq!(dot(a, b), 2.0);
        assert_eq!(cross([1.0, 0.0, 0.0], b), [0.0, 0.0, 1.0]);
        assert_eq!(norm(a), 3.0);
    }
}
