//! Flat `f64` records of a drawing, for a typed array on the JavaScript side.

use bridge_session::Drawing;

/// Values per member in [`line_records`]: x0, y0, x1, y1 (meters), dx0, dy0, dx1, dy1
/// (displacements in meters), area (square meters), stress (pascals, positive in tension),
/// utilization, steel (1 or 0).
pub const LINE_FIELDS: usize = 12;

/// Values per joint in [`joint_records`]: x, y, dx, dy (meters), load (newtons, downward),
/// flags (1 pin, 2 roller, 4 connected).
pub const JOINT_FIELDS: usize = 6;

/// Writes the members of `drawing` into `out`, replacing its contents.
pub fn line_records(drawing: &Drawing, out: &mut Vec<f64>) {
    out.clear();

    for line in &drawing.lines {
        let [[x0, y0], [x1, y1]] = line.ends;
        let [[dx0, dy0], [dx1, dy1]] = line.displacements;
        let steel = if line.steel { 1.0 } else { 0.0 };

        out.extend_from_slice(&[
            x0,
            y0,
            x1,
            y1,
            dx0,
            dy0,
            dx1,
            dy1,
            line.area,
            line.stress,
            line.utilization,
            steel,
        ]);
    }
}

/// Writes the joints of `drawing` into `out`, replacing its contents.
pub fn joint_records(drawing: &Drawing, out: &mut Vec<f64>) {
    out.clear();

    for joint in &drawing.joints {
        let [x, y] = joint.position;
        let [dx, dy] = joint.displacement;
        let flags = flag(joint.pin, 1.0) + flag(joint.roller, 2.0) + flag(joint.connected, 4.0);

        out.extend_from_slice(&[x, y, dx, dy, joint.load, flags]);
    }
}

/// Returns `value` if `set`, otherwise zero.
const fn flag(set: bool, value: f64) -> f64 {
    if set { value } else { 0.0 }
}
