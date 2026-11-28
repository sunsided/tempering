//! [`BridgeDemo`]: the JavaScript interface of the demo.

use wasm_bindgen::prelude::*;

use crate::{Demo, joint_records, line_records};

/// The bridge demo as JavaScript sees it.
///
/// Counters cross the boundary as `f64`, which JavaScript represents natively.
#[wasm_bindgen]
pub struct BridgeDemo {
    /// The engine-neutral demo.
    demo: Demo,
    /// Reused buffer for the record arrays.
    buffer: Vec<f64>,
}

#[wasm_bindgen]
impl BridgeDemo {
    /// Creates the run of `steps` proposals with `seed`, with `target_ms` milliseconds of
    /// solver time per frame.
    ///
    /// # Errors
    ///
    /// Throws if `steps` is zero or `target_ms` is not positive.
    #[wasm_bindgen(constructor)]
    pub fn new(seed: u32, steps: u32, target_ms: f64) -> Result<Self, JsError> {
        let demo = Demo::new(u64::from(seed), u64::from(steps), target_ms / 1e3)
            .map_err(|error| JsError::new(&format!("cannot create the run: {error:?}")))?;

        Ok(Self {
            demo,
            buffer: Vec::new(),
        })
    }

    /// Spends one frame's budget on the run.
    ///
    /// # Errors
    ///
    /// Throws what the run reports.
    pub fn advance(&mut self) -> Result<(), JsError> {
        self.demo.advance().map_err(|error| {
            let detail = self
                .demo
                .run()
                .failure()
                .map_or_else(|| format!("{error:?}"), |failure| failure.to_string());

            JsError::new(&detail)
        })
    }

    /// Records that the last [`advance`](Self::advance) took `ms` milliseconds.
    #[wasm_bindgen(js_name = recordTime)]
    pub fn record_time(&mut self, ms: f64) {
        self.demo.record_time(ms / 1e3);
    }

    /// Changes the solver time per frame, in milliseconds. Ignores values that are not
    /// positive and finite.
    #[wasm_bindgen(js_name = setTargetMs)]
    pub fn set_target_ms(&mut self, ms: f64) {
        let _ = self.demo.set_target_seconds(ms / 1e3);
    }

    /// Returns the members of the current (`best == false`) or best design, twelve values
    /// each: x0, y0, x1, y1, dx0, dy0, dx1, dy1, area, stress, utilization, steel.
    pub fn lines(&mut self, best: bool) -> Vec<f64> {
        line_records(&self.drawing(best), &mut self.buffer);
        self.buffer.clone()
    }

    /// Returns the joints of the current or best design, six values each: x, y, dx, dy,
    /// load, flags (1 pin, 2 roller, 4 connected).
    pub fn joints(&mut self, best: bool) -> Vec<f64> {
        joint_records(&self.drawing(best), &mut self.buffer);
        self.buffer.clone()
    }

    /// Largest joint displacement of the current or best design, in meters.
    #[wasm_bindgen(js_name = peakDisplacement)]
    #[must_use]
    pub fn peak_displacement(&self, best: bool) -> f64 {
        self.drawing(best).peak_displacement
    }

    /// Number of proposals decided so far.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn step(&self) -> f64 {
        as_f64(self.demo.telemetry().step)
    }

    /// Total number of proposals of the run.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn steps(&self) -> f64 {
        as_f64(self.demo.run().settings().steps)
    }

    /// Share of the run done, from zero to one.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn progress(&self) -> f64 {
        self.demo.run().progress()
    }

    /// Whether the run is complete.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn complete(&self) -> bool {
        self.demo.telemetry().complete
    }

    /// Energy of the current design, in kilograms.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn energy(&self) -> f64 {
        self.demo.telemetry().energy
    }

    /// Lowest energy found so far, in kilograms.
    #[wasm_bindgen(getter, js_name = bestEnergy)]
    #[must_use]
    pub fn best_energy(&self) -> f64 {
        self.demo.telemetry().best_energy
    }

    /// Temperature the next proposal is decided at, in kilograms.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn temperature(&self) -> f64 {
        self.demo.telemetry().temperature.unwrap_or(0.0)
    }

    /// Number of accepted proposals so far.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn accepted(&self) -> f64 {
        as_f64(self.demo.telemetry().accepted)
    }

    /// Number of rejected proposals so far.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn rejected(&self) -> f64 {
        as_f64(self.demo.telemetry().rejected)
    }

    /// Conjugate gradient iterations of all FEM solves so far.
    #[wasm_bindgen(getter, js_name = femIterations)]
    #[must_use]
    pub fn fem_iterations(&self) -> f64 {
        as_f64(self.demo.telemetry().solver_iterations)
    }

    /// FEM solves so far, including trials that were rolled back.
    #[wasm_bindgen(getter, js_name = femSolves)]
    #[must_use]
    pub fn fem_solves(&self) -> f64 {
        as_f64(self.demo.run().figures().fem_solves)
    }

    /// Conjugate gradient iterations of the last frame.
    #[wasm_bindgen(getter, js_name = frameFemIterations)]
    #[must_use]
    pub fn frame_fem_iterations(&self) -> f64 {
        as_f64(
            self.demo
                .last_frame()
                .map_or(0, |frame| frame.solver_iterations),
        )
    }

    /// FEM solves of the last frame.
    #[wasm_bindgen(getter, js_name = frameFemSolves)]
    #[must_use]
    pub fn frame_fem_solves(&self) -> f64 {
        as_f64(
            self.demo
                .run()
                .last_frame()
                .map_or(0, |frame| frame.fem_solves),
        )
    }

    /// Work units (stiffness operator applications) the last frame spent.
    #[wasm_bindgen(getter, js_name = frameWorkUnits)]
    #[must_use]
    pub fn frame_work_units(&self) -> f64 {
        as_f64(
            self.demo
                .last_frame()
                .map_or(0, |frame| frame.spent.work_units),
        )
    }

    /// Proposals the last frame decided.
    #[wasm_bindgen(getter, js_name = frameProposals)]
    #[must_use]
    pub fn frame_proposals(&self) -> f64 {
        as_f64(
            self.demo
                .last_frame()
                .map_or(0, |frame| frame.accepted + frame.rejected),
        )
    }

    /// Time the last frame's solver work took, in milliseconds.
    #[wasm_bindgen(getter, js_name = frameMs)]
    #[must_use]
    pub fn frame_ms(&self) -> f64 {
        self.demo.last_seconds() * 1e3
    }

    /// Solver time per frame the pacer aims at, in milliseconds.
    #[wasm_bindgen(getter, js_name = targetMs)]
    #[must_use]
    pub fn target_ms(&self) -> f64 {
        self.demo.pacer().settings().target_seconds * 1e3
    }

    /// Mass of the current design, in kilograms.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn mass(&self) -> f64 {
        self.demo.run().figures().terms.mass
    }

    /// Compliance of the current design, in joules.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn compliance(&self) -> f64 {
        self.demo.run().figures().terms.compliance
    }

    /// Summed relative overstress of the current design.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn overstress(&self) -> f64 {
        self.demo.run().figures().terms.overstress
    }

    /// Connectivity defects of the current design.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn defects(&self) -> u32 {
        self.demo.run().figures().terms.defects
    }

    /// Members present in the current design.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn members(&self) -> u32 {
        u32::try_from(self.demo.run().figures().members).unwrap_or(u32::MAX)
    }
}

impl BridgeDemo {
    /// Returns the drawing of the current or best design.
    fn drawing(&self, best: bool) -> bridge_session::Drawing {
        if best {
            self.demo.run().best()
        } else {
            self.demo.run().current()
        }
    }
}

/// Converts a counter to `f64`, exact below 2^53.
fn as_f64(value: u64) -> f64 {
    #[expect(
        clippy::cast_precision_loss,
        reason = "demo counters stay far below 2^53"
    )]
    let converted = value as f64;

    converted
}
