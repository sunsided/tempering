//! [`AtlasDemo`]: the JavaScript interface of the demo.
//!
//! Numbers cross the boundary as `f64` and `u32`, which JavaScript represents natively;
//! `u64` would arrive as `BigInt` and make the page clumsier for no gain at these sizes.

use wasm_bindgen::prelude::*;

use crate::Demo;

/// The annealing demo as JavaScript sees it.
///
/// ```js
/// const demo = new AtlasDemo(2026, 2_000_000, 4);
/// function tick() {
///   const started = performance.now();
///   demo.advance();
///   demo.recordTime(performance.now() - started);
///   draw(demo.rects(false), demo.rects(true));
///   requestAnimationFrame(tick);
/// }
/// ```
#[wasm_bindgen]
pub struct AtlasDemo {
    /// The engine-neutral demo.
    demo: Demo,
    /// Reused buffer for [`rects`](Self::rects).
    buffer: Vec<u32>,
}

#[wasm_bindgen]
impl AtlasDemo {
    /// Creates the run of `steps` proposals for the instance of `seed`, with `target_ms`
    /// milliseconds of solver time per frame.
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
    /// Throws what the annealer reports.
    pub fn advance(&mut self) -> Result<(), JsError> {
        self.demo
            .advance()
            .map_err(|error| JsError::new(&format!("annealing failed: {error:?}")))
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

    /// Returns the current (`best == false`) or best layout, five values per rectangle:
    /// x, y, width, height, flags (1 overlapping, 2 overflowing, 4 rotated).
    pub fn rects(&mut self, best: bool) -> Vec<u32> {
        self.demo.rects(best, &mut self.buffer);
        self.buffer.clone()
    }

    /// Edge length of the atlas in pixels.
    #[wasm_bindgen(getter, js_name = atlasSize)]
    #[must_use]
    pub fn atlas_size(&self) -> u32 {
        atlas_session::ATLAS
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
        as_f64(self.demo.run().steps())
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

    /// Energy of the current layout.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn energy(&self) -> f64 {
        self.demo.telemetry().energy
    }

    /// Lowest energy found so far.
    #[wasm_bindgen(getter, js_name = bestEnergy)]
    #[must_use]
    pub fn best_energy(&self) -> f64 {
        self.demo.telemetry().best_energy
    }

    /// Temperature the next proposal is decided at.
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

    /// Work units the last frame spent.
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

    /// Share of the last frame's proposals that were accepted, from zero to one.
    #[wasm_bindgen(getter, js_name = frameAcceptance)]
    #[must_use]
    pub fn frame_acceptance(&self) -> f64 {
        self.demo
            .last_frame()
            .and_then(temper_san::live::Frame::acceptance_rate)
            .unwrap_or(0.0)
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

    /// Square pixels covered by more than one rectangle in the current layout.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn overlap(&self) -> f64 {
        as_f64(self.demo.summary().overlap)
    }

    /// Square pixels outside the atlas in the current layout.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn overflow(&self) -> f64 {
        as_f64(self.demo.summary().overflow)
    }

    /// Rectangle area over bounding area of the current layout, from zero to one.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn fill(&self) -> f64 {
        self.demo.summary().fill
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
