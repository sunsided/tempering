//! game-toolkit app: the cup heating up, drawn as a temperature field with a history plot.
//!
//! The cup starts empty and cold. P pours the hot liquid, Space pauses, Up/Down double or
//! halve the simulated time per frame, R empties the cup again, F12 saves `screenshot.png`,
//! Escape quits. `--screenshot PATH` pours after half a second, saves one screenshot 45
//! simulated seconds later and quits, for checking the picture without a person at the
//! window.

mod draw;

use game_toolkit::prelude::*;
use toolkit_cup::{Region, Simulation};

/// Simulated seconds of one backward Euler step.
const STEP: f64 = 0.25;

/// Most steps per frame: 8 simulated seconds per frame.
const MAX_STEPS_PER_FRAME: u32 = 32;

/// Frame at which an unattended `--screenshot` run pours the liquid.
const POUR_FRAME: u32 = 30;

/// Frame at which an unattended `--screenshot` run saves the picture: 45 simulated seconds
/// after pouring.
const SCREENSHOT_FRAME: u32 = POUR_FRAME + 180;

/// The running demo.
struct App {
    /// The cup and its temperatures.
    simulation: Simulation,
    /// Mean temperatures over time, for the plot.
    history: draw::History,
    /// Backward Euler steps per frame; a power of two.
    steps_per_frame: u32,
    /// Whether the simulation is halted.
    paused: bool,
    /// Whether the liquid is in the cup. Until then nothing happens: the cup is cold.
    poured: bool,
    /// Conjugate gradient iterations of the last step.
    iterations: u32,
    /// Frames drawn so far.
    frames: u32,
    /// Where an unattended run saves its screenshot, if it is one.
    screenshot: Option<String>,
}

impl App {
    /// Steps the simulation for one frame and records the means.
    fn advance(&mut self) -> Result<()> {
        for _ in 0..self.steps_per_frame {
            self.iterations = self.simulation.step(STEP)?.iterations;
        }

        self.history.record(
            self.simulation.time(),
            self.simulation.mean_of(Region::Wall),
            self.simulation.mean_of(Region::Liquid),
        );

        Ok(())
    }

    /// Applies the key presses of this frame.
    fn handle_input(&mut self, ctx: &mut Context) -> Result<()> {
        let input = &ctx.input;

        if input.key_pressed(Key::Space) {
            self.paused = !self.paused;
        }

        if input.key_pressed(Key::ArrowUp) {
            self.steps_per_frame = (self.steps_per_frame * 2).min(MAX_STEPS_PER_FRAME);
        }

        if input.key_pressed(Key::ArrowDown) {
            self.steps_per_frame = (self.steps_per_frame / 2).max(1);
        }

        if input.key_pressed(Key::KeyP) && !self.poured {
            self.pour()?;
        }

        if input.key_pressed(Key::KeyR) {
            self.empty()?;
        }

        if input.key_pressed(Key::F12) {
            ctx.gfx.request_screenshot("screenshot.png");
        }

        if input.key_pressed(Key::Escape) {
            ctx.quit();
        }

        Ok(())
    }

    /// Pours the hot liquid into the cold cup: the clock starts.
    fn pour(&mut self) -> Result<()> {
        self.empty()?;
        self.poured = true;

        Ok(())
    }

    /// Empties the cup and lets it cool back down.
    fn empty(&mut self) -> Result<()> {
        self.simulation = Simulation::new()?;
        self.history = draw::History::default();
        self.poured = false;
        self.iterations = 0;

        Ok(())
    }

    /// Pours, saves the screenshot and quits at the frames of an unattended run.
    fn drive_unattended(&mut self, ctx: &mut Context) -> Result<()> {
        let Some(path) = &self.screenshot else {
            return Ok(());
        };

        if self.frames == POUR_FRAME {
            self.pour()?;
        } else if self.frames == SCREENSHOT_FRAME {
            ctx.gfx.request_screenshot(path.clone());
        } else if self.frames > SCREENSHOT_FRAME {
            ctx.quit();
        }

        Ok(())
    }
}

impl Game for App {
    fn init(_ctx: &mut Context) -> Result<Self> {
        let mut arguments = std::env::args().skip(1);
        let screenshot = match arguments.next().as_deref() {
            Some("--screenshot") => arguments.next(),
            _ => None,
        };

        Ok(Self {
            simulation: Simulation::new()?,
            history: draw::History::default(),
            steps_per_frame: 1,
            paused: false,
            poured: false,
            iterations: 0,
            frames: 0,
            screenshot,
        })
    }

    fn update(&mut self, ctx: &mut Context, _dt: f32) {
        if let Err(error) = self
            .handle_input(ctx)
            .and_then(|()| self.drive_unattended(ctx))
        {
            eprintln!("{error}");
            ctx.quit();
        }

        if self.poured
            && !self.paused
            && let Err(error) = self.advance()
        {
            eprintln!("the heat solve failed: {error}");
            self.paused = true;
        }

        self.frames += 1;
    }

    fn render(&mut self, ctx: &mut Context, frame: &mut Frame) {
        let (width, height) = ctx.gfx.size();
        let mut painter = frame.painter(&mut ctx.gfx);
        let status = draw::Status {
            seconds_per_frame: f64::from(self.steps_per_frame) * STEP,
            iterations: self.iterations,
            paused: self.paused,
            poured: self.poured,
        };

        draw::scene(
            &mut painter,
            [f64::from(width), f64::from(height)].map(draw::narrow),
            &self.simulation,
            &self.history,
            &status,
        );
    }
}

fn main() -> Result<()> {
    run::<App>(AppConfig {
        title: "toolkit-cup: a cold cup, a hot drink".into(),
        width: 1400,
        height: 700,
        ..Default::default()
    })
}
