//! game-toolkit app: a vehicle crossing a steel truss bridge, every bar coloured by its
//! stress, and the gusset plate of one joint as a stress field.
//!
//! The vehicle drives back and forth by itself; holding the left mouse button over the
//! bridge drags it instead. Clicking a joint shows its gusset plate. Space pauses the
//! vehicle, Tab moves to the next joint, F12 saves `screenshot.png`, Escape quits.
//! `--screenshot PATH` saves one screenshot after two seconds and quits, for checking the
//! picture without a person at the window.

mod draw;

use game_toolkit::prelude::*;
use toolkit_bridge::traffic::span;
use toolkit_bridge::{Gusset, PlateStress, Traffic};
use truss_bridge::layout::{NODES, node};

/// Speed of the vehicle when it drives by itself, in meters per second.
const SPEED: f64 = 1.5;

/// Frame at which an unattended `--screenshot` run saves the picture.
const SCREENSHOT_FRAME: u32 = 120;

/// The running demo.
struct App {
    /// The truss with the vehicle on it.
    traffic: Traffic,
    /// The plate model, loaded by the selected joint.
    gusset: Gusset,
    /// The plate's stresses under the current forces of the selected joint.
    plate: PlateStress,
    /// The joint whose plate is shown.
    joint: usize,
    /// Direction the vehicle drives in: `1.0` to the right, `-1.0` to the left.
    heading: f64,
    /// Whether the vehicle stands still.
    paused: bool,
    /// Frames drawn so far.
    frames: u32,
    /// Where an unattended run saves its screenshot, if it is one.
    screenshot: Option<String>,
}

impl App {
    /// Moves the vehicle by one frame of `dt` seconds, bouncing at the ends of the deck.
    fn drive(&mut self, dt: f64) -> Result<()> {
        let mut position = self.traffic.vehicle() + self.heading * SPEED * dt;

        if !(0.0..=span()).contains(&position) {
            self.heading = -self.heading;
            position = position.clamp(0.0, span());
        }

        self.place(position)
    }

    /// Puts the vehicle at `position` and solves the truss and the selected plate.
    fn place(&mut self, position: f64) -> Result<()> {
        self.traffic.place_vehicle(position)?;
        self.plate = self.gusset.analyze(&self.traffic.joint_loads(self.joint))?;

        Ok(())
    }

    /// Applies the keys and the mouse of this frame; returns whether the user moved the
    /// vehicle by hand.
    fn handle_input(&mut self, ctx: &mut Context) -> Result<bool> {
        let input = &ctx.input;
        let (x, y) = input.mouse_pos();
        let layout = draw::Layout::new();

        if input.key_pressed(Key::Space) {
            self.paused = !self.paused;
        }

        if input.key_pressed(Key::Tab) {
            self.select((self.joint + 1) % NODES)?;
        }

        if input.mouse_pressed(MouseButton::Left)
            && let Some(joint) = layout.joint_at([x, y])
        {
            self.select(joint)?;
        } else if input.mouse_held(MouseButton::Left)
            && let Some(position) = layout.deck_position_at([x, y])
        {
            self.place(position)?;
            return Ok(true);
        }

        if input.key_pressed(Key::F12) {
            ctx.gfx.request_screenshot("screenshot.png");
        }

        if input.key_pressed(Key::Escape) {
            ctx.quit();
        }

        Ok(false)
    }

    /// Shows the plate of `joint`.
    fn select(&mut self, joint: usize) -> Result<()> {
        self.joint = joint;
        self.place(self.traffic.vehicle())
    }

    /// Saves the screenshot and quits at the frames of an unattended run.
    fn drive_unattended(&self, ctx: &mut Context) {
        let Some(path) = &self.screenshot else {
            return;
        };

        if self.frames == SCREENSHOT_FRAME {
            ctx.gfx.request_screenshot(path.clone());
        } else if self.frames > SCREENSHOT_FRAME {
            ctx.quit();
        }
    }
}

impl Game for App {
    fn init(_ctx: &mut Context) -> Result<Self> {
        let mut arguments = std::env::args().skip(1);
        let screenshot = match arguments.next().as_deref() {
            Some("--screenshot") => arguments.next(),
            _ => None,
        };
        let traffic = Traffic::new()?;
        let gusset = Gusset::new()?;
        let joint = node(2, 0);
        let plate = gusset.analyze(&traffic.joint_loads(joint))?;

        Ok(Self {
            traffic,
            gusset,
            plate,
            joint,
            heading: 1.0,
            paused: false,
            frames: 0,
            screenshot,
        })
    }

    fn update(&mut self, ctx: &mut Context, dt: f32) {
        let outcome = self.handle_input(ctx).and_then(|dragged| {
            if dragged || self.paused {
                Ok(())
            } else {
                self.drive(f64::from(dt))
            }
        });

        if let Err(error) = outcome {
            eprintln!("the solve failed: {error}");
            ctx.quit();
        }

        self.drive_unattended(ctx);
        self.frames += 1;
    }

    fn render(&mut self, ctx: &mut Context, frame: &mut Frame) {
        let mut painter = frame.painter(&mut ctx.gfx);

        draw::scene(
            &mut painter,
            &draw::Layout::new(),
            &self.traffic,
            &self.gusset,
            &self.plate,
            self.joint,
        );
    }
}

fn main() -> Result<()> {
    run::<App>(AppConfig {
        title: "toolkit-bridge: bar and joint stresses under a moving load".into(),
        width: 1400,
        height: 720,
        ..Default::default()
    })
}
