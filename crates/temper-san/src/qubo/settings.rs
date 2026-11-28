//! What a sampler run looks like: its length, its temperatures and its flip order.

use crate::Error;

use crate::qubo::Order;
use crate::qubo::tempered::is_valid_temperature;

/// The length, the temperature range and the flip order of a sampler run.
///
/// A *sweep* is one flip proposal per variable. For [`Annealing`](crate::qubo::Annealing) the
/// temperature cools geometrically from hot to cold over all sweeps. For
/// [`Tempering`](crate::qubo::Tempering) the range is the ladder: rung zero sits at the cold
/// temperature, the last rung at the hot one, and every rung does `sweeps` sweeps.
///
/// # Examples
///
/// ```
/// use temper_san::qubo::{Order, Settings};
///
/// let settings = Settings::between(200, 40.0, 0.2)?.with_order(Order::Uniform);
///
/// assert_eq!(settings.sweeps(), 200);
/// assert!(Settings::between(200, 0.0, 0.2).is_err());
/// # Ok::<(), temper_san::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// The number of sweeps per run. At least 1.
    sweeps: u32,
    /// The hot and the cold temperature, hot first, or `None` to derive them from the model.
    temperatures: Option<(f64, f64)>,
    /// The order in which the variables are proposed.
    order: Order,
}

impl Settings {
    /// Creates settings with `sweeps` sweeps and a temperature range from the model:
    /// [`Model::temperature_range`](crate::qubo::Model::temperature_range) for annealing and
    /// [`Model::ladder_range`](crate::qubo::Model::ladder_range) for tempering.
    ///
    /// A `sweeps` value of 0 counts as 1.
    #[must_use]
    pub const fn from_model(sweeps: u32) -> Self {
        Self {
            sweeps: if sweeps == 0 { 1 } else { sweeps },
            temperatures: None,
            order: Order::InOrder,
        }
    }

    /// Creates settings with `sweeps` sweeps between two temperatures.
    ///
    /// Both values are temperatures in energy units of the model: larger is hotter. They
    /// may come in either order; the larger one is the hot end. Do not pass the inverse
    /// temperatures `β` of `planning_qubo::Schedule::geometric` here: convert them with
    /// `temperature = 1 / β` first.
    /// A `sweeps` value of 0 counts as 1.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTemperature`] unless both temperatures are finite and
    /// positive.
    pub fn between(sweeps: u32, hot: f64, cold: f64) -> Result<Self, Error> {
        if !is_valid_temperature(hot) || !is_valid_temperature(cold) {
            return Err(Error::InvalidTemperature);
        }

        Ok(Self {
            temperatures: Some((hot.max(cold), hot.min(cold))),
            ..Self::from_model(sweeps)
        })
    }

    /// Sets the order in which the variables are proposed. The default is
    /// [`Order::InOrder`].
    #[must_use]
    pub const fn with_order(mut self, order: Order) -> Self {
        self.order = order;
        self
    }

    /// Returns the number of sweeps per run.
    #[must_use]
    pub const fn sweeps(&self) -> u32 {
        self.sweeps
    }

    /// Returns the order in which the variables are proposed.
    #[must_use]
    pub const fn order(&self) -> Order {
        self.order
    }

    /// Returns the hot and the cold temperature, hot first, or `None` if they come from
    /// the model.
    #[must_use]
    pub const fn temperatures(&self) -> Option<(f64, f64)> {
        self.temperatures
    }
}

impl Default for Settings {
    /// 100 sweeps over the temperature range of the model, in index order.
    fn default() -> Self {
        Self::from_model(100)
    }
}
