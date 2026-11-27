//! A text rendering of the dungeon, for the demo and for failure messages.

use core::fmt::{self, Display, Formatter, Write};

use crate::dungeon::Dungeon;
use crate::geometry::GRID;

/// Grid rows that one line of text stands for; terminal characters are about twice as tall
/// as they are wide.
const ROWS_PER_LINE: usize = 2;

/// A dungeon as a block of text: one character per column and per two rows of the grid.
///
/// Rooms are drawn with the letter of their role (see
/// [`Role::glyph`](crate::Role::glyph)), overlapping floor as `#` and free cells as `.`.
/// Formatting writes straight into the formatter and allocates nothing.
#[derive(Debug, Clone, Copy)]
pub struct Map<'a>(pub &'a Dungeon);

impl Map<'_> {
    /// Returns the character for the grid cell `(x, y)`.
    fn glyph_at(self, x: i32, y: i32) -> char {
        let mut covering = self
            .0
            .rooms()
            .iter()
            .filter(|room| room.rect.contains(x, y));

        match (covering.next(), covering.next()) {
            (None, _) => '.',
            (Some(room), None) => room.role.glyph(),
            (Some(_), Some(_)) => '#',
        }
    }
}

impl Display for Map<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        for y in (0..GRID).step_by(ROWS_PER_LINE) {
            for x in 0..GRID {
                f.write_char(self.glyph_at(x, y))?;
            }

            f.write_char('\n')?;
        }

        Ok(())
    }
}
