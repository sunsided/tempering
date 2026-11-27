//! Which cells meet at each node, in compressed-row form.

use crate::{Error, Index, ensure_len};

/// Writes the cells incident to every node into caller storage: the cells of node `n` are
/// `incident[offsets[n]..offsets[n + 1]]`, in ascending order.
///
/// `offsets` needs `node_count + 1` entries and `incident` one per cell node,
/// `cells.len() * N`. A node that appears twice in one cell (a degenerate cell) lists that
/// cell twice. The pass is linear in the size of the mesh.
///
/// # Errors
///
/// - [`Error::DimensionMismatch`] if `offsets` or `incident` has the wrong length.
/// - [`Error::InvalidStructure`] if a cell refers to a node not below `node_count`, or a
///   count does not fit the index type `J`.
///
/// # Examples
///
/// ```
/// use femto_core::mesh::adjacency::node_cells;
///
/// let cells = [[0_u32, 1, 2], [0, 2, 3]];
/// let mut offsets = [0_u32; 5];
/// let mut incident = [0_u32; 6];
///
/// node_cells(&cells, 4, &mut offsets, &mut incident)?;
///
/// assert_eq!(offsets, [0, 2, 3, 5, 6]);
/// assert_eq!(&incident[0..2], &[0, 1]);
/// # Ok::<(), femto_core::Error>(())
/// ```
pub fn node_cells<I: Index, J: Index, const N: usize>(
    cells: &[[I; N]],
    node_count: usize,
    offsets: &mut [J],
    incident: &mut [J],
) -> Result<(), Error> {
    ensure_len(node_count + 1, offsets.len())?;
    ensure_len(cells.len() * N, incident.len())?;

    let narrow = |value: usize| J::from_usize(value).ok_or(Error::InvalidStructure);

    count_incidences(cells, node_count, offsets, narrow)?;
    fill_incidences(cells, offsets, incident, narrow)?;

    Ok(())
}

/// Writes the exclusive prefix sums of the node degrees into `offsets`, shifted by one:
/// after this `offsets[n + 1]` is the first slot of node `n`, and `offsets[0]` is zero.
fn count_incidences<I: Index, J: Index, const N: usize>(
    cells: &[[I; N]],
    node_count: usize,
    offsets: &mut [J],
    narrow: impl Fn(usize) -> Result<J, Error>,
) -> Result<(), Error> {
    let zero = narrow(0)?;
    offsets.fill(zero);

    for node in cells.iter().flatten() {
        let node = node.to_usize();

        if node >= node_count {
            return Err(Error::InvalidStructure);
        }

        if node + 2 < offsets.len() {
            offsets[node + 2] = narrow(offsets[node + 2].to_usize() + 1)?;
        }
    }

    for index in 2..offsets.len() {
        offsets[index] = narrow(offsets[index].to_usize() + offsets[index - 1].to_usize())?;
    }

    Ok(())
}

/// Places every cell index in the slot of each of its nodes, advancing `offsets[n + 1]`
/// to the end of node `n`'s range, which leaves `offsets` in its final form.
fn fill_incidences<I: Index, J: Index, const N: usize>(
    cells: &[[I; N]],
    offsets: &mut [J],
    incident: &mut [J],
    narrow: impl Fn(usize) -> Result<J, Error>,
) -> Result<(), Error> {
    for (index, cell) in cells.iter().enumerate() {
        let id = narrow(index)?;

        for node in cell {
            let slot = &mut offsets[node.to_usize() + 1];
            incident[slot.to_usize()] = id;
            *slot = narrow(slot.to_usize() + 1)?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::node_cells;
    use crate::Error;

    /// Every node of a strip of triangles lists exactly the cells that contain it.
    #[test]
    fn incidences_match_the_connectivity() {
        let cells = [[0_u16, 1, 4], [1, 5, 4], [1, 2, 5], [2, 6, 5], [2, 3, 6]];
        let mut offsets = [0_usize; 8];
        let mut incident = [0_usize; 15];

        node_cells(&cells, 7, &mut offsets, &mut incident).unwrap();

        for node in 0..7 {
            let listed = &incident[offsets[node]..offsets[node + 1]];
            let expected = cells
                .iter()
                .enumerate()
                .filter(|(_, cell)| cell.contains(&u16::try_from(node).unwrap()))
                .map(|(index, _)| index);

            assert!(listed.iter().copied().eq(expected), "node {node}");
        }
    }

    /// Out-of-range nodes and wrong buffer lengths are reported.
    #[test]
    fn invalid_input_is_reported() {
        let cells = [[0_u32, 1, 9]];
        let mut offsets = [0_u32; 4];
        let mut incident = [0_u32; 3];

        assert_eq!(
            node_cells(&cells, 3, &mut offsets, &mut incident),
            Err(Error::InvalidStructure)
        );
        assert!(node_cells(&cells, 3, &mut offsets[..3], &mut incident).is_err());
    }
}
