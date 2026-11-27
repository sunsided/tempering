//! The boundary of a mesh: the facets that belong to exactly one cell.
//!
//! A facet seen from two cells is interior; a facet seen from one lies on the boundary.
//! [`facets`] finds the second kind by sorting every facet of every cell by its node set,
//! so it runs in `O(F log F)` for `F` cell facets and needs one [`FacetRecord`] of
//! scratch per cell facet.

use crate::mesh::topology::sorted_key;
use crate::{Error, Index};

/// One facet of one cell, as [`facets`] sorts them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct FacetRecord<I, const M: usize> {
    /// The global nodes of the facet, sorted ascending. Equal for every cell that shares
    /// the facet.
    pub key: [I; M],
    /// The cell the facet was seen from.
    pub cell: usize,
    /// The row of the facet table that produced it.
    pub facet: usize,
}

impl<I: Index, const M: usize> Default for FacetRecord<I, M> {
    /// A placeholder to fill scratch buffers with: all-zero nodes of facet 0 of cell 0.
    fn default() -> Self {
        Self {
            key: [I::default(); M],
            cell: 0,
            facet: 0,
        }
    }
}

/// A facet on the boundary of a mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundaryFacet<I, const M: usize> {
    /// The global nodes of the facet in the order of the facet table: oriented outward
    /// when the cell is positively oriented.
    pub nodes: [I; M],
    /// The only cell that contains the facet.
    pub cell: usize,
    /// The row of the facet table the facet comes from, its local number in `cell`.
    pub facet: usize,
}

impl<I: Index, const M: usize> Default for BoundaryFacet<I, M> {
    /// A placeholder to fill output buffers with: all-zero nodes of facet 0 of cell 0.
    fn default() -> Self {
        Self {
            nodes: [I::default(); M],
            cell: 0,
            facet: 0,
        }
    }
}

/// Writes the boundary facets of `cells` into `output` and returns how many there are.
///
/// `table` lists the local nodes of every facet of a cell, for example
/// [`TET4_FACES`](crate::mesh::topology::TET4_FACES); its orientation carries over to the
/// output. `records` is scratch with room for `cells.len() * table.len()` entries. The
/// facets come out sorted by their node sets, which makes the result independent of the
/// cell order.
///
/// # Errors
///
/// - [`temper_core::Error::WorkspaceTooSmall`], wrapped in [`Error::Core`], if `records`
///   or `output` is too short.
/// - [`Error::InvalidStructure`] if a facet belongs to more than two cells, which no
///   conforming mesh of a manifold has.
///
/// # Examples
///
/// ```
/// use femto_core::mesh::boundary::{BoundaryFacet, FacetRecord, facets};
/// use femto_core::mesh::topology::TRI3_EDGES;
///
/// // The unit square as two triangles: four of the five edges are on the boundary.
/// let cells = [[0_u32, 1, 2], [0, 2, 3]];
/// let mut records = [FacetRecord::default(); 6];
/// let mut boundary = [BoundaryFacet::default(); 6];
///
/// let count = facets(&cells, &TRI3_EDGES, &mut records, &mut boundary)?;
///
/// assert_eq!(count, 4);
/// assert_eq!(boundary[0].nodes, [0, 1]);
/// assert_eq!(boundary[1].nodes, [3, 0]);
/// # Ok::<(), femto_core::Error>(())
/// ```
pub fn facets<I: Index, const N: usize, const M: usize>(
    cells: &[[I; N]],
    table: &[[usize; M]],
    records: &mut [FacetRecord<I, M>],
    output: &mut [BoundaryFacet<I, M>],
) -> Result<usize, Error> {
    let total = cells.len() * table.len();
    temper_core::ensure_capacity(total, records.len())?;

    let records = &mut records[..total];
    collect_records(cells, table, records);
    records.sort_unstable();

    let count = count_boundary(records)?;
    temper_core::ensure_capacity(count, output.len())?;

    let singles = records
        .chunk_by(|a, b| a.key == b.key)
        .filter_map(|run| match run {
            [single] => Some(single),
            _ => None,
        });

    for (slot, record) in output.iter_mut().zip(singles) {
        *slot = oriented(cells, table, record);
    }

    Ok(count)
}

/// Counts the facets of sorted records that occur once.
///
/// # Errors
///
/// Returns [`Error::InvalidStructure`] if a facet occurs more than twice.
fn count_boundary<I: Index, const M: usize>(records: &[FacetRecord<I, M>]) -> Result<usize, Error> {
    let mut count = 0;

    for run in records.chunk_by(|a, b| a.key == b.key) {
        match run.len() {
            1 => count += 1,
            2 => {}
            _ => return Err(Error::InvalidStructure),
        }
    }

    Ok(count)
}

/// Writes one [`FacetRecord`] for every facet of every cell, cell by cell.
fn collect_records<I: Index, const N: usize, const M: usize>(
    cells: &[[I; N]],
    table: &[[usize; M]],
    records: &mut [FacetRecord<I, M>],
) {
    let all = cells.iter().enumerate().flat_map(|(cell, nodes)| {
        table
            .iter()
            .enumerate()
            .map(move |(facet, local)| FacetRecord {
                key: sorted_key(nodes, local),
                cell,
                facet,
            })
    });

    for (slot, record) in records.iter_mut().zip(all) {
        *slot = record;
    }
}

/// Turns the record of a boundary facet back into its nodes in table order.
fn oriented<I: Index, const N: usize, const M: usize>(
    cells: &[[I; N]],
    table: &[[usize; M]],
    record: &FacetRecord<I, M>,
) -> BoundaryFacet<I, M> {
    let nodes = &cells[record.cell];

    BoundaryFacet {
        nodes: table[record.facet].map(|local| nodes[local]),
        cell: record.cell,
        facet: record.facet,
    }
}

#[cfg(test)]
mod tests {
    use super::{BoundaryFacet, FacetRecord, facets};
    use crate::Error;
    use crate::mesh::topology::{HEX8_FACES, TET4_FACES, TRI3_EDGES};

    /// The six tetrahedra around the main diagonal of the unit cube, positively oriented.
    const CUBE_TETRAHEDRA: [[u32; 4]; 6] = [
        [0, 1, 2, 6],
        [0, 2, 3, 6],
        [0, 3, 7, 6],
        [0, 7, 4, 6],
        [0, 4, 5, 6],
        [0, 5, 1, 6],
    ];

    /// The corners of the unit cube in hexahedron order.
    const CUBE: [[f64; 3]; 8] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];

    /// Returns the area vector of a triangle: its normal scaled by twice its area.
    fn area_vector(corners: [usize; 3]) -> [f64; 3] {
        let [origin, first, second] = corners.map(|node| CUBE[node]);
        let along: [f64; 3] = core::array::from_fn(|axis| first[axis] - origin[axis]);
        let across: [f64; 3] = core::array::from_fn(|axis| second[axis] - origin[axis]);

        [
            along[1] * across[2] - along[2] * across[1],
            along[2] * across[0] - along[0] * across[2],
            along[0] * across[1] - along[1] * across[0],
        ]
    }

    /// The cube split into tetrahedra has two triangles on each of its six faces, and each
    /// of them points away from the cube center.
    #[test]
    fn tetrahedral_cube_has_twelve_outward_faces() {
        let mut records = [FacetRecord::default(); 24];
        let mut boundary = [BoundaryFacet::default(); 24];

        let count = facets(&CUBE_TETRAHEDRA, &TET4_FACES, &mut records, &mut boundary).unwrap();

        assert_eq!(count, 12);

        for facet in &boundary[..count] {
            let corners = facet.nodes.map(|node| usize::try_from(node).unwrap());
            let normal = area_vector(corners);
            let outward: f64 = (0..3)
                .map(|i| normal[i] * (CUBE[corners[0]][i] - 0.5))
                .sum();

            assert!(outward > 0.0, "{facet:?}");
        }
    }

    /// A single hexahedron is all boundary, and every facet keeps its table orientation.
    #[test]
    fn single_hexahedron_returns_its_faces() {
        let cells = [[0_u16, 1, 2, 3, 4, 5, 6, 7]];
        let mut records = [FacetRecord::default(); 6];
        let mut boundary = [BoundaryFacet::default(); 6];

        let count = facets(&cells, &HEX8_FACES, &mut records, &mut boundary).unwrap();

        assert_eq!(count, 6);

        for facet in &boundary {
            let expected = HEX8_FACES[facet.facet].map(|local| u16::try_from(local).unwrap());

            assert_eq!(facet.nodes, expected);
        }
    }

    /// Short buffers and facets shared by three cells are reported.
    #[test]
    fn invalid_input_is_reported() {
        let cells = [[0_u32, 1, 2], [0, 2, 3]];
        let mut records = [FacetRecord::default(); 6];
        let mut boundary = [BoundaryFacet::default(); 3];

        assert!(facets(&cells, &TRI3_EDGES, &mut records[..5], &mut boundary).is_err());
        assert!(facets(&cells, &TRI3_EDGES, &mut records, &mut boundary).is_err());

        let fan = [[0_u32, 1, 2], [1, 0, 3], [0, 1, 4]];
        let mut records = [FacetRecord::default(); 9];
        let mut boundary = [BoundaryFacet::default(); 9];

        assert_eq!(
            facets(&fan, &TRI3_EDGES, &mut records, &mut boundary),
            Err(Error::InvalidStructure)
        );
    }
}
