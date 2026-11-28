//! Fuzzes CSR views and the solver on top of them with arbitrary arrays.
//!
//! Offsets may be unsorted, columns out of range and lengths inconsistent. The view must
//! reject all of that; whatever it accepts must be readable without leaving the arrays. A
//! conjugate-gradient solve on an accepted matrix, which is almost never symmetric positive
//! definite here, may fail or stall but must stay within its budget and must not panic.

#![no_main]

use arbitrary::Arbitrary;
use femto_core::operator::LinearOperator;
use femto_solve::preconditioner::{Identity, Jacobi};
use femto_solve::{ConjugateGradient, Criteria, CsrMut, CsrView, Diagonal, Workspace};
use libfuzzer_sys::fuzz_target;
use temper_fuzz::capped;
use temper_san::Budget;

/// One fuzz case: the three CSR arrays, vectors to multiply with and entries to touch.
#[derive(Debug, Arbitrary)]
struct Input {
    /// Row offsets; valid ones start at zero and ascend to the number of entries.
    row_offsets: Vec<u16>,
    /// Column indices; valid ones ascend strictly within a row and stay below the row count.
    col_indices: Vec<u16>,
    /// Stored values; any float.
    values: Vec<f64>,
    /// The vector to multiply with and to solve for; any length.
    x: Vec<f64>,
    /// Entries to read and to add to, in range or not.
    probes: Vec<(u8, u8, f64)>,
    /// Iterations the solver may spend.
    iterations: u8,
    /// Whether the solve is preconditioned with the diagonal.
    preconditioned: bool,
}

/// Reads every row of an accepted view and checks it against entry lookups.
fn read_all(view: &CsrView<'_, f64, u16>) {
    let mut stored = 0;

    for row in 0..view.rows() {
        let (columns, values) = view.row(row);
        stored += columns.len();

        assert_eq!(columns.len(), values.len());
        assert!(columns.windows(2).all(|pair| pair[0] < pair[1]));

        for (&column, value) in columns.iter().zip(values) {
            assert!(usize::from(column) < view.rows());
            assert_eq!(
                view.get(row, usize::from(column)).map(f64::to_bits),
                Some(value.to_bits())
            );
        }
    }

    assert_eq!(stored, view.nnz());
}

/// Multiplies with vectors of the given and of the matching length.
fn multiply(view: &CsrView<'_, f64, u16>, x: &[f64]) {
    let mut out = vec![0.0; x.len()];
    let applied = view.apply(x, &mut out, &mut []);

    assert_eq!(applied.is_ok(), x.len() == view.rows());
    assert_eq!(view.diagonal(&mut out).is_ok(), x.len() == view.rows());
}

/// Runs a budgeted solve and checks that it neither overdraws nor miscounts.
fn solve(view: &CsrView<'_, f64, u16>, rhs: &[f64], iterations: u8, preconditioned: bool) {
    let dim = view.rows();
    let mut rhs = rhs.to_vec();
    rhs.resize(dim, 1.0);
    let mut x = vec![0.0; dim];
    let mut buffer = vec![0.0; Workspace::<f64>::required_len(dim, preconditioned, 0)];
    let mut diagonal = vec![0.0; dim];
    let supplied = Budget::Steps(u32::from(iterations));
    let mut budget = supplied;
    let Ok(mut solver) = ConjugateGradient::new(Criteria::relative(1e-8)) else {
        return;
    };

    let progress = if preconditioned {
        let Ok(jacobi) = Jacobi::new(view, &mut diagonal) else {
            return;
        };
        let mut workspace = Workspace::for_solve(&mut buffer, view, &jacobi).unwrap();

        solver.advance(view, &jacobi, &rhs, &mut x, &mut workspace, &mut budget)
    } else {
        let mut workspace = Workspace::for_solve(&mut buffer, view, &Identity).unwrap();

        solver.advance(view, &Identity, &rhs, &mut x, &mut workspace, &mut budget)
    };

    if let Ok(progress) = progress {
        let spent = u64::from(progress.spent.steps);

        assert_eq!(budget.remaining() + spent, supplied.remaining());
        assert_eq!(progress.spent, solver.spent());
    }
}

fuzz_target!(|input: Input| {
    let offsets = capped(&input.row_offsets);
    let columns = capped(&input.col_indices);
    let mut values = input.values.clone();
    values.truncate(columns.len());

    let Ok(view) = CsrView::new(offsets, columns, &values) else {
        assert!(CsrMut::new(offsets, columns, &mut values).is_err());
        return;
    };

    read_all(&view);
    multiply(&view, capped(&input.x));
    solve(
        &view,
        capped(&input.x),
        input.iterations,
        input.preconditioned,
    );

    for &(row, column, _) in &input.probes {
        let found = view.get(usize::from(row), usize::from(column));
        let in_row = usize::from(row) < view.rows()
            && view.row(usize::from(row)).0.contains(&u16::from(column));

        assert_eq!(found.is_some(), in_row);
    }

    let mut matrix = CsrMut::new(offsets, columns, &mut values).unwrap();

    for &(row, column, value) in &input.probes {
        let (row, column) = (usize::from(row), usize::from(column));
        let stored = matrix.as_view().get(row, column).is_some();

        assert_eq!(matrix.add(row, column, value).is_ok(), stored);
    }
});
