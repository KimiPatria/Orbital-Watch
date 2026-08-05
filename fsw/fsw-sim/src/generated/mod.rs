//! Ground-segment data compiled in for comparison.
//!
//! Emitted by `backend/scripts/export_flight_model.py` and committed, so the
//! phase 4 comparison runs from `cargo` alone. Nothing here is hand-edited.
//! Lints are off for the same reason as `fsw-core::generated`.

#[allow(clippy::all)]
#[rustfmt::skip]
pub mod conjunction_cases;
