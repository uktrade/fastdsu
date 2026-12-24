mod core;
mod interner;

use arrow_array::{Array, ArrayRef, RecordBatch, new_empty_array};
use arrow_schema::{Field, Schema};
use arrow_select::concat::concat;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyRecordBatch;
use pyo3_arrow::input::AnyArray;
use std::sync::Arc;

use crate::core::{CoreError, Dsu};

impl From<CoreError> for PyErr {
    fn from(e: CoreError) -> PyErr {
        PyValueError::new_err(e.to_string())
    }
}

/// Materialise an Arrow array or stream as a single array.
///
/// Single arrays and single-chunk streams are zero-copy; multi-chunk streams
/// (e.g. a chunked Polars Series) are concatenated.
fn to_array(input: AnyArray) -> PyResult<ArrayRef> {
    let (chunks, field) = match input {
        AnyArray::Array(array) => return Ok(array.into_inner().0),
        AnyArray::Stream(stream) => stream.into_chunked_array()?.into_inner(),
    };
    match chunks.as_slice() {
        [] => Ok(new_empty_array(field.data_type())),
        [chunk] => Ok(chunk.clone()),
        _ => {
            let arrays: Vec<&dyn Array> = chunks.iter().map(|c| c.as_ref()).collect();
            concat(&arrays).map_err(|e| PyValueError::new_err(e.to_string()))
        }
    }
}

/// Wrap a `(key, label)` array pair as a two-column Arrow record batch,
/// exposed to Python via the Arrow C Data Interface.
fn components_to_pyobject<'py>(
    py: Python<'py>,
    key_array: arrow_array::ArrayRef,
    label_array: arrow_array::ArrayRef,
) -> PyResult<Bound<'py, PyAny>> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("key", key_array.data_type().clone(), false),
        Field::new("label", label_array.data_type().clone(), false),
    ]));
    let batch = RecordBatch::try_new(schema, vec![key_array, label_array])
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    Ok(PyRecordBatch::new(batch)
        .into_pyobject(py)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .into_any())
}

/// Disjoint set union over arbitrary fixed-width integer keys.
#[pyclass]
pub struct DSU {
    inner: Dsu,
}

impl Default for DSU {
    fn default() -> Self {
        Self::new()
    }
}

#[pymethods]
impl DSU {
    #[new]
    pub fn new() -> Self {
        Self { inner: Dsu::new() }
    }

    /// Union all edges from `src` and `dst`.
    ///
    /// Both inputs must be non-nullable Arrow arrays (or array streams, such
    /// as a Polars Series) of equal length and the
    /// same data type. Any fixed-width integer type is accepted (`Int8`
    /// through `UInt64`). Floats, strings, and binary are not yet
    /// supported. The data type of the first array passed to `union()`
    /// fixes the key type for this `DSU`'s lifetime.
    pub fn union(&mut self, src: AnyArray, dst: AnyArray) -> PyResult<()> {
        let src_array = to_array(src)?;
        let dst_array = to_array(dst)?;

        self.inner.union_edges(&src_array, &dst_array)?;
        Ok(())
    }

    /// Preview a union without changing this DSU.
    ///
    /// Accepts the same arrays as `union()`. Returns only components touched
    /// by the edges, including their existing members and any new keys, in
    /// the same `(key, label)` format and order as `components()` would after
    /// the union. No new keys or edges are retained.
    pub fn preview_union<'py>(
        &self,
        py: Python<'py>,
        src: AnyArray,
        dst: AnyArray,
    ) -> PyResult<Bound<'py, PyAny>> {
        let src_array = to_array(src)?;
        let dst_array = to_array(dst)?;
        let (key_array, label_array) = self.inner.preview_union(&src_array, &dst_array)?;
        components_to_pyobject(py, key_array, label_array)
    }

    /// Add keys as singleton components.
    ///
    /// The array must be non-nullable and use a fixed-width integer type. Its
    /// data type fixes the key type for this `DSU` if no keys have been seen,
    /// and must otherwise match the established key type.
    pub fn add(&mut self, keys: AnyArray) -> PyResult<()> {
        let keys_array = to_array(keys)?;

        self.inner.add(&keys_array)?;
        Ok(())
    }

    /// Return every key seen so far alongside its component label, as a
    /// two-column Arrow table (`key`, `label`).
    ///
    /// Keys are returned in first-seen order. Each component's label is its
    /// smallest key, independent of edge insertion order.
    ///
    /// The result implements the Arrow PyCapsule Interface, so it can be passed
    /// directly to Arrow-compatible consumers such as
    /// `pl.DataFrame(dsu.components())` or `pa.record_batch(dsu.components())`.
    pub fn components<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let (key_array, label_array) = self.inner.components();
        components_to_pyobject(py, key_array, label_array)
    }
}

/// Union all edges from `src` and `dst` and return their components.
///
/// A one-shot convenience wrapper equivalent to constructing a `DSU`,
/// calling `union(src, dst)` once, then `components()`. Both arrays must be
/// non-nullable, of equal length, and the same data type (any fixed-width
/// integer type, `Int8` through `UInt64`).
#[pyfunction]
fn connected_components<'py>(
    py: Python<'py>,
    src: AnyArray,
    dst: AnyArray,
) -> PyResult<Bound<'py, PyAny>> {
    let src_array = to_array(src)?;
    let dst_array = to_array(dst)?;

    let mut dsu = Dsu::new();
    dsu.union_edges(&src_array, &dst_array)?;
    let (key_array, label_array) = dsu.components();
    components_to_pyobject(py, key_array, label_array)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<DSU>()?;
    m.add_function(wrap_pyfunction!(connected_components, m)?)?;
    Ok(())
}
