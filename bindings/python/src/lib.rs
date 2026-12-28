//! Optional experimental transport over the same native consumer as the process example.
//! No search algorithm or model implementation belongs here.
#[path = "../../../rust/examples/support/neural_session.rs"]
mod session;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict};
use serde_json::Value as J;
fn error(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}
fn json(text: &str) -> PyResult<J> {
    if text.len() > 16 * 1024 * 1024 {
        return Err(error("oversized metadata"));
    }
    serde_json::from_str(text).map_err(error)
}

/// One graph owner on its creating Python thread. Buffers never borrow the graph.
#[pyclass(unsendable)]
struct MorpionSearch {
    inner: session::Session,
}
#[pymethods]
impl MorpionSearch {
    #[new]
    fn new(config: &str) -> PyResult<Self> {
        Ok(Self {
            inner: session::Session::new(&json(config)?).map_err(error)?,
        })
    }
    fn configure(&mut self, draws: &str) -> PyResult<()> {
        self.inner.configure(&json(draws)?).map_err(error)
    }
    fn request<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(r) = self.inner.request().map_err(error)? else {
            return Ok(None);
        };
        let data = PyByteArray::new_with(py, r.data.len() * 4, |bytes| {
            for (dst, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(r.data) {
                dst.copy_from_slice(&value.to_ne_bytes());
            }
            Ok(())
        })?;
        let d = PyDict::new(py);
        d.set_item("token", r.token)?;
        d.set_item("rows", r.rows)?;
        d.set_item("columns", r.columns)?;
        d.set_item("data", data)?;
        d.set_item("nodes", r.nodes)?;
        d.set_item("depths", r.depths)?;
        Ok(Some(d))
    }
    fn apply(&mut self, py: Python<'_>, token: &str, scores: PyBuffer<f32>) -> PyResult<()> {
        if scores.dimensions() != 1 || !scores.is_c_contiguous() || scores.item_count() > 4096 {
            return Err(error(
                "scores require at most 4096 contiguous float32 values",
            ));
        }
        // Safe bounded copy; do not retain Python memory across graph mutation.
        self.inner.apply(token, &scores.to_vec(py)?).map_err(error)
    }
    fn advance(&mut self) -> PyResult<String> {
        Ok(self.inner.advance().map_err(error)?.to_string())
    }
    fn replace(&mut self, contract: &str) -> PyResult<()> {
        self.inner.replace(contract).map_err(error)
    }
    fn recommendation(&self) -> PyResult<String> {
        Ok(self.inner.recommendation().map_err(error)?.to_string())
    }
    fn eligible(&self) -> String {
        self.inner.eligible().to_string()
    }
    fn refresh(&mut self, epoch: &str, nodes: Vec<u32>, limit: usize) -> PyResult<()> {
        self.inner.refresh(epoch, &nodes, limit).map_err(error)
    }
    fn observe(&self) -> String {
        self.inner.observe().to_string()
    }
    fn metrics(&self) -> String {
        self.inner.metrics().to_string()
    }
    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &self.inner.snapshot().map_err(error)?))
    }
    fn restore(&mut self, bytes: &[u8], contract: &str, session: &str) -> PyResult<()> {
        let restored = session::Session::restore(bytes, contract, session).map_err(error)?;
        self.inner = restored;
        Ok(())
    }
}
#[pymodule]
fn anemone_native_consumer(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MorpionSearch>()
}
