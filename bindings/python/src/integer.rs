//! Optional transport for the existing deterministic Integer Bootstrap recipe.
#[path = "../../../rust/examples/support/integer_session.rs"]
mod session;
use crate::error;
use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::sync::Mutex;

#[pyclass]
pub(crate) struct IntegerSearch {
    inner: Mutex<session::Session>,
}
impl IntegerSearch {
    fn session(&mut self) -> &mut session::Session {
        self.inner
            .get_mut()
            .expect("Integer session mutex is never locked")
    }
}
fn scores(py: Python<'_>, buffer: PyBuffer<f64>) -> PyResult<Vec<f64>> {
    if buffer.dimensions() != 1 || !buffer.is_c_contiguous() || buffer.item_count() > 512 {
        return Err(error(
            "Integer scores require at most 512 contiguous float64 values",
        ));
    }
    buffer.to_vec(py)
}
#[pymethods]
impl IntegerSearch {
    #[new]
    #[pyo3(signature=(root=12,steps=0,session="integer"))]
    fn new(root: u64, steps: u64, session: &str) -> PyResult<Self> {
        Ok(Self {
            inner: Mutex::new(session::Session::new(root, steps, session).map_err(error)?),
        })
    }
    fn request<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(request) = self.session().request().map_err(error)? else {
            return Ok(None);
        };
        let out = PyDict::new(py);
        out.set_item("token", request.token)?;
        out.set_item("nodes", request.nodes)?;
        out.set_item("states", request.states)?;
        out.set_item("depths", request.depths)?;
        out.set_item("generation", request.generation)?;
        Ok(Some(out))
    }
    fn apply(
        &mut self,
        py: Python<'_>,
        token: &str,
        scores: PyBuffer<f64>,
        nodes: Vec<u32>,
    ) -> PyResult<()> {
        let values = self::scores(py, scores)?;
        py.detach(|| self.session().apply(token, &values, &nodes))
            .map_err(error)
    }
    fn advance(&mut self, py: Python<'_>) -> PyResult<String> {
        Ok(py
            .detach(|| self.session().advance())
            .map_err(error)?
            .to_string())
    }
    fn switch(&mut self) -> PyResult<u64> {
        self.session().switch().map_err(error)
    }
    fn patch(
        &mut self,
        py: Python<'_>,
        epoch: &str,
        generation: u64,
        nodes: Vec<u32>,
        scores: PyBuffer<f64>,
    ) -> PyResult<()> {
        let values = self::scores(py, scores)?;
        py.detach(|| self.session().patch(epoch, generation, &nodes, &values))
            .map_err(error)
    }
    fn source(&mut self) -> PyResult<String> {
        Ok(self.session().source().map_err(error)?.to_string())
    }
    #[pyo3(signature=(limit=512))]
    fn observe(&mut self, py: Python<'_>, limit: usize) -> PyResult<String> {
        Ok(py
            .detach(|| self.session().observe(limit))
            .map_err(error)?
            .to_string())
    }
    fn recommendation(&mut self) -> PyResult<String> {
        self.session().recommendation().map_err(error)
    }
    fn snapshot<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = py.detach(|| self.session().snapshot()).map_err(error)?;
        Ok(PyBytes::new(py, &bytes))
    }
    #[staticmethod]
    fn from_snapshot(py: Python<'_>, bytes: &[u8], session: &str) -> PyResult<Self> {
        let restored = py
            .detach(|| session::Session::restore(bytes, session))
            .map_err(error)?;
        Ok(Self {
            inner: Mutex::new(restored),
        })
    }
    fn restore(&mut self, py: Python<'_>, bytes: &[u8], session: &str) -> PyResult<()> {
        let restored = py
            .detach(|| session::Session::restore(bytes, session))
            .map_err(error)?;
        *self.session() = restored;
        Ok(())
    }
}
