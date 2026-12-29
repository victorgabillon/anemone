//! Optional experimental transport over the same native consumer as the process example.
//! No search algorithm or model implementation belongs here.
mod integer;
#[path = "../../../rust/examples/support/neural_session.rs"]
mod session;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict};
use serde_json::Value as J;
use std::sync::Mutex;
fn error(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}
fn json(text: &str) -> PyResult<J> {
    if text.len() > 16 * 1024 * 1024 {
        return Err(error("oversized metadata"));
    }
    serde_json::from_str(text).map_err(error)
}

/// PyO3's exclusive mutable borrow serializes access, including detached native work.
/// The Send-only session can be transferred/dropped safely on any Python thread.
#[pyclass]
struct MorpionSearch {
    inner: Mutex<session::Session>,
}
impl MorpionSearch {
    fn session(&mut self) -> &mut session::Session {
        // Never lock: &mut self is already exclusive. Mutex supplies Sync for the
        // Send-only game counters; no lock is acquired or held across Python calls.
        self.inner.get_mut().expect("session mutex is never locked")
    }
}
#[pymethods]
impl MorpionSearch {
    #[new]
    fn new(config: &str) -> PyResult<Self> {
        Ok(Self {
            inner: Mutex::new(session::Session::new(&json(config)?).map_err(error)?),
        })
    }
    fn configure(&mut self, draws: &str) -> PyResult<()> {
        self.session().configure(&json(draws)?).map_err(error)
    }
    fn request<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(r) = py.detach(|| self.session().request()).map_err(error)? else {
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
        d.set_item("geometry", r.geometry.map(|g| g.to_string()))?;
        d.set_item("entity_offsets", r.entity_offsets)?;
        let relations = PyByteArray::new_with(py, r.relations.len() * 8, |bytes| {
            for (dst, value) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(r.relations) {
                dst.copy_from_slice(&value.to_ne_bytes());
            }
            Ok(())
        })?;
        d.set_item("relations", relations)?;
        d.set_item("relation_offsets", r.relation_offsets)?;
        Ok(Some(d))
    }
    fn apply(
        &mut self,
        py: Python<'_>,
        token: &str,
        scores: PyBuffer<f32>,
        nodes: Vec<u32>,
    ) -> PyResult<()> {
        if scores.dimensions() != 1 || !scores.is_c_contiguous() || scores.item_count() > 4096 {
            return Err(error(
                "scores require at most 4096 contiguous float32 values",
            ));
        }
        // Safe bounded copy; do not retain Python memory across graph mutation.
        let values = scores.to_vec(py)?;
        py.detach(|| self.session().apply(token, &values, &nodes))
            .map_err(error)
    }
    #[pyo3(signature = (stop_after=None, *, resource_stop=None, max_new_nodes=None, max_edges=None))]
    fn advance(
        &mut self,
        py: Python<'_>,
        stop_after: Option<usize>,
        resource_stop: Option<Py<PyAny>>,
        max_new_nodes: Option<usize>,
        max_edges: Option<usize>,
    ) -> PyResult<String> {
        if resource_stop
            .as_ref()
            .is_some_and(|callback| !callback.bind(py).is_callable())
        {
            return Err(error("resource_stop must be callable"));
        }
        let mut callback_error = None;
        let result = py.detach(|| {
            if resource_stop.is_none() && max_new_nodes.is_none() && max_edges.is_none() {
                return if stop_after.is_none() {
                    self.session().advance()
                } else {
                    self.session().advance_until(stop_after)
                };
            }
            self.session()
                .advance_with_resources(stop_after, max_new_nodes, max_edges, || {
                    let callback = resource_stop.as_ref()?;
                    let outcome = Python::attach(|py| {
                        py.check_signals()?;
                        callback.bind(py).call0()?.extract::<Option<String>>()
                    });
                    match outcome {
                        Ok(reason) => reason,
                        Err(cause) => {
                            callback_error = Some(cause);
                            Some("resource_callback_failed".to_string())
                        }
                    }
                })
        });
        // An exception cannot bypass settlement of an already accepted prefix.
        // Its pending evaluations remain available through the normal protocol.
        if let Some(cause) = callback_error {
            return Err(cause);
        }
        Ok(result.map_err(error)?.to_string())
    }
    fn cancel_inference(&mut self) {
        self.session().cancel_inference();
    }
    fn replace(&mut self, contract: &str) -> PyResult<()> {
        self.session().replace(contract).map_err(error)
    }
    fn replace_inputs(&mut self, contract: &str, subset: &str, max_tokens: usize) -> PyResult<()> {
        self.session()
            .replace_inputs(contract, subset, max_tokens)
            .map_err(error)
    }
    fn recommendation(&mut self) -> PyResult<String> {
        Ok(self.session().recommendation().map_err(error)?.to_string())
    }
    /// Ordered, already scaled f64 direct values accepted by the application.
    fn patch(
        &mut self,
        py: Python<'_>,
        epoch: &str,
        generation: u64,
        nodes: Vec<u32>,
        scores: PyBuffer<f64>,
    ) -> PyResult<()> {
        if scores.dimensions() != 1 || !scores.is_c_contiguous() || scores.item_count() > 4096 {
            return Err(error(
                "direct patch requires at most 4096 contiguous float64 values",
            ));
        }
        let values = scores.to_vec(py)?;
        py.detach(|| self.session().patch(epoch, generation, &nodes, &values))
            .map_err(error)
    }
    fn eligible(&mut self) -> String {
        self.session().eligible().to_string()
    }
    fn refresh(&mut self, epoch: &str, nodes: Vec<u32>, limit: usize) -> PyResult<()> {
        self.session().refresh(epoch, &nodes, limit).map_err(error)
    }
    fn source(&mut self) -> PyResult<String> {
        Ok(self.session().source().map_err(error)?.to_string())
    }
    fn direct_page<'py>(
        &mut self,
        py: Python<'py>,
        epoch: &str,
        revision: u64,
        start: usize,
        limit: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = py
            .detach(|| self.session().direct_page(epoch, revision, start, limit))
            .map_err(error)?;
        Ok(PyBytes::new(py, &bytes))
    }
    #[pyo3(signature = (epoch, revision, start, limit, include_state=false, physical_frame=false, include_pv=false, include_edges=true))]
    #[allow(clippy::too_many_arguments)] // Explicit bounded transport options.
    fn observation_page(
        &mut self,
        py: Python<'_>,
        epoch: &str,
        revision: u64,
        start: usize,
        limit: usize,
        include_state: bool,
        physical_frame: bool,
        include_pv: bool,
        include_edges: bool,
    ) -> PyResult<String> {
        Ok(py
            .detach(|| {
                self.session().observation_page(
                    epoch,
                    revision,
                    start,
                    limit,
                    include_state,
                    physical_frame,
                    include_pv,
                    include_edges,
                )
            })
            .map_err(error)?
            .to_string())
    }
    #[pyo3(signature = (epoch, revision, nodes, include_state=false, physical_frame=false, include_pv=false, include_edges=true))]
    #[allow(clippy::too_many_arguments)] // Explicit bounded transport options.
    fn observation_nodes(
        &mut self,
        py: Python<'_>,
        epoch: &str,
        revision: u64,
        nodes: Vec<u32>,
        include_state: bool,
        physical_frame: bool,
        include_pv: bool,
        include_edges: bool,
    ) -> PyResult<String> {
        Ok(py
            .detach(|| {
                self.session().observation_nodes(
                    epoch,
                    revision,
                    &nodes,
                    include_state,
                    physical_frame,
                    include_pv,
                    include_edges,
                )
            })
            .map_err(error)?
            .to_string())
    }
    fn observe(&mut self) -> String {
        self.session().observe().to_string()
    }
    fn metrics(&mut self) -> String {
        self.session().metrics().to_string()
    }
    fn snapshot<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let inner = self.session();
        let bytes = py.detach(move || inner.snapshot()).map_err(error)?;
        Ok(PyBytes::new(py, &bytes))
    }
    fn restore(
        &mut self,
        py: Python<'_>,
        bytes: &[u8],
        contract: &str,
        session: &str,
    ) -> PyResult<()> {
        let restored = py
            .detach(|| session::Session::restore(bytes, contract, session))
            .map_err(error)?;
        *self.session() = restored;
        Ok(())
    }
    /// Restore a cold owner without constructing or evaluating a throwaway root.
    #[staticmethod]
    fn from_snapshot(
        py: Python<'_>,
        bytes: &[u8],
        contract: &str,
        session: &str,
    ) -> PyResult<Self> {
        let restored = py
            .detach(|| session::Session::restore(bytes, contract, session))
            .map_err(error)?;
        Ok(Self {
            inner: Mutex::new(restored),
        })
    }
}
#[pymodule]
fn anemone_native_consumer(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let abi = env!("ANEMONE_PYTHON_ABI");
    if !Python::version_str().starts_with(&format!("{abi}.")) {
        return Err(pyo3::exceptions::PyImportError::new_err(format!(
            "native bridge was built for Python {abi}; rebuild with PYO3_PYTHON pointing to this interpreter"
        )));
    }
    m.add("PYTHON_ABI", abi)?;
    m.add("BOOTSTRAP_CONTRACT", 2)?;
    m.add_class::<MorpionSearch>()?;
    m.add_class::<integer::IntegerSearch>()
}
