//! A pure-Rust ONNX interpreter covering exactly the operators used by
//! RTranslator's Whisper / NLLB models (replacing ONNX Runtime). Every
//! operator is validated node by node against onnxruntime.

pub mod model;
pub mod ops;
pub mod ops2;
pub mod par;
pub mod contrib;
pub mod fuse;
pub mod quant;
pub mod signal;
pub mod tensor;

use model::{Graph, Model};
use std::collections::HashMap;
use tensor::Tensor;

pub struct Session {
    pub model: Model,
}

impl Session {
    pub fn load(path: &str) -> Result<Session, String> {
        Ok(Session { model: Model::load(path)? })
    }

    /// Loads a model and applies the graph rewrites onnxruntime performs at
    /// the given optimisation level (0 = NO_OPT, 1 = BASIC, 2 = EXTENDED,
    /// 99 = ALL). Only the arithmetic-changing EXTENDED fusions are needed.
    pub fn load_with_level(path: &str, level: i32) -> Result<Session, String> {
        let mut model = Model::load(path)?;
        if level >= 2 {
            fuse::extended(&mut model.graph);
        }
        Ok(Session { model })
    }

    pub fn input_names(&self) -> &[String] {
        &self.model.graph.inputs
    }

    pub fn output_names(&self) -> &[String] {
        &self.model.graph.outputs
    }

    /// Runs the graph. `inputs` maps input names to tensors; returns the
    /// graph outputs in order.
    pub fn run(&self, inputs: HashMap<String, Tensor>) -> Result<Vec<Tensor>, String> {
        let mut env = inputs;
        run_graph(&self.model.graph, &mut env, &[])?;
        let g = &self.model.graph;
        g.outputs.iter().map(|o| env.get(o).or_else(|| g.initializers.get(o)).cloned().ok_or_else(|| format!("output {o} not produced"))).collect()
    }

    /// Runs the graph and returns every intermediate value (for testing).
    pub fn run_all(&self, inputs: HashMap<String, Tensor>) -> Result<HashMap<String, Tensor>, String> {
        let mut env = inputs;
        run_graph(&self.model.graph, &mut env, &[])?;
        Ok(env)
    }
}

static PROFILE: std::sync::Mutex<std::collections::BTreeMap<String, f64>> = std::sync::Mutex::new(std::collections::BTreeMap::new());

fn profile_enabled() -> bool {
    static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("RT_PROFILE").is_ok())
}

/// Per-operator accumulated seconds (when RT_PROFILE is set).
pub fn profile_report() -> Vec<(String, f64)> {
    let mut v: Vec<(String, f64)> = PROFILE.lock().unwrap().iter().map(|(k, v)| (k.clone(), *v)).collect();
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    v
}

/// Executes `graph` in node order (ONNX graphs are topologically sorted).
/// `outer` gives read access to the enclosing scope for subgraphs.
/// Values are looked up in `env`, then the graph's initializers (never
/// copied), then the enclosing scopes `outer` (innermost first).
pub fn run_graph(graph: &Graph, env: &mut HashMap<String, Tensor>, outer: &[&HashMap<String, Tensor>]) -> Result<(), String> {
    for node in &graph.nodes {
        let mut ins: Vec<Option<&Tensor>> = Vec::with_capacity(node.inputs.len());
        for name in &node.inputs {
            if name.is_empty() {
                ins.push(None);
            } else {
                let t = env.get(name).or_else(|| graph.initializers.get(name)).or_else(|| outer.iter().find_map(|o| o.get(name)));
                ins.push(Some(t.ok_or_else(|| format!("{} ({}): missing input {name}", node.name, node.op_type))?));
            }
        }
        let mut scope: Vec<&HashMap<String, Tensor>> = vec![&*env, &graph.initializers];
        scope.extend_from_slice(outer);
        let t0 = profile_enabled().then(std::time::Instant::now);
        let outs = ops::run_node(node, &ins, &scope).map_err(|e| format!("{} ({}): {e}", node.name, node.op_type))?;
        if let Some(t0) = t0 {
            let mut p = PROFILE.lock().unwrap();
            *p.entry(node.op_type.clone()).or_insert(0.0) += t0.elapsed().as_secs_f64();
        }
        for (name, t) in node.outputs.iter().zip(outs) {
            if !name.is_empty() {
                env.insert(name.clone(), t);
            }
        }
    }
    Ok(())
}
