//! A pure-Rust ONNX interpreter covering exactly the operators used by
//! RTranslator's Whisper / NLLB models (replacing ONNX Runtime). Every
//! operator is validated node by node against onnxruntime.

pub mod model;
pub mod ops;
pub mod contrib;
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
        run_graph(&self.model.graph, &mut env, None)?;
        self.model.graph.outputs.iter().map(|o| env.get(o).cloned().ok_or_else(|| format!("output {o} not produced"))).collect()
    }

    /// Runs the graph and returns every intermediate value (for testing).
    pub fn run_all(&self, inputs: HashMap<String, Tensor>) -> Result<HashMap<String, Tensor>, String> {
        let mut env = inputs;
        run_graph(&self.model.graph, &mut env, None)?;
        Ok(env)
    }
}

/// Executes `graph` in node order (ONNX graphs are topologically sorted).
/// `outer` gives read access to the enclosing scope for subgraphs.
pub fn run_graph(graph: &Graph, env: &mut HashMap<String, Tensor>, outer: Option<&HashMap<String, Tensor>>) -> Result<(), String> {
    for (k, v) in &graph.initializers {
        env.entry(k.clone()).or_insert_with(|| v.clone());
    }
    for node in &graph.nodes {
        let mut ins: Vec<Option<&Tensor>> = Vec::with_capacity(node.inputs.len());
        for name in &node.inputs {
            if name.is_empty() {
                ins.push(None);
            } else {
                let t = env.get(name).or_else(|| outer.and_then(|o| o.get(name)));
                ins.push(Some(t.ok_or_else(|| format!("{} ({}): missing input {name}", node.name, node.op_type))?));
            }
        }
        let scope: &HashMap<String, Tensor> = env;
        let outs = ops::run_node(node, &ins, scope).map_err(|e| format!("{} ({}): {e}", node.name, node.op_type))?;
        for (name, t) in node.outputs.iter().zip(outs) {
            if !name.is_empty() {
                env.insert(name.clone(), t);
            }
        }
    }
    Ok(())
}
