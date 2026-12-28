//! **A tape of operations, so a model is written once and its derivative comes from the walk.**
//!
//! The hand-written backward pass in `mod.rs` keeps every model in two places: the forward pass, and the gradient of every
//! field written out by hand beside it. Three of the bugs of one night came from that second place, and each one was a
//! field that the forward pass read and the backward pass did not. Here a model is a function of `Var`, and its derivative
//! is that same function walked backwards over the tape: the only thing written by hand is each operation's own vector
//! Jacobian product, once, next to the operation.
//!
//! The tape is a module of its own and the measuring path does not call it yet. A path is only moved onto it when the
//! derivative it produces agrees, element by element, with the derivative that is written by hand today.

/// A value on the tape: the index of the node that produced it.
pub type Var = usize;

/// One operation, with the shape it needs to push a gradient back through.
#[derive(Clone, Debug)]
enum Op {
    /// A value put on the tape from outside: a parameter, an input, a constant.
    Input,
    /// Two vectors added element by element.
    Add,
    /// Two vectors multiplied element by element.
    Mul,
    /// The squashing function, element by element.
    Tanh,
    /// The Gaussian error linear unit, element by element.
    Gelu,
    /// A row normalised to zero mean and one deviation, then scaled and shifted, on rows of `cols`.
    LayerNorm { cols: usize },
    /// `len` elements of a longer vector, starting at `at`.
    Index { at: usize, len: usize },
    /// A product of a `m` by `k` matrix with a `k` by `n` matrix, both row-major.
    MatMul { m: usize, k: usize, n: usize },
    /// Every element of a vector added into one number.
    Sum,
}

struct Node {
    op: Op,
    inputs: Vec<Var>,
    value: Vec<f64>,
}

/// The tape: every node in the order it was made, so a walk backwards visits a node after everything that read it.
#[derive(Default)]
pub struct Tape {
    nodes: Vec<Node>,
}

/// The Gaussian error linear unit, and its derivative, as the model in `mod.rs` writes them.
fn gelu(v: f64) -> f64 {
    0.5 * v * (1.0 + (0.797_884_560_802_865_4 * (v + 0.044_715 * v * v * v)).tanh())
}

fn gelu_back(v: f64) -> f64 {
    let c = 0.797_884_560_802_865_4;
    let inner = c * (v + 0.044_715 * v * v * v);
    let t = inner.tanh();
    let d_inner = c * (1.0 + 3.0 * 0.044_715 * v * v);
    0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * d_inner
}

impl Tape {
    pub fn new() -> Tape {
        Tape { nodes: Vec::new() }
    }

    fn push(&mut self, op: Op, inputs: Vec<Var>, value: Vec<f64>) -> Var {
        self.nodes.push(Node { op, inputs, value });
        self.nodes.len() - 1
    }

    /// A value from outside the tape.
    pub fn input(&mut self, value: Vec<f64>) -> Var {
        self.push(Op::Input, Vec::new(), value)
    }

    /// The value a node holds.
    pub fn value(&self, at: Var) -> &[f64] {
        &self.nodes[at].value
    }

    pub fn add(&mut self, a: Var, b: Var) -> Var {
        let value = self.value(a).iter().zip(self.value(b)).map(|(x, y)| x + y).collect();
        self.push(Op::Add, vec![a, b], value)
    }

    pub fn mul(&mut self, a: Var, b: Var) -> Var {
        let value = self.value(a).iter().zip(self.value(b)).map(|(x, y)| x * y).collect();
        self.push(Op::Mul, vec![a, b], value)
    }

    pub fn tanh(&mut self, a: Var) -> Var {
        let value = self.value(a).iter().map(|x| x.tanh()).collect();
        self.push(Op::Tanh, vec![a], value)
    }

    pub fn gelu(&mut self, a: Var) -> Var {
        let value = self.value(a).iter().map(|x| gelu(*x)).collect();
        self.push(Op::Gelu, vec![a], value)
    }

    /// `y = gain * (x - mean) / sd + bias`, row by row, with the row's own mean and deviation.
    pub fn layer_norm(&mut self, x: Var, gain: Var, bias: Var, cols: usize) -> Var {
        let rows = self.value(x).len() / cols;
        let mut value = vec![0.0f64; rows * cols];
        for r in 0..rows {
            let row = &self.value(x)[r * cols..r * cols + cols];
            let mean = row.iter().sum::<f64>() / cols as f64;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / cols as f64;
            let inv = 1.0 / (var + 1e-5).sqrt();
            for c in 0..cols {
                value[r * cols + c] = self.value(gain)[c] * (row[c] - mean) * inv + self.value(bias)[c];
            }
        }
        self.push(Op::LayerNorm { cols }, vec![x, gain, bias], value)
    }

    /// A window of a longer vector.
    pub fn index(&mut self, a: Var, at: usize, len: usize) -> Var {
        let value = self.value(a)[at..at + len].to_vec();
        self.push(Op::Index { at, len }, vec![a], value)
    }

    /// A product of a `m` by `k` matrix with a `k` by `n` matrix, both row-major.
    pub fn matmul(&mut self, a: Var, b: Var, m: usize, k: usize, n: usize) -> Var {
        let mut value = vec![0.0f64; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f64;
                for t in 0..k {
                    sum += self.value(a)[i * k + t] * self.value(b)[t * n + j];
                }
                value[i * n + j] = sum;
            }
        }
        self.push(Op::MatMul { m, k, n }, vec![a, b], value)
    }

    /// Every element added into one number.
    pub fn sum(&mut self, a: Var) -> Var {
        let total = self.value(a).iter().sum();
        self.push(Op::Sum, vec![a], vec![total])
    }

    /// The gradient of every node with respect to `root`, node by node, zeros for a node the root does not read.
    pub fn backward(&self, root: Var) -> Vec<Vec<f64>> {
        let mut grads = vec![vec![0.0f64; 0]; self.nodes.len()];
        for (at, node) in self.nodes.iter().enumerate() {
            grads[at] = vec![0.0f64; node.value.len()];
        }
        grads[root] = vec![1.0f64; self.nodes[root].value.len()];
        for at in (0..self.nodes.len()).rev() {
            let node = &self.nodes[at];
            let g = grads[at].clone();
            match &node.op {
                Op::Input => {}
                Op::Add => {
                    for (slot, input) in node.inputs.iter().enumerate() {
                        let _ = slot;
                        for (k, value) in g.iter().enumerate() {
                            grads[*input][k] += value;
                        }
                    }
                }
                Op::Mul => {
                    let a = self.value(node.inputs[0]);
                    let b = self.value(node.inputs[1]);
                    for (k, value) in g.iter().enumerate() {
                        grads[node.inputs[0]][k] += value * b[k];
                        grads[node.inputs[1]][k] += value * a[k];
                    }
                }
                Op::Tanh => {
                    for (k, value) in g.iter().enumerate() {
                        let y = node.value[k];
                        grads[node.inputs[0]][k] += value * (1.0 - y * y);
                    }
                }
                Op::Gelu => {
                    for (k, value) in g.iter().enumerate() {
                        grads[node.inputs[0]][k] += value * gelu_back(self.value(node.inputs[0])[k]);
                    }
                }
                Op::LayerNorm { cols } => {
                    let cols = *cols;
                    let rows = node.value.len() / cols;
                    let x = self.value(node.inputs[0]);
                    for r in 0..rows {
                        let row = &x[r * cols..r * cols + cols];
                        let mean = row.iter().sum::<f64>() / cols as f64;
                        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / cols as f64;
                        let inv = 1.0 / (var + 1e-5).sqrt();
                        let mut dnorm = vec![0.0f64; cols];
                        let mut weighted = 0.0f64;
                        for c in 0..cols {
                            let go = g[r * cols + c];
                            grads[node.inputs[1]][c] += go * (row[c] - mean) * inv;
                            grads[node.inputs[2]][c] += go;
                            dnorm[c] = go * self.value(node.inputs[1])[c];
                            weighted += dnorm[c] * (row[c] - mean) * inv;
                        }
                        let total: f64 = dnorm.iter().sum();
                        for c in 0..cols {
                            grads[node.inputs[0]][r * cols + c] += inv * dnorm[c]
                                - inv * total / cols as f64
                                - (row[c] - mean) * inv * inv * weighted / cols as f64;
                        }
                    }
                }
                Op::Index { at, len } => {
                    let at = *at;
                    for k in 0..*len {
                        grads[node.inputs[0]][at + k] += g[k];
                    }
                }
                Op::MatMul { m, k, n } => {
                    let (m, k, n) = (*m, *k, *n);
                    let a = self.value(node.inputs[0]);
                    let b = self.value(node.inputs[1]);
                    for i in 0..m {
                        for t in 0..k {
                            let mut sum = 0.0f64;
                            for j in 0..n {
                                sum += g[i * n + j] * b[t * n + j];
                            }
                            grads[node.inputs[0]][i * k + t] += sum;
                        }
                    }
                    for t in 0..k {
                        for j in 0..n {
                            let mut sum = 0.0f64;
                            for i in 0..m {
                                sum += a[i * k + t] * g[i * n + j];
                            }
                            grads[node.inputs[1]][t * n + j] += sum;
                        }
                    }
                }
                Op::Sum => {
                    for k in 0..grads[node.inputs[0]].len() {
                        grads[node.inputs[0]][k] += g[0];
                    }
                }
            }
        }
        grads
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The numeric derivative of the root with respect to every element of one node, by a central difference.
    fn numeric(build: &dyn Fn(&[f64]) -> f64, at: &[f64], h: f64) -> Vec<f64> {
        let mut out = Vec::with_capacity(at.len());
        for i in 0..at.len() {
            let mut up = at.to_vec();
            let mut down = at.to_vec();
            up[i] += h;
            down[i] -= h;
            out.push((build(&up) - build(&down)) / (2.0 * h));
        }
        out
    }

    fn worst(got: &[f64], want: &[f64]) -> f64 {
        got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max)
    }

    /// The squashing function: the derivative the tape pushes back is the numeric one, element by element.
    #[test]
    fn the_tape_derivative_of_tanh_is_the_numeric_one() {
        let x = [-1.3, -0.4, 0.0, 0.7, 2.1];
        let mut tape = Tape::new();
        let a = tape.input(x.to_vec());
        let y = tape.tanh(a);
        let root = tape.sum(y);
        let g = tape.backward(root);
        let build = |v: &[f64]| -> f64 {
            let mut t = Tape::new();
            let a = t.input(v.to_vec());
            let y = t.tanh(a);
            let r = t.sum(y);
            t.value(r)[0]
        };
        let want = numeric(&build, &x, 1e-6);
        let gap = worst(&g[a], &want);
        println!("TEST|tanh on {} elements|worst element gap {gap:.3e}|measured", x.len());
        assert!(gap < 1e-8, "tanh derivative is off by {gap:e}");
    }

    /// The Gaussian error linear unit, the same way.
    #[test]
    fn the_tape_derivative_of_gelu_is_the_numeric_one() {
        let x = [-2.0, -0.5, 0.0, 0.9, 1.7];
        let mut tape = Tape::new();
        let a = tape.input(x.to_vec());
        let y = tape.gelu(a);
        let root = tape.sum(y);
        let g = tape.backward(root);
        let build = |v: &[f64]| -> f64 {
            let mut t = Tape::new();
            let a = t.input(v.to_vec());
            let y = t.gelu(a);
            let r = t.sum(y);
            t.value(r)[0]
        };
        let want = numeric(&build, &x, 1e-6);
        let gap = worst(&g[a], &want);
        println!("TEST|gelu on {} elements|worst element gap {gap:.3e}|measured", x.len());
        assert!(gap < 1e-7, "gelu derivative is off by {gap:e}");
    }

    /// The layer normalisation: the row's mean and deviation move with every element, so this is the operation the
    /// hand-written pass got wrong. Both the row and the gain and the bias are checked, element by element.
    #[test]
    fn the_tape_derivative_of_layer_norm_is_the_numeric_one() {
        let x = [0.3, -1.2, 0.8, 2.0, -0.4, 0.1];
        let gain = [1.1, 0.9, 1.3];
        let bias = [0.2, -0.1, 0.05];
        let cols = 3usize;
        let run = |x: &[f64], gain: &[f64], bias: &[f64]| -> (Vec<f64>, Vec<f64>, Vec<f64>) {
            let mut t = Tape::new();
            let a = t.input(x.to_vec());
            let g = t.input(gain.to_vec());
            let b = t.input(bias.to_vec());
            let y = t.layer_norm(a, g, b, cols);
            let root = t.sum(y);
            let grads = t.backward(root);
            (grads[a].clone(), grads[g].clone(), grads[b].clone())
        };
        let (dx, dg, db) = run(&x, &gain, &bias);
        let build = |x: &[f64], gain: &[f64], bias: &[f64]| -> f64 {
            let mut t = Tape::new();
            let a = t.input(x.to_vec());
            let g = t.input(gain.to_vec());
            let b = t.input(bias.to_vec());
            let y = t.layer_norm(a, g, b, cols);
            let r = t.sum(y);
            t.value(r)[0]
        };
        let want_x = numeric(&|v| build(v, &gain, &bias), &x, 1e-6);
        let want_g = numeric(&|v| build(&x, v, &bias), &gain, 1e-6);
        let want_b = numeric(&|v| build(&x, &gain, v), &bias, 1e-6);
        let gap = worst(&dx, &want_x).max(worst(&dg, &want_g)).max(worst(&db, &want_b));
        println!(
            "TEST|layer_norm on {} elements in {} rows|worst element gap {gap:.3e}|the row, the gain and the bias|measured",
            x.len(),
            x.len() / cols
        );
        assert!(gap < 1e-7, "layer_norm derivative is off by {gap:e}");
    }

    /// A window of a vector: the gradient lands at the window's own place and nowhere else.
    #[test]
    fn the_tape_derivative_of_a_window_is_the_numeric_one() {
        let x = [0.5, -0.7, 1.4, 0.2, -1.1];
        let at = 1usize;
        let len = 3usize;
        let mut tape = Tape::new();
        let a = tape.input(x.to_vec());
        let y = tape.index(a, at, len);
        let root = tape.sum(y);
        let g = tape.backward(root);
        let want = [0.0, 1.0, 1.0, 1.0, 0.0];
        let gap = worst(&g[a], &want);
        println!("TEST|a window of {len} at {at}|worst element gap {gap:.3e}|measured");
        assert!(gap == 0.0, "the window's gradient is off by {gap:e}");
    }

    /// An element-wise sum and an element-wise product: the two operations every other one is built on, checked on both
    /// of their inputs so neither one is a name with nothing under it.
    #[test]
    fn the_tape_derivative_of_a_sum_and_a_product_is_the_numeric_one() {
        let x = [0.6, -1.1, 0.9];
        let y = [-0.3, 0.4, 1.5];
        let run = |x: &[f64], y: &[f64]| -> (Vec<f64>, Vec<f64>) {
            let mut t = Tape::new();
            let a = t.input(x.to_vec());
            let b = t.input(y.to_vec());
            let sum = t.add(a, b);
            let squashed = t.tanh(b);
            let z = t.mul(sum, squashed);
            let r = t.sum(z);
            let grads = t.backward(r);
            (grads[a].clone(), grads[b].clone())
        };
        let (dx, dy) = run(&x, &y);
        let build = |x: &[f64], y: &[f64]| -> f64 {
            let mut t = Tape::new();
            let a = t.input(x.to_vec());
            let b = t.input(y.to_vec());
            let sum = t.add(a, b);
            let squashed = t.tanh(b);
            let z = t.mul(sum, squashed);
            let r = t.sum(z);
            t.value(r)[0]
        };
        let want_x = numeric(&|v| build(v, &y), &x, 1e-6);
        let want_y = numeric(&|v| build(&x, v), &y, 1e-6);
        let gap = worst(&dx, &want_x).max(worst(&dy, &want_y));
        println!("TEST|a sum times a squashed input on {} elements|worst element gap {gap:.3e}|measured", x.len());
        assert!(gap < 1e-8, "the sum and the product are off by {gap:e}");
    }

    /// A product and an element-wise product together: the two shapes that every other operation is built on.
    #[test]
    fn the_tape_derivative_of_a_product_is_the_numeric_one() {
        let a = [0.4, -0.9, 1.2, 0.3];
        let b = [1.1, 0.7, -0.5, 0.8];
        let (m, k, n) = (2usize, 2usize, 2usize);
        let run = |a: &[f64], b: &[f64]| -> (Vec<f64>, Vec<f64>) {
            let mut t = Tape::new();
            let x = t.input(a.to_vec());
            let w = t.input(b.to_vec());
            let y = t.matmul(x, w, m, k, n);
            let z = t.tanh(y);
            let r = t.sum(z);
            let grads = t.backward(r);
            (grads[x].clone(), grads[w].clone())
        };
        let (dx, dw) = run(&a, &b);
        let build = |a: &[f64], b: &[f64]| -> f64 {
            let mut t = Tape::new();
            let x = t.input(a.to_vec());
            let w = t.input(b.to_vec());
            let y = t.matmul(x, w, m, k, n);
            let z = t.tanh(y);
            let r = t.sum(z);
            t.value(r)[0]
        };
        let want_x = numeric(&|v| build(v, &b), &a, 1e-6);
        let want_w = numeric(&|v| build(&a, v), &b, 1e-6);
        let gap = worst(&dx, &want_x).max(worst(&dw, &want_w));
        println!("TEST|a {m} by {k} product of a {k} by {n}, squashed|worst element gap {gap:.3e}|measured");
        assert!(gap < 1e-7, "the product's derivative is off by {gap:e}");
    }
}
