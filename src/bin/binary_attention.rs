//! The binary attention port, on a command line: `CHECK=1` checks the gradient, and
//! without it the run trains and measures.

fn main() {
    rutrix::hex::binary_attention_run();
}
