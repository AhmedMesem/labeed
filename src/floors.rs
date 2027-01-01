/// **The floor a difference is read against, by the kind of arm that made it.** One number for every arm is how a spread
/// measured on a structural change came to be quoted for a change that does not touch the shape: the two are not the same
/// measurement, and a line that prices a change has to say which one it used. Both numbers were read on this ground -
/// three seeds of a structural arm spread `0.0281` and three of the base `0.0020` - and a kind with nothing behind it
/// would carry no floor rather than borrow the base's.
/// **The two kinds of arm.** A change to the shape - a width, an alphabet, an activation, a layer - makes the run
/// itself more variable than a change to a value inside the same shape.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Architectural,
    Value,
}
/// **The floor, in bits a position.** `None` is an arm nothing has measured, and it is not the base's number.
pub fn of(kind: Kind) -> Option<f64> {
    match kind {
        Kind::Architectural => Some(0.0281),
        Kind::Value => Some(0.0020),
    }
}
