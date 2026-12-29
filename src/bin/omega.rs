//! **The ring the whole model would live in.** A weight and a state are points of the Eisenstein integers with real
//! coordinates, `a + b*w` with `w` the third root of unity, and the product is
//! `(a*c - b*d) + (a*d + b*c - b*d) * w`, which is the one relation `w*w = -1 - w` written out. The price is read in
//! `f64`; the arithmetic here is `f64` too, so nothing is rounded and the backward pass is the one the float model has.

/// A point `a + b*w`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub a: f64,
    pub b: f64,
}

impl Point {
    pub fn new(a: f64, b: f64) -> Point {
        Point { a, b }
    }

    pub fn zero() -> Point {
        Point { a: 0.0, b: 0.0 }
    }


    /// The conjugate `a + b*w^2 = (a - b) - b*w`, which is the inverse up to the norm.
    pub fn conj(self) -> Point {
        Point::new(self.a - self.b, -self.b)
    }

    /// `a*a - a*b + b*b`, the norm `x * conj(x)` this product gives: the conjugate of `a + b*w` is `(a - b) - b*w`,
    /// and the two multiply to a real number.
    pub fn norm(self) -> f64 {
        self.a * self.a - self.a * self.b + self.b * self.b
    }

    /// The same multiplication written as the two-by-two real matrix it is, so a test can hold the two against each other.
    pub fn block(self) -> [[f64; 2]; 2] {
        [[self.a, -self.b], [self.b, self.a - self.b]]
    }
}

impl std::ops::Add for Point {
    type Output = Point;
    fn add(self, other: Point) -> Point {
        Point::new(self.a + other.a, self.b + other.b)
    }
}

impl std::ops::Sub for Point {
    type Output = Point;
    fn sub(self, other: Point) -> Point {
        Point::new(self.a - other.a, self.b - other.b)
    }
}

impl std::ops::Mul for Point {
    type Output = Point;
    /// `(a*c - b*d) + (a*d + b*c - b*d)w`, four multiplications and no division.
    fn mul(self, other: Point) -> Point {
        Point::new(
            self.a * other.a - self.b * other.b,
            self.a * other.b + self.b * other.a - self.b * other.b,
        )
    }
}


/// **The gradient pairing, in the ring.** For `y = w * x` with `w = (a, b)` and `x = (c, d)`, the two real numbers
/// `y = (a*c - b*d, a*d + b*c - b*d)` give `dL/da = ya*c + yb*d` and `dL/db = -ya*d + yb*(c - d)` against a gradient
/// `(ya, yb)` on the output. That is the only derivative rule the ring needs, and the finite difference below holds it.
pub fn pairing(gradient: Point, x: Point) -> Point {
    Point::new(
        gradient.a * x.a + gradient.b * x.b,
        -gradient.a * x.b + gradient.b * (x.a - x.b),
    )
}

/// A dense layer of points: `y = W x`, the same shape a float layer has, with every entry two numbers.
pub struct Dense {
    pub rows: usize,
    pub cols: usize,
    pub w: Vec<Point>,
}

impl Dense {
    pub fn zeros(rows: usize, cols: usize) -> Dense {
        Dense { rows, cols, w: vec![Point::zero(); rows * cols] }
    }

    pub fn apply(&self, x: &[Point]) -> Vec<Point> {
        (0..self.rows)
            .map(|i| dot(&self.w[i * self.cols..(i + 1) * self.cols], x))
            .collect()
    }

    /// The gradient on the input and on the weights, both read through the pairing: the ring is commutative, so the
    /// weight's gradient is the output's gradient against the input and the input's is the weight against the output.
    pub fn backward(&self, x: &[Point], gradient: &[Point]) -> (Vec<Point>, Vec<Point>) {
        let mut dx = vec![Point::zero(); self.cols];
        let mut dw = vec![Point::zero(); self.rows * self.cols];
        for i in 0..self.rows {
            for j in 0..self.cols {
                dw[i * self.cols + j] = pairing(gradient[i], x[j]);
                dx[j] = dx[j] + pairing(gradient[i], self.w[i * self.cols + j]);
            }
        }
        (dx, dw)
    }
}


/// The identity the model would be built on, printed so a run says which ring it is in: `w*w = -1 - w`, the norm
/// multiplies, and the block form of the product agrees with the product.
fn main() {
    let w = Point::new(0.0, 1.0);
    let square = w * w;
    println!(
        "OMEGA|w*w = ({:.1}) + ({:.1})w|the relation the ring rests on|measured",
        square.a, square.b
    );
}

/// A row of points times a column of points: the sum of the products, in the ring.
pub fn dot(row: &[Point], column: &[Point]) -> Point {
    let mut sum = Point::zero();
    for (w, x) in row.iter().zip(column.iter()) {
        sum = sum + *w * *x;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `w*w = -1 - w`, which is what makes the ring the Eisenstein integers and not the complex numbers.
    #[test]
    fn w_squared_is_minus_one_minus_w() {
        let w = Point::new(0.0, 1.0);
        let square = w * w;
        assert!((square.a + 1.0).abs() < 1e-12 && (square.b + 1.0).abs() < 1e-12);
    }

    /// The multiplication and its two-by-two block form agree on a grid, so the ring and the real matrix are one map.
    #[test]
    fn the_block_form_is_the_same_product() {
        let values = [-2.0, -0.5, 0.0, 1.0, 3.25];
        for &a in &values {
            for &b in &values {
                let w = Point::new(a, b);
                let block = w.block();
                for &c in &values {
                    for &d in &values {
                        let x = Point::new(c, d);
                        let product = w * x;
                        let real = block[0][0] * c + block[0][1] * d;
                        let imag = block[1][0] * c + block[1][1] * d;
                        assert!((product.a - real).abs() < 1e-12);
                        assert!((product.b - imag).abs() < 1e-12);
                    }
                }
            }
        }
    }

    /// The norm is multiplicative, `N(xy) = N(x)N(y)`, which is the property the lattice geometry rests on.
    #[test]
    fn the_norm_multiplies() {
        let x = Point::new(2.0, -1.0);
        let y = Point::new(0.5, 1.5);
        let left = (x * y).norm();
        let right = x.norm() * y.norm();
        assert!((left - right).abs() < 1e-9);
    }

    /// A point times its conjugate is its norm, a real number: the inverse is the conjugate over the norm.
    #[test]
    fn the_conjugate_gives_the_norm() {
        let x = Point::new(1.5, -2.25);
        let product = x * x.conj();
        assert!((product.a - x.norm()).abs() < 1e-9 && product.b.abs() < 1e-9);
    }

    /// The weight gradient the pairing gives is the gradient of the loss a finite difference finds, on both coordinates,
    /// which is what makes the backward pass of a ring layer the same code as the float one.
    #[test]
    fn the_weight_gradient_is_the_finite_difference() {
        let mut layer = Dense::zeros(2, 3);
        for (i, w) in layer.w.iter_mut().enumerate() {
            *w = Point::new(0.3 * (i as f64 + 1.0) - 0.7, 0.2 * (i as f64) - 0.4);
        }
        let x: Vec<Point> = (0..3).map(|j| Point::new(0.5 - 0.1 * j as f64, 0.25 * j as f64)).collect();
        let gradient: Vec<Point> = (0..2).map(|i| Point::new(0.7 - 0.2 * i as f64, -0.3 + 0.1 * i as f64)).collect();
        let (_, dw) = layer.backward(&x, &gradient);
        let loss = |layer: &Dense| -> f64 {
            let y = layer.apply(&x);
            y.iter().zip(gradient.iter()).map(|(a, b)| a.a * b.a + a.b * b.b).sum()
        };
        let step = 1e-6;
        for index in 0..layer.w.len() {
            for coordinate in 0..2 {
                let saved = layer.w[index];
                let mut plus = saved;
                let mut minus = saved;
                if coordinate == 0 {
                    plus.a += step;
                    minus.a -= step;
                } else {
                    plus.b += step;
                    minus.b -= step;
                }
                layer.w[index] = plus;
                let high = loss(&layer);
                layer.w[index] = minus;
                let low = loss(&layer);
                layer.w[index] = saved;
                let numeric = (high - low) / (2.0 * step);
                let analytic = if coordinate == 0 { dw[index].a } else { dw[index].b };
                assert!((numeric - analytic).abs() < 1e-6, "weight {index} coordinate {coordinate}: {numeric} against {analytic}");
            }
        }
    }

    /// The same for the gradient that goes back to the input, so a stack of ring layers can be trained.
    #[test]
    fn the_input_gradient_is_the_finite_difference() {
        let mut layer = Dense::zeros(2, 3);
        for (i, w) in layer.w.iter_mut().enumerate() {
            *w = Point::new(0.4 - 0.15 * i as f64, -0.2 + 0.05 * i as f64);
        }
        let mut x: Vec<Point> = (0..3).map(|j| Point::new(0.6 - 0.2 * j as f64, 0.1 * j as f64)).collect();
        let gradient: Vec<Point> = (0..2).map(|i| Point::new(0.5 + 0.1 * i as f64, 0.3 - 0.2 * i as f64)).collect();
        let (dx, _) = layer.backward(&x, &gradient);
        let loss = |x: &Vec<Point>| -> f64 {
            let y = layer.apply(x);
            y.iter().zip(gradient.iter()).map(|(a, b)| a.a * b.a + a.b * b.b).sum()
        };
        let step = 1e-6;
        for index in 0..x.len() {
            for coordinate in 0..2 {
                let saved = x[index];
                let mut plus = x.clone();
                let mut minus = x.clone();
                if coordinate == 0 {
                    plus[index].a += step;
                    minus[index].a -= step;
                } else {
                    plus[index].b += step;
                    minus[index].b -= step;
                }
                let numeric = (loss(&plus) - loss(&minus)) / (2.0 * step);
                let analytic = if coordinate == 0 { dx[index].a } else { dx[index].b };
                assert!((numeric - analytic).abs() < 1e-6, "input {index} coordinate {coordinate}: {numeric} against {analytic}");
                x[index] = saved;
            }
        }
    }
}
