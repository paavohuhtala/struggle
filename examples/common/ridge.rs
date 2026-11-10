//! Ridge regression on sibling-centered move values, shared by the heuristic fitting examples.

/// Rows of sibling-centered features and values for one decision.
pub struct Rows {
    pub x: Vec<Vec<f64>>,
    pub y: Vec<f64>,
}

/// Centers the values and features of the moves of one decision, so that only the differences
/// between sibling moves are fitted.
pub fn center<T>(values: &[(f64, T)], extract: impl Fn(&T) -> Vec<f64>) -> Rows {
    let features = values.iter().map(|(_, b)| extract(b)).collect::<Vec<_>>();
    let m = values.len() as f64;
    let k = features[0].len();
    let mean_y = values.iter().map(|(v, _)| v).sum::<f64>() / m;
    let mean_x = (0..k).map(|c| features.iter().map(|f| f[c]).sum::<f64>() / m).collect::<Vec<_>>();
    Rows {
        x: features
            .iter()
            .map(|f| f.iter().zip(&mean_x).map(|(a, b)| a - b).collect())
            .collect(),
        y: values.iter().map(|(v, _)| v - mean_y).collect(),
    }
}

/// Ridge regression without intercept on the rows. `lambda` is relative to the mean diagonal.
pub fn fit(rows: &[&Rows], lambda: f64) -> Vec<f64> {
    let k = rows[0].x[0].len();
    let mut a = vec![0.0; k * k];
    let mut b = vec![0.0; k];
    for r in rows {
        for (xi, yi) in r.x.iter().zip(&r.y) {
            let nonzero = (0..k).filter(|&c| xi[c] != 0.0).collect::<Vec<_>>();
            for &i in &nonzero {
                b[i] += xi[i] * yi;
                for &j in &nonzero {
                    a[i * k + j] += xi[i] * xi[j];
                }
            }
        }
    }
    let mean_diag = (0..k).map(|i| a[i * k + i]).sum::<f64>() / k as f64;
    for i in 0..k {
        a[i * k + i] += lambda * mean_diag + 1e-12;
    }
    solve(a, b, k)
}

pub fn r_squared(rows: &[&Rows], w: &[f64]) -> f64 {
    let (mut total, mut residual) = (0.0, 0.0);
    for r in rows {
        for (xi, yi) in r.x.iter().zip(&r.y) {
            let p: f64 = xi.iter().zip(w).map(|(a, b)| a * b).sum();
            total += yi * yi;
            residual += (yi - p).powi(2);
        }
    }
    1.0 - residual / total
}

/// Gaussian elimination with partial pivoting.
fn solve(mut a: Vec<f64>, mut b: Vec<f64>, k: usize) -> Vec<f64> {
    for col in 0..k {
        let pivot = (col..k)
            .max_by(|&i, &j| a[i * k + col].abs().total_cmp(&a[j * k + col].abs()))
            .unwrap();
        for c in 0..k {
            a.swap(col * k + c, pivot * k + c);
        }
        b.swap(col, pivot);
        for row in col + 1..k {
            let factor = a[row * k + col] / a[col * k + col];
            for c in col..k {
                a[row * k + c] -= factor * a[col * k + c];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; k];
    for row in (0..k).rev() {
        let sum: f64 = (row + 1..k).map(|c| a[row * k + c] * x[c]).sum();
        x[row] = (b[row] - sum) / a[row * k + row];
    }
    x
}
