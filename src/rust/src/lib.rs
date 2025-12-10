use extendr_api::prelude::*;
use nalgebra::DMatrix;
use rand::prelude::*;
use rand::distr::Uniform;
use std::collections::HashMap;

type StdResult<T, E> = std::result::Result<T, E>;

// probability levels for critical values
const PROBAS: [f64; 15] = [
    0.001, 0.005, 0.01, 0.025, 0.05, 0.10, 0.20, 0.50, 0.80, 0.90, 0.95, 0.975, 0.99, 0.995, 0.999,
];

type CoeffMap = HashMap<&'static str, HashMap<u32, (Vec<f64>, Vec<f64>)>>;

fn proba_key(p: f64) -> u32 {
    (p * 1000.0).round() as u32
}

// ols regression result
struct OlsResult {
    params: Vec<f64>,
    residuals: Vec<f64>,
    t_stats: Vec<f64>,
    r_squared: f64,
    adj_r_squared: f64,
    f_stat: f64,
    dw_stat: f64,
    mse: f64,
    nreg: usize,
    lags: usize,
    ic: f64,
}

fn fit_ols(y: &[f64], x: &DMatrix<f64>) -> StdResult<OlsResult, &'static str> {
    let n = y.len();
    let k = x.ncols();

    if n != x.nrows() {
        return Err("dimension mismatch");
    }
    if n <= k {
        return Err("insufficient data");
    }

    // beta = (X'X)^-1 X'y
    let y_vec = nalgebra::DVector::from_column_slice(y);
    let xtx = x.transpose() * x;
    let xtx_inv = xtx.try_inverse().ok_or("matrix inversion failed")?;
    let xty = x.transpose() * &y_vec;
    let beta = &xtx_inv * xty;

    let y_hat = x * &beta;
    let residuals: Vec<f64> = y.iter().zip(y_hat.iter()).map(|(yi, yhi)| yi - yhi).collect();

    // sum of squared errors and total
    let sse: f64 = residuals.iter().map(|r| r * r).sum();
    let y_mean: f64 = y.iter().sum::<f64>() / n as f64;
    let sst: f64 = y.iter().map(|yi| (yi - y_mean).powi(2)).sum();

    let df = n - k;
    let mse = sse / df as f64;
    let r_squared = if sst > 0.0 { 1.0 - sse / sst } else { 0.0 };
    let adj_r_squared = 1.0 - (1.0 - r_squared) * (n - 1) as f64 / df as f64;

    // t-statistics for each coefficient
    let var_beta = mse * xtx_inv.diagonal();
    let t_stats: Vec<f64> = beta
        .iter()
        .zip(var_beta.iter())
        .map(|(b, v)| if *v > 0.0 { b / v.sqrt() } else { 0.0 })
        .collect();

    let f_stat = if k > 1 && sst > 0.0 {
        ((sst - sse) / (k - 1) as f64) / mse
    } else {
        0.0
    };

    // durbin-watson statistic
    let dw_stat = if residuals.len() > 1 {
        let num: f64 = residuals.windows(2).map(|w| (w[1] - w[0]).powi(2)).sum();
        num / sse
    } else {
        0.0
    };

    Ok(OlsResult {
        params: beta.iter().copied().collect(),
        residuals,
        t_stats,
        r_squared,
        adj_r_squared,
        f_stat,
        dw_stat,
        mse,
        nreg: k,
        lags: 0,
        ic: 0.0,
    })
}

// builds y = diff(data) and x = [lagged level, deterministics, lagged diffs]
fn build_adf_matrix(data: &[f64], lags: usize, trend_npar: usize) -> (Vec<f64>, DMatrix<f64>) {
    let nobs = data.len();
    let nr = nobs - lags - 1;
    let nc = trend_npar + lags;

    let mut y = Vec::with_capacity(nr);
    let mut x_data = Vec::with_capacity(nr * nc);

    for i in 0..nr {
        let idx = i + lags;
        y.push(data[idx + 1] - data[idx]);

        // lagged level
        x_data.push(data[idx]);

        // deterministic terms: constant, trend, trend^2
        if trend_npar >= 2 {
            x_data.push(1.0);
            if trend_npar >= 3 {
                x_data.push((i + 1) as f64);
                if trend_npar == 4 {
                    let t = (i + 1) as f64;
                    x_data.push(t * t);
                }
            }
        }

        // lagged differences
        for j in 0..lags {
            let diff_idx = idx - j;
            x_data.push(data[diff_idx] - data[diff_idx - 1]);
        }
    }

    let x = DMatrix::from_row_slice(nr, nc, &x_data);
    (y, x)
}

fn trend_npar(trend: &str) -> usize {
    match trend {
        "nc" => 1,
        "c" => 2,
        "ct" => 3,
        "ctt" => 4,
        _ => 2,
    }
}

fn compute_default_lags(nobs: usize, lags_type: &str) -> usize {
    let factor = if lags_type == "short" { 4.0 } else { 12.0 };
    (factor * (0.01 * nobs as f64).powf(0.25)) as usize
}

fn compute_ic(ols: &OlsResult, method: &str, max_lags: usize, data: &[f64]) -> f64 {
    let n = ols.residuals.len();
    let k = ols.nreg;
    let offset = max_lags - ols.lags;
    let effective_n = n - offset;

    if effective_n == 0 {
        return f64::INFINITY;
    }

    let resid_slice = &ols.residuals[offset..];
    let sigma2: f64 = resid_slice.iter().map(|r| r * r).sum::<f64>() / effective_n as f64;
    let factor = 1.0 / effective_n as f64;

    let cc = match method {
        "BIC" | "MBIC" => (effective_n as f64).ln(),
        "HQC" | "MHQC" => 2.0 * (effective_n as f64).ln().ln(),
        _ => 2.0,
    };

    let is_modified = matches!(method, "MAIC" | "MBIC" | "MHQC");

    if is_modified {
        let nobs = data.len();
        let data_slice = &data[max_lags..nobs - 1];
        let y2: f64 = data_slice.iter().map(|&d| d * d).sum();
        let rho = ols.params[0];
        let tau = rho * rho * y2 / sigma2;
        sigma2.ln() + cc * (tau + ols.lags as f64) * factor
    } else {
        sigma2.ln() + cc * k as f64 * factor
    }
}

// selects optimal lag length using information criteria or t-stat method
fn optimize_lags(
    data: &[f64],
    max_lags: usize,
    method: &str,
    trend: &str,
) -> StdResult<(OlsResult, usize), &'static str> {
    let npar = trend_npar(trend);
    let nobs = data.len();

    if nobs < max_lags + npar + 2 {
        return Err("insufficient data");
    }

    let (y_full, x_full) = build_adf_matrix(data, max_lags, npar);
    let nr = nobs - max_lags - 1;

    let mut best_ic = f64::INFINITY;
    let mut best_ols: Option<OlsResult> = None;
    let mut best_lags = 0;

    // t-stat method: start from max lags, stop when last lag is significant
    if method == "t-stat" {
        let level = 1.64;
        for lag in (0..=max_lags).rev() {
            let nc = npar + lag;
            let mut x_rows = Vec::with_capacity(nr * nc);
            for i in 0..nr {
                for j in 0..nc {
                    x_rows.push(x_full[(i, j)]);
                }
            }
            let x = DMatrix::from_row_slice(nr, nc, &x_rows);
            let mut ols = fit_ols(&y_full, &x)?;
            ols.lags = lag;

            if lag > 0 && ols.t_stats[npar + lag - 1].abs() > level {
                return Ok((ols, lag));
            }
            if lag == 0 {
                best_ols = Some(ols);
                best_lags = 0;
            }
        }
    } else {
        // information criterion method: minimize aic/bic/hqc
        for lag in 0..=max_lags {
            let nc = npar + lag;
            let mut x_rows = Vec::with_capacity(nr * nc);
            for i in 0..nr {
                for j in 0..nc {
                    x_rows.push(x_full[(i, j)]);
                }
            }
            let x = DMatrix::from_row_slice(nr, nc, &x_rows);
            let mut ols = fit_ols(&y_full, &x)?;
            ols.lags = lag;

            let ic = compute_ic(&ols, method, max_lags, data);
            ols.ic = ic;

            if ic < best_ic {
                best_ic = ic;
                best_ols = Some(ols);
                best_lags = lag;
            }
        }
    }

    best_ols.map(|ols| (ols, best_lags)).ok_or("empty data")
}

fn run_adf_regression(data: &[f64], lags: usize, trend: &str) -> StdResult<OlsResult, &'static str> {
    let npar = trend_npar(trend);
    let nobs = data.len();

    if nobs < lags + npar + 2 {
        return Err("insufficient data");
    }

    let (y, x) = build_adf_matrix(data, lags, npar);
    let mut ols = fit_ols(&y, &x)?;
    ols.lags = lags;
    Ok(ols)
}

// gls detrending for dfgls test (elliott, rothenberg, stock 1996)
fn gls_detrend(data: &[f64], trend: &str) -> StdResult<Vec<f64>, &'static str> {
    let nobs = data.len();

    // local-to-unity parameter depends on trend specification
    let (alpha, nc) = match trend {
        "ct" => (1.0 - 13.5 / nobs as f64, 2),
        "c" => (1.0 - 7.0 / nobs as f64, 1),
        _ => return Err("invalid trend for gls detrend"),
    };

    // quasi-difference the data and regressors
    let mut u_data = Vec::with_capacity(nobs * nc);
    let mut v = Vec::with_capacity(nobs);

    v.push(data[0]);
    u_data.push(1.0);
    if nc == 2 {
        u_data.push(1.0);
    }

    for i in 1..nobs {
        v.push(data[i] - alpha * data[i - 1]);
        u_data.push(1.0 - alpha);
        if nc == 2 {
            let t = (i + 1) as f64;
            u_data.push(t - alpha * i as f64);
        }
    }

    // regress quasi-differenced data on quasi-differenced deterministics
    let u = DMatrix::from_row_slice(nobs, nc, &u_data);
    let ols = fit_ols(&v, &u)?;

    // subtract fitted trend from original data
    let detrended: Vec<f64> = data
        .iter()
        .enumerate()
        .map(|(i, &d)| {
            let mut fitted = ols.params[0];
            if nc == 2 {
                fitted += ols.params[1] * (i + 1) as f64;
            }
            d - fitted
        })
        .collect();

    Ok(detrended)
}

// response surface coefficients for critical value computation
// format: (beta coefficients for 1/n terms, gamma coefficients for lags/n terms)
fn get_adf_coefficients() -> CoeffMap {
    let mut map: CoeffMap = HashMap::new();

    let mut nc: HashMap<u32, (Vec<f64>, Vec<f64>)> = HashMap::new();
    nc.insert(proba_key(0.001), (vec![-3.281702, -4.768726, -272.9072, 5579.295, -45226.96], vec![0.5493214, -2.698764]));
    nc.insert(proba_key(0.005), (vec![-2.794503, -3.1995, -146.9075, 3099.156, -24497.04], vec![0.5505589, -2.085242]));
    nc.insert(proba_key(0.01), (vec![-2.561287, -2.142564, -121.1985, 2584.976, -20410.33], vec![0.4760427, -1.539142]));
    nc.insert(proba_key(0.025), (vec![-2.223917, -0.6914316, -111.5947, 2411.508, -17908.34], vec![0.4181673, -1.186685]));
    nc.insert(proba_key(0.05), (vec![-1.936403, -1.176172, -4.937049], vec![0.4133739, -1.106667]));
    nc.insert(proba_key(0.10), (vec![-1.61316, -0.3324831, -1.810886], vec![0.346874, -0.7603873]));
    nc.insert(proba_key(0.20), (vec![-1.232539, 0.6746855, -2.034739], vec![0.2687615, -0.4501587]));
    nc.insert(proba_key(0.50), (vec![-0.5019654, 4.022296, -26.36976], vec![0.2869943, 0.03450908]));
    nc.insert(proba_key(0.80), (vec![0.4032327, 4.540675, -33.07985], vec![0.5776706, 0.2456931]));
    nc.insert(proba_key(0.90), (vec![0.8867146, 4.419886, -29.49461], vec![0.741675, -0.1049857]));
    nc.insert(proba_key(0.95), (vec![1.281964, 4.550459, -25.75607], vec![0.8509155, -0.4257711]));
    nc.insert(proba_key(0.975), (vec![1.621407, 4.919284, -21.08875], vec![0.9096531, -0.6824688]));
    nc.insert(proba_key(0.99), (vec![2.013246, 5.729489, -14.25646], vec![0.9222194, -0.6803509]));
    nc.insert(proba_key(0.995), (vec![2.278707, 6.459439, -6.844265], vec![0.9229393, -0.58905]));
    nc.insert(proba_key(0.999), (vec![2.82238, 8.798691, 15.4077], vec![0.8097516, 0.076346]));
    map.insert("nc", nc);

    let mut c: HashMap<u32, (Vec<f64>, Vec<f64>)> = HashMap::new();
    c.insert(proba_key(0.001), (vec![-4.093629, -10.95619, -201.1707, 4059.445, -47421.5], vec![1.135068, -5.529418]));
    c.insert(proba_key(0.005), (vec![-3.644943, -7.32321, -133.5845, 3116.307, -34229.66], vec![0.9485738, -3.219351]));
    c.insert(proba_key(0.01), (vec![-3.431418, -5.638492, -117.5981, 2807.583, -28966.07], vec![0.8777557, -2.478217]));
    c.insert(proba_key(0.025), (vec![-3.122512, -4.084893, -56.41564, 1374.696, -15404.28], vec![0.7851985, -1.540707]));
    c.insert(proba_key(0.05), (vec![-2.861234, -3.352301, 14.44003, -393.0152], vec![0.7401921, -1.162586]));
    c.insert(proba_key(0.10), (vec![-2.56724, -1.456952, -11.77928], vec![0.6391723, -0.5805052]));
    c.insert(proba_key(0.20), (vec![-2.21775, -0.4380315, -5.553964], vec![0.5146035, 0.07913832]));
    c.insert(proba_key(0.50), (vec![-1.565026, 0.5520032, 0.3320911], vec![0.2884884, 1.558016]));
    c.insert(proba_key(0.80), (vec![-0.8648469, 1.248728, 0.2664044], vec![1.179858, 1.250165]));
    c.insert(proba_key(0.90), (vec![-0.4406348, 1.649804, -3.58948], vec![1.939274, 0.2523149]));
    c.insert(proba_key(0.95), (vec![-0.07812974, 1.893762, -6.304656], vec![2.639824, -0.7719409]));
    c.insert(proba_key(0.975), (vec![0.239394, 2.14986, -8.572655], vec![3.330538, -1.912599]));
    c.insert(proba_key(0.99), (vec![0.6091726, 2.496982, -7.439446], vec![4.225463, -3.616533]));
    c.insert(proba_key(0.995), (vec![0.8727442, 2.782866, -3.652689], vec![4.964644, -5.234823]));
    c.insert(proba_key(0.999), (vec![1.395089, 3.452474, 7.935395], vec![6.669919, -9.517938]));
    map.insert("c", c);

    let mut ct: HashMap<u32, (Vec<f64>, Vec<f64>)> = HashMap::new();
    ct.insert(proba_key(0.001), (vec![-4.700552, -16.04733, -132.6498, 3007.734, -42738.44], vec![1.50401, -7.884005]));
    ct.insert(proba_key(0.005), (vec![-4.280412, -11.52348, -90.21523, 2395.186, -32370.79], vec![1.261288, -4.780477]));
    ct.insert(proba_key(0.01), (vec![-4.029277, -9.73196, -75.61579, 2117.8, -27629.95], vec![1.169866, -3.652772]));
    ct.insert(proba_key(0.025), (vec![-3.707459, -7.527793, -48.16325, 1430.883, -19019.56], vec![1.026117, -2.4167]));
    ct.insert(proba_key(0.05), (vec![-3.435033, -5.965299, -26.01087, 903.5782, -12323.33], vec![0.9291626, -1.588587]));
    ct.insert(proba_key(0.10), (vec![-3.127788, -4.118987, -14.5818, 446.4331, -5753.974], vec![0.8150476, -0.8211282]));
    ct.insert(proba_key(0.20), (vec![-2.768387, -2.358915, -4.560617, 120.0028], vec![0.6853649, 0.1045632]));
    ct.insert(proba_key(0.50), (vec![-2.107883, -0.2693113, -5.059406], vec![0.4299553, 1.797339]));
    ct.insert(proba_key(0.80), (vec![-1.399891, 1.182463, -2.699953], vec![1.337629, 1.931837]));
    ct.insert(proba_key(0.90), (vec![-0.9707088, 1.734927, -5.18852], vec![2.114468, 0.956907]));
    ct.insert(proba_key(0.95), (vec![-0.6073807, 2.088812, -7.305524], vec![2.841451, -0.0958282]));
    ct.insert(proba_key(0.975), (vec![-0.2959, 2.418669, -9.162513], vec![3.555756, -1.277965]));
    ct.insert(proba_key(0.99), (vec![0.0659948, 2.797461, -8.796887], vec![4.469032, -2.87844]));
    ct.insert(proba_key(0.995), (vec![0.3270267, 3.081676, -5.920945], vec![5.169282, -4.231134]));
    ct.insert(proba_key(0.999), (vec![0.8467848, 3.785055, 3.127011], vec![6.801236, -7.555489]));
    map.insert("ct", ct);

    let mut ctt: HashMap<u32, (Vec<f64>, Vec<f64>)> = HashMap::new();
    ctt.insert(proba_key(0.001), (vec![-5.275081, -20.70557, -33.32911, 1585.639, -32505.34], vec![1.825245, -9.888284]));
    ctt.insert(proba_key(0.005), (vec![-4.866649, -15.52631, -33.25141, 1668.858, -29432.84], vec![1.55949, -6.289331]));
    ctt.insert(proba_key(0.01), (vec![-4.618168, -13.43527, -27.86368, 1497.725, -25528.58], vec![1.453422, -4.894308]));
    ctt.insert(proba_key(0.025), (vec![-4.279276, -10.58647, -19.92441, 1082.547, -18305.87], vec![1.278804, -3.189735]));
    ctt.insert(proba_key(0.05), (vec![-3.996024, -8.521689, -13.56622, 732.2258, -12424.36], vec![1.145776, -2.050729]));
    ctt.insert(proba_key(0.10), (vec![-3.679821, -6.278656, -9.231326, 436.5243, -6900.691], vec![1.016146, -1.058529]));
    ctt.insert(proba_key(0.20), (vec![-3.309638, -4.091998, -2.906406, 126.5609], vec![0.8680583, 0.1058186]));
    ctt.insert(proba_key(0.50), (vec![-2.638776, -1.215682, -3.424624], vec![0.5705283, 2.028102]));
    ctt.insert(proba_key(0.80), (vec![-1.916777, 0.8968178, -3.001566], vec![1.422574, 2.311856]));
    ctt.insert(proba_key(0.90), (vec![-1.476979, 1.571053, -4.940426], vec![2.169909, 1.51508]));
    ctt.insert(proba_key(0.95), (vec![-1.099748, 2.054664, -7.10113], vec![2.880488, 0.5552825]));
    ctt.insert(proba_key(0.975), (vec![-0.7809698, 2.456991, -8.91368], vec![3.583283, -0.5477073]));
    ctt.insert(proba_key(0.99), (vec![-0.4015725, 2.927238, -8.614897], vec![4.511486, -2.143899]));
    ctt.insert(proba_key(0.995), (vec![-0.1375357, 3.280017, -5.813749], vec![5.235677, -3.514471]));
    ctt.insert(proba_key(0.999), (vec![0.3851557, 4.119634, 3.090164], vec![6.952214, -6.893762]));
    map.insert("ctt", ctt);

    map
}

fn get_dfgls_coefficients() -> CoeffMap {
    let mut map: CoeffMap = HashMap::new();

    let mut c: HashMap<u32, (Vec<f64>, Vec<f64>)> = HashMap::new();
    c.insert(proba_key(0.01), (vec![-2.564296, -1.941362, -82.34154, 2105.329, -18406.32], vec![0.5111972, -1.541313]));
    c.insert(proba_key(0.05), (vec![-1.941171, -0.5263977, -6.039204], vec![0.456313, -1.147128]));
    c.insert(proba_key(0.10), (vec![-1.616883, -0.0674126, -2.361556], vec![0.3871532, -0.8228242]));
    map.insert("c", c);

    let mut ct: HashMap<u32, (Vec<f64>, Vec<f64>)> = HashMap::new();
    ct.insert(proba_key(0.01), (vec![-3.421593, -6.070891, -20.9869, 504.2574, -5765.358], vec![0.9026045, -2.388628]));
    ct.insert(proba_key(0.05), (vec![-2.861031, -4.232773, -1.16502], vec![0.7948651, -1.421598]));
    ct.insert(proba_key(0.10), (vec![-2.567549, -2.96778, -1.082357], vec![0.7056769, -0.9161578]));
    map.insert("ct", ct);

    map
}

fn get_kpss_coefficients() -> CoeffMap {
    let mut map: CoeffMap = HashMap::new();

    let mut c: HashMap<u32, (Vec<f64>, Vec<f64>)> = HashMap::new();
    c.insert(proba_key(0.01), (vec![0.7391636, -0.0949342, 0.0019697], vec![]));
    c.insert(proba_key(0.025), (vec![0.5741686, -0.0758669, 0.0016009], vec![]));
    c.insert(proba_key(0.05), (vec![0.4631517, -0.0619818, 0.0013247], vec![]));
    c.insert(proba_key(0.10), (vec![0.3474039, -0.0472676, 0.0010291], vec![]));
    map.insert("c", c);

    let mut ct: HashMap<u32, (Vec<f64>, Vec<f64>)> = HashMap::new();
    ct.insert(proba_key(0.01), (vec![0.2165176, -0.0240663, 0.0004456], vec![]));
    ct.insert(proba_key(0.025), (vec![0.1758689, -0.0202254, 0.0003886], vec![]));
    ct.insert(proba_key(0.05), (vec![0.1461915, -0.0170997, 0.0003367], vec![]));
    ct.insert(proba_key(0.10), (vec![0.1190717, -0.0141947, 0.0002883], vec![]));
    map.insert("ct", ct);

    map
}

// interpolates critical values using response surface regressions
fn compute_critical_values(
    trend_coeffs: &HashMap<u32, (Vec<f64>, Vec<f64>)>,
    n: usize,
    lags: usize,
) -> [f64; 15] {
    let mut cvs = [0.0; 15];
    let n_inv = 1.0 / n as f64;
    let lags_n = lags as f64 * n_inv;

    for (i, &p) in PROBAS.iter().enumerate() {
        let key = proba_key(p);
        if let Some((beta, gamma)) = trend_coeffs.get(&key) {
            // beta terms: polynomial in 1/n
            let mut cv = beta[0];
            let mut n_pow = n_inv;
            for &b in beta.iter().skip(1) {
                cv += b * n_pow;
                n_pow *= n_inv;
            }
            // gamma terms: polynomial in lags/n
            if !gamma.is_empty() {
                let mut lags_pow = lags_n;
                for &g in gamma.iter() {
                    cv += g * lags_pow;
                    lags_pow *= lags_n;
                }
            }
            cvs[i] = cv;
        }
    }
    cvs
}

fn interpolate_pvalue(stat: f64, cvs: &[f64; 15]) -> f64 {
    if stat <= cvs[0] {
        return PROBAS[0];
    }
    if stat >= cvs[14] {
        return PROBAS[14];
    }

    for i in 0..14 {
        if stat >= cvs[i] && stat < cvs[i + 1] {
            let frac = (stat - cvs[i]) / (cvs[i + 1] - cvs[i]);
            return PROBAS[i] + frac * (PROBAS[i + 1] - PROBAS[i]);
        }
    }
    0.5
}

// bootstrap critical values by simulating random walk paths
fn run_bootstrap(
    data: &[f64],
    ols: &OlsResult,
    lags: usize,
    niter: usize,
    compute_stat: impl Fn(&[f64]) -> f64,
) -> [f64; 15] {
    let nobs = data.len();
    let mut rng = rand::rng();

    // center residuals for resampling
    let mean_resid: f64 = ols.residuals.iter().sum::<f64>() / ols.residuals.len() as f64;
    let eps: Vec<f64> = ols.residuals.iter().map(|r| r - mean_resid).collect();

    // extract lag coefficients for ar structure
    let npar_actual = ols.params.len().saturating_sub(lags);
    let delta: Vec<f64> = if lags > 0 && npar_actual < ols.params.len() {
        ols.params[npar_actual..].iter().rev().copied().collect()
    } else {
        Vec::new()
    };

    // initialize differences from original data
    let mut u = Vec::with_capacity(nobs - 1);
    for i in 0..lags.min(nobs - 1) {
        u.push(data[i + 1] - data[i]);
    }
    u.resize(nobs - 1, 0.0);

    let udistrib = Uniform::new(0, eps.len()).unwrap();
    let mut stats: Vec<f64> = Vec::with_capacity(niter);

    // generate bootstrap samples under null of unit root
    for _ in 0..niter {
        let mut new_path = vec![0.0; nobs];
        new_path[..=lags].copy_from_slice(&data[..=lags]);

        for i in lags..nobs - 1 {
            let term: f64 = if lags > 0 && !delta.is_empty() {
                (0..lags.min(delta.len())).map(|j| u[i - lags + j] * delta[j]).sum()
            } else {
                0.0
            };
            let idx = rng.sample(udistrib);
            u[i] = term + eps[idx];
            new_path[i + 1] = new_path[i] + u[i];
        }

        stats.push(compute_stat(&new_path));
    }

    // compute empirical quantiles
    stats.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let mut cvs = [0.0; 15];
    for (i, &p) in PROBAS.iter().enumerate() {
        let idx = ((niter - 1) as f64 * p).floor() as usize;
        cvs[i] = 0.5 * (stats[idx] + stats[idx.saturating_add(1).min(niter - 1)]);
    }

    cvs
}

// R-exported functions

/// ADF test
/// @export
#[extendr]
fn adf_test(
    data: Vec<f64>,
    lags: i32,
    method: &str,
    trend: &str,
    bootstrap: bool,
    niter: i32,
) -> List {
    let coeffs = get_adf_coefficients();
    let nobs = data.len();

    let (ols, actual_lags) = if lags < 0 {
        let max_lags = compute_default_lags(nobs, "long");
        match optimize_lags(&data, max_lags, method, trend) {
            Ok(r) => r,
            Err(e) => return list!(error = e),
        }
    } else {
        match run_adf_regression(&data, lags as usize, trend) {
            Ok(ols) => (ols, lags as usize),
            Err(e) => return list!(error = e),
        }
    };

    let stat = ols.t_stats[0];
    let effective_n = nobs - actual_lags - 1;

    let (pvalue, cv_1, cv_5, cv_10) = if bootstrap {
        let cvs = run_bootstrap(&data, &ols, actual_lags, niter as usize, |path| {
            run_adf_regression(path, actual_lags, trend)
                .map(|r| r.t_stats[0])
                .unwrap_or(0.0)
        });
        let pval = interpolate_pvalue(stat, &cvs);
        (pval, cvs[2], cvs[4], cvs[5])
    } else {
        let trend_coeffs = coeffs.get(trend).unwrap();
        let cvs = compute_critical_values(trend_coeffs, effective_n, actual_lags);
        let pval = interpolate_pvalue(stat, &cvs);
        (pval, cvs[2], cvs[4], cvs[5])
    };

    list!(
        statistic = stat,
        pvalue = pvalue,
        lags = actual_lags as i32,
        cv_1pct = cv_1,
        cv_5pct = cv_5,
        cv_10pct = cv_10
    )
}

/// DFGLS test
/// @export
#[extendr]
fn dfgls_test(
    data: Vec<f64>,
    lags: i32,
    method: &str,
    trend: &str,
    bootstrap: bool,
    niter: i32,
) -> List {
    let detrended = match gls_detrend(&data, trend) {
        Ok(d) => d,
        Err(e) => return list!(error = e),
    };

    let coeffs = get_dfgls_coefficients();
    let nobs = detrended.len();

    let (ols, actual_lags) = if lags < 0 {
        let max_lags = compute_default_lags(nobs, "long");
        match optimize_lags(&detrended, max_lags, method, "nc") {
            Ok(r) => r,
            Err(e) => return list!(error = e),
        }
    } else {
        match run_adf_regression(&detrended, lags as usize, "nc") {
            Ok(ols) => (ols, lags as usize),
            Err(e) => return list!(error = e),
        }
    };

    let stat = ols.t_stats[0];
    let effective_n = nobs - actual_lags - 1;

    let (pvalue, cv_1, cv_5, cv_10) = if bootstrap {
        let cvs = run_bootstrap(&detrended, &ols, actual_lags, niter as usize, |path| {
            run_adf_regression(path, actual_lags, "nc")
                .map(|r| r.t_stats[0])
                .unwrap_or(0.0)
        });
        let pval = interpolate_pvalue(stat, &cvs);
        (pval, cvs[2], cvs[4], cvs[5])
    } else if let Some(trend_coeffs) = coeffs.get(trend) {
        let cvs = compute_critical_values(trend_coeffs, effective_n, actual_lags);
        let pval = interpolate_pvalue(stat, &cvs);
        (pval, cvs[2], cvs[4], cvs[5])
    } else {
        (0.5, 0.0, 0.0, 0.0)
    };

    list!(
        statistic = stat,
        pvalue = pvalue,
        lags = actual_lags as i32,
        cv_1pct = cv_1,
        cv_5pct = cv_5,
        cv_10pct = cv_10
    )
}

/// PP test
/// @export
#[extendr]
fn pp_test(
    data: Vec<f64>,
    lags: i32,
    lags_type: &str,
    trend: &str,
    test_type: &str,
) -> List {
    let nobs = data.len();
    let actual_lags = if lags < 0 {
        compute_default_lags(nobs, lags_type)
    } else {
        lags as usize
    };

    // run ols without lags to get residuals
    let npar = trend_npar(trend);
    let (y, x) = build_adf_matrix(&data, 0, npar);
    let ols = match fit_ols(&y, &x) {
        Ok(o) => o,
        Err(e) => return list!(error = e),
    };

    let n = ols.residuals.len();
    let rho = ols.params[0];
    let s2 = ols.mse;
    let var_rho = ols.t_stats[0];
    let sigma2 = if var_rho.abs() > 1e-10 { (rho / var_rho).powi(2) } else { s2 };

    // autocovariances of residuals
    let mut g = vec![0.0; actual_lags + 1];
    for j in 0..=actual_lags {
        for i in j..n {
            g[j] += ols.residuals[i] * ols.residuals[i - j];
        }
        g[j] /= n as f64;
    }

    // long-run variance (Newey-West)
    let mut lambda2 = g[0];
    for j in 1..=actual_lags {
        let w = 1.0 - j as f64 / (actual_lags + 1) as f64;
        lambda2 += 2.0 * w * g[j];
    }

    let (stat, pvalue, cv_1, cv_5, cv_10) = if test_type == "rho" {
        // normalized rho statistic
        let rho_stat = n as f64 * rho - 0.5 * n as f64 * n as f64 * sigma2 * (lambda2 - g[0]) / s2;
        (rho_stat, 0.5, 0.0, 0.0, 0.0)
    } else {
        // tau statistic
        let tau_stat = (g[0] / lambda2).sqrt() * rho / sigma2.sqrt()
            - 0.5 * (lambda2 - g[0]) * n as f64 * (sigma2 / (lambda2 * s2)).sqrt();

        let coeffs = get_adf_coefficients();
        if let Some(trend_coeffs) = coeffs.get(trend) {
            let cvs = compute_critical_values(trend_coeffs, n, 0);
            let pval = interpolate_pvalue(tau_stat, &cvs);
            (tau_stat, pval, cvs[2], cvs[4], cvs[5])
        } else {
            (tau_stat, 0.5, 0.0, 0.0, 0.0)
        }
    };

    list!(
        statistic = stat,
        pvalue = pvalue,
        lags = actual_lags as i32,
        cv_1pct = cv_1,
        cv_5pct = cv_5,
        cv_10pct = cv_10
    )
}

/// KPSS test
/// @export
#[extendr]
fn kpss_test(data: Vec<f64>, lags: i32, lags_type: &str, trend: &str) -> List {
    let nobs = data.len();
    let actual_lags = if lags < 0 {
        compute_default_lags(nobs, lags_type)
    } else {
        lags as usize
    };

    // build deterministic regressors
    let nc = match trend {
        "c" => 1,
        "ct" => 2,
        _ => return list!(error = "invalid trend"),
    };

    let mut w_data = Vec::with_capacity(nobs * nc);
    for i in 0..nobs {
        w_data.push(1.0);
        if nc == 2 {
            w_data.push((i + 1) as f64);
        }
    }
    let w = DMatrix::from_row_slice(nobs, nc, &w_data);

    // regress data on deterministics
    let ols = match fit_ols(&data, &w) {
        Ok(o) => o,
        Err(e) => return list!(error = e),
    };

    let n = ols.residuals.len();

    // partial sum process of residuals
    let mut s = Vec::with_capacity(n);
    let mut cumsum = 0.0;
    for r in &ols.residuals {
        cumsum += r;
        s.push(cumsum);
    }

    // newey-west long-run variance
    let mut g = vec![0.0; actual_lags + 1];
    for j in 0..=actual_lags {
        for i in j..n {
            g[j] += ols.residuals[i] * ols.residuals[i - j];
        }
        g[j] /= n as f64;
    }

    let mut s2 = g[0];
    for j in 1..=actual_lags {
        let w = 1.0 - j as f64 / (actual_lags + 1) as f64;
        s2 += 2.0 * w * g[j];
    }

    // test statistic: scaled sum of squared partial sums
    let eta: f64 = s.iter().map(|&si| si * si).sum::<f64>() / (n * n) as f64;
    let stat = eta / s2;

    let coeffs = get_kpss_coefficients();
    let (pvalue, cv_1, cv_5, cv_10) = if let Some(trend_coeffs) = coeffs.get(trend) {
        let cvs = compute_critical_values(trend_coeffs, n, 0);
        // kpss is right-tailed: reject if stat > cv
        // cvs[2]=1%, cvs[4]=5%, cvs[5]=10%
        let pval = if stat >= cvs[2] {
            0.01
        } else if stat >= cvs[4] {
            0.05
        } else if stat >= cvs[5] {
            0.10
        } else {
            0.10 + (cvs[5] - stat) / cvs[5] * 0.40
        };
        (pval.min(0.5), cvs[2], cvs[4], cvs[5])
    } else {
        (0.5, 0.0, 0.0, 0.0)
    };

    list!(
        statistic = stat,
        pvalue = pvalue,
        lags = actual_lags as i32,
        cv_1pct = cv_1,
        cv_5pct = cv_5,
        cv_10pct = cv_10
    )
}

/// OLS regression
/// @export
#[extendr]
fn ols_fit(y: Vec<f64>, x: RMatrix<f64>, stats: bool) -> List {
    let nrow = x.nrows();
    let ncol = x.ncols();

    let x_data: Vec<f64> = x.data().iter().copied().collect();
    let x_mat = DMatrix::from_column_slice(nrow, ncol, &x_data);

    let ols = match fit_ols(&y, &x_mat) {
        Ok(o) => o,
        Err(e) => return list!(error = e),
    };

    if stats {
        list!(
            coefficients = ols.params,
            residuals = ols.residuals,
            t_stats = ols.t_stats,
            r_squared = ols.r_squared,
            adj_r_squared = ols.adj_r_squared,
            f_stat = ols.f_stat,
            dw_stat = ols.dw_stat,
            mse = ols.mse
        )
    } else {
        list!(
            coefficients = ols.params,
            residuals = ols.residuals
        )
    }
}

extendr_module! {
    mod ferroroot;
    fn adf_test;
    fn dfgls_test;
    fn pp_test;
    fn kpss_test;
    fn ols_fit;
}
