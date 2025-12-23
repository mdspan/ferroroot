# ferroroot - Fast Unit Root Tests

An R package providing fast unit root tests using Rust for high performance.

## Installation

### Requirements

- R >= 4.0
- Rust toolchain (install from https://rustup.rs)

### From source

```r
# Install devtools if needed
install.packages("devtools")

# Install ferroroot
devtools::install_local("path/to/ferroroot")
```

## Usage

### ADF Test (Augmented Dickey-Fuller)

```r
library(ferroroot)

# Generate sample data
data <- cumsum(rnorm(200))

# ADF test with automatic lag selection
result <- ADFtest(data, method = "AIC", trend = "c")
print(result)

# ADF test with fixed lags
result <- ADFtest(data, lags = 4, trend = "c")

# With bootstrap p-values
result <- ADFtest(data, lags = 4, bootstrap = TRUE, niter = 1000)
```

### DFGLS Test (Dickey-Fuller GLS)

```r
# DFGLS with MAIC lag selection
result <- DFGLStest(data, method = "MAIC", trend = "ct")
```

### PP Test (Phillips-Perron)

```r
# PP tau test
result <- PPtest(data, lags = 4, trend = "c", test_type = "tau")

# PP rho test
result <- PPtest(data, lags = 4, trend = "c", test_type = "rho")
```

### KPSS Test

```r
# KPSS stationarity test
result <- KPSStest(data, lags = 4, trend = "c")
```

### OLS Regression

```r
y <- c(1, 2, 3, 4, 5)
x <- cbind(1, c(1, 2, 3, 4, 5))

result <- OLSfit(y, x, stats = TRUE)
print(result$coefficients)
print(result$r_squared)
```

## Trend Specifications

- `"nc"` - no constant (no deterministic terms)
- `"c"` - constant only
- `"ct"` - constant and linear trend
- `"ctt"` - constant, linear trend, and quadratic trend (ADF only)

## Lag Selection Methods

- `"AIC"` - Akaike Information Criterion
- `"BIC"` - Bayesian Information Criterion
- `"HQC"` - Hannan-Quinn Criterion
- `"MAIC"` - Modified AIC (recommended for DFGLS)
- `"MBIC"` - Modified BIC
- `"MHQC"` - Modified HQC
- `"t-stat"` - t-statistic based selection

## Output

All test functions return a list containing:

- `statistic` - test statistic
- `pvalue` - p-value
- `lags` - number of lags used
- `cv_1pct` - 1% critical value
- `cv_5pct` - 5% critical value
- `cv_10pct` - 10% critical value
