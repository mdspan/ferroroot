#' ADF Test
#'
#' Augmented Dickey-Fuller unit root test
#'
#' @param data numeric vector of time series data
#' @param lags number of lags (use -1 for automatic selection)
#' @param method lag selection method: "AIC", "BIC", "HQC", "MAIC", "MBIC", "MHQC", "t-stat"
#' @param trend trend specification: "nc" (none), "c" (constant), "ct" (constant+trend), "ctt" (quadratic)
#' @param bootstrap use bootstrap p-values
#' @param niter number of bootstrap iterations
#' @return list with statistic, pvalue, lags, and critical values
#' @export
ADFtest <- function(data, lags = -1L, method = "AIC", trend = "c", bootstrap = FALSE, niter = 1000L) {
  adf_test(as.numeric(data), as.integer(lags), method, trend, bootstrap, as.integer(niter))
}

#' DFGLS Test
#'
#' Dickey-Fuller GLS unit root test
#'
#' @param data numeric vector of time series data
#' @param lags number of lags (use -1 for automatic selection)
#' @param method lag selection method: "AIC", "BIC", "HQC", "MAIC", "MBIC", "MHQC", "t-stat"
#' @param trend trend specification: "c" (constant) or "ct" (constant+trend)
#' @param bootstrap use bootstrap p-values
#' @param niter number of bootstrap iterations
#' @return list with statistic, pvalue, lags, and critical values
#' @export
DFGLStest <- function(data, lags = -1L, method = "MAIC", trend = "c", bootstrap = FALSE, niter = 1000L) {
  dfgls_test(as.numeric(data), as.integer(lags), method, trend, bootstrap, as.integer(niter))
}

#' PP Test
#'
#' Phillips-Perron unit root test
#'
#' @param data numeric vector of time series data
#' @param lags number of lags (use -1 for automatic selection)
#' @param lags_type lag type: "short" or "long"
#' @param trend trend specification: "nc" (none), "c" (constant), "ct" (constant+trend)
#' @param test_type test type: "tau" or "rho"
#' @return list with statistic, pvalue, lags, and critical values
#' @export
PPtest <- function(data, lags = -1L, lags_type = "long", trend = "c", test_type = "tau") {
  pp_test(as.numeric(data), as.integer(lags), lags_type, trend, test_type)
}

#' KPSS Test
#'
#' Kwiatkowski-Phillips-Schmidt-Shin stationarity test
#'
#' @param data numeric vector of time series data
#' @param lags number of lags (use -1 for automatic selection)
#' @param lags_type lag type: "short" or "long"
#' @param trend trend specification: "c" (constant) or "ct" (constant+trend)
#' @return list with statistic, pvalue, lags, and critical values
#' @export
KPSStest <- function(data, lags = -1L, lags_type = "long", trend = "c") {
  kpss_test(as.numeric(data), as.integer(lags), lags_type, trend)
}

#' OLS Regression
#'
#' Ordinary least squares regression
#'
#' @param y response vector
#' @param x predictor matrix
#' @param stats compute full statistics
#' @return list with coefficients, residuals, and optionally statistics
#' @export
OLSfit <- function(y, x, stats = TRUE) {
  ols_fit(as.numeric(y), as.matrix(x), stats)
}
