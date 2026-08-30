# Validation and anti-leakage protocol

The information set **I_t** contains adjusted OHLCV and traded-factor observations available through close t. A feature stamped t may depend only on I_t. Parameters used to characterize the t shock—betas, volatility, rolling medians, MAD, and ADV—end at t−1. Contemporaneous cross-sectional breadth/rank may use values known at close t.

Signals from close t become executable at open t+1. The primary portfolio and rank-correlation label aligns the open t+1 → open t+1+h return back to signal date t. Close-to-close residual outcomes may be used only as separately labelled mechanism diagnostics because their first overnight component is not executable at the next open. Centered windows, future backfill, global normalization, random CV, same-close execution, revised macro history without availability lags, and future membership are prohibited.

Chronological train/validation/test boundaries replace random splits. Expanding training folds support label purging; a horizon-h training label whose realization intersects validation is removed. Embargo separates training and evaluation. In development mode the final holdout is conceptually sealed from research choice. Reopening it changes its status from untouched test to observed evidence and must be recorded.
