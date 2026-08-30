# Limitations

Yahoo daily OHLCV cannot reproduce institutional execution. It lacks quotes, bid/ask spreads, auction fills, borrow, short recalls, market impact, and intraday event ordering. Linear bps costs and square-root ADV impact are scenarios, not observations. Adjusted-price histories depend on vendor transformations.

The fixed ETF universe reduces membership churn but does not remove product-selection bias. The optional equity CSV is not survivorship-free unless replaced with genuine point-in-time membership. Public traded-factor proxies are incomplete and residuals may retain systematic exposures.

Overlapping outcomes, cross-sectional dependence, nonstationarity, and multiple comparisons undermine naive t-statistics. HAC and block bootstrap help but cannot prove structural persistence. Any result discovered after examining the holdout requires new data for confirmation.
