# Methodology

At close t, a rolling ridge or OLS model estimated on observations ending t−1 maps contemporaneous traded-factor returns into an expected asset move. The Absorption Gap is expected minus observed return. Its rolling median/MAD normalization also uses history ending t−1. Multiplication by the sign of the expected move yields a positive propagation candidate for both positive and negative shocks.

Shock Coherence combines fixed, equal-weight standardized components: lagged-volatility shock magnitude, directional breadth, inverse residual dispersion, abnormal volume, intraday confirmation, close location, and cross-asset confirmation. It is one date-level value and is therefore used as a positive-state activation filter, not as cross-sectional ranking information. Fixed public weights avoid test-period optimization.

The transparent score retains signed gap when coherence is positive and is zero otherwise. It is ranked cross-sectionally after close, transformed into capped dollar-balanced weights, shifted one trading date, and executed at the next open. Portfolio returns and the primary rank-correlation target both use the executable open t+1 to open t+2 holding period. Gross and net returns, contribution, turnover, cost drag, exposures, IC, HAC inference, and block-bootstrap uncertainty are reported.
