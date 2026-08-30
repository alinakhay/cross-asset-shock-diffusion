# Public feature dictionary

| Feature | Interpretation | Calculation | Timing / dependency |
|---|---|---|---|
| `return_cc` | Full trading-day response | Close t / Close t−1 − 1 | Known close t; adjusted prices |
| `return_on` | Overnight absorption | Open t / Close t−1 − 1 | Known open t |
| `return_id` | Intraday absorption | Close t / Open t − 1 | Known close t |
| `range_pct` | Intraday price range | (High−Low)/Open | Known close t |
| `clv` | Close location | (Close−Low)/(High−Low), 0.5 if zero range | Known close t |
| `abnormal_volume` | Participation surprise | Volume t / trailing median through t−1 | Known close t; clipped [0,10] |
| `adv20` | Liquidity proxy | trailing median dollar volume through t−1 | Known before close t |
| `expected_return` | Common-factor response | lagged rolling beta × factor return t | Betas estimated through t−1 |
| `residual` | Non-common move | observed−expected | Known close t |
| `absorption_gap` | Response shortfall | expected−observed | Known close t |
| `z_absorption_gap` | Historical extremeness | rolling median/MAD through t−1 | No full-sample scaling |
| `signed_absorption_gap` | Propagation direction | gap z × sign(expected) | Positive means underreaction |
| `shock_magnitude` | Common shock size | abs(factor return)/vol through t−1 | Known close t |
| `breadth` | Directional agreement | fraction moving with factor | Contemporaneous cross-section |
| `dispersion_consistency` | Response consistency | negative historical z of residual dispersion | History through t−1 for scale |
| `intraday_confirmation` | Continuation during session | direction × intraday return | Known close t |
| `cross_asset_confirmation` | Related-factor agreement | fraction of factor proxies in direction | Known close t |
| `shock_coherence` | Event quality | equal mean of historically normalized components | Fixed public weights |
| `signal` | Public propagation candidate | signed gap when coherence > 0, otherwise 0 | Produced after close t; coherence is a date-level state gate |
| `forward_open_1d` | Primary executable evaluation return | Open t+2 / Open t+1 − 1 | Label aligned to close-t signal date |
