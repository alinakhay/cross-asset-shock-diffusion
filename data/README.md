# Data

Downloaded OHLCV is cached under `data/cache/` as Parquet and intentionally ignored by Git.
The default research uses adjusted Yahoo prices; raw and adjusted series are never mixed.
CI and `--synthetic` use deterministic generated fixtures and require no network.
