# Architecture

The package uses dependency-injected market-data providers, a normalized `(date,ticker)` panel schema, functional feature/factor modules, a small `AlphaModel` interface, separate transparent and optimized portfolio constructors, and one next-open accounting engine. Reusable logic lives under `src/shockdiff`; notebooks are executable tutorials rather than alternative implementations.

Configuration plus code revision plus cached data snapshot defines a run. Local manifests record provenance. Serious invalid data, insufficient required symbols, invalid configurations, missing returns for held positions, and exposure violations fail loudly.
