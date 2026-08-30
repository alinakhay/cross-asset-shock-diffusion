from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd


class AlphaModel(ABC):
    @abstractmethod
    def fit(self, features: pd.DataFrame, target: pd.Series | None = None) -> AlphaModel: ...

    @abstractmethod
    def predict(self, features: pd.DataFrame) -> pd.Series: ...

    @abstractmethod
    def metadata(self) -> dict[str, Any]: ...
