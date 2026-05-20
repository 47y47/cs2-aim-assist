from abc import ABC, abstractmethod
import numpy as np


class CaptureBackend(ABC):
    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...

    @abstractmethod
    def grab(self) -> np.ndarray:
        """Returns BGR numpy array (H, W, 3)."""
        ...

    @property
    @abstractmethod
    def fps(self) -> float: ...
