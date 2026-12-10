"""Classes with documented parameters for test_configdocs"""

from dataclasses import dataclass


@dataclass
class Window:
    # Lower edge in degrees
    lo: float
    hi: float = 1.0  # Upper edge in degrees


class Encoder:
    """Encodes things.

    More text.
    """

    def __init__(self, window: Window, width: int = 4):
        """
        :param window: The window the encoder sees
        :param width: Number of channels
        """


class Model:
    def __init__(self, encoder: Encoder, parts: list[Window] | None = None, lr: float = 0.1):
        """
        Args:
            encoder: The encoder module.
            parts: Windows of the parts.
            lr: Learning rate.
        """
