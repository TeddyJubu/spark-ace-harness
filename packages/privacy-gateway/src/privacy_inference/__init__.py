"""Independent model client; importing this package never imports the Harness or Torch."""
from .client import ModelClient
from .rendering import redact, restore

__version__ = '0.1.0'
__all__ = ['ModelClient', 'redact', 'restore']
