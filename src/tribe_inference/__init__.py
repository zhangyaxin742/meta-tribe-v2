"""Backend-neutral inference boundary for cortical response prediction.

Deliberately a sibling of ``brainencoder``, not a layer on top of it. The
synthetic package stays a small NumPy fixture; this package owns the artifact
contract, the queue, and the official TRIBE v2 adapter.
"""

__version__ = "0.1.0"
