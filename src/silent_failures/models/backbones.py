"""
Model wrapper interfaces for the two frozen EEG foundation models
(BIOT, LaBraM) and the EEGNet-from-scratch baseline.

These are interfaces to be filled in during Weeks 4-5 once the
official checkpoints are downloaded -- deliberately left as clear,
documented stubs rather than partially-working code, so it's obvious
in review what's implemented vs. what's scaffolded. torch is imported
lazily inside each method (not at module load time) so the rest of
this package -- and its test suite -- can be imported and run in
environments without torch installed (e.g. this scaffolding stage).

Frozen-probe design decision (see design log / paper Methods):
encoders are ALWAYS frozen; only a lightweight linear head is trained.
Full fine-tuning is a separate, clearly-labeled supplementary ablation,
not the primary pipeline -- this keeps the domain-gap result
attributable to the pretrained representation itself.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class FrozenEncoderWithLinearHead(ABC):
    """Common interface: frozen pretrained encoder + trainable linear head.

    Subclasses (BIOTWrapper, LaBraMWrapper) must implement
    `_load_pretrained_encoder` and `_embed_batch`; the linear head and
    training loop are shared here so both models are evaluated under
    identical downstream conditions -- differences in results should
    trace to the pretrained representations, not to inconsistent
    downstream training.
    """

    def __init__(self, embedding_dim: int, checkpoint_path: str):
        self.embedding_dim = embedding_dim
        self.checkpoint_path = checkpoint_path
        self._encoder = None
        self._head = None

    @abstractmethod
    def _load_pretrained_encoder(self):
        """Load the official pretrained checkpoint and freeze all parameters.

        Implementations must set requires_grad=False on every encoder
        parameter -- this is asserted in `load` below, not left to
        convention.
        """
        raise NotImplementedError

    @abstractmethod
    def _embed_batch(self, batch):
        """Run the frozen encoder on a batch of windows -> (batch, embedding_dim)."""
        raise NotImplementedError

    def load(self):
        import torch  # lazy import -- see module docstring

        self._encoder = self._load_pretrained_encoder()
        for p in self._encoder.parameters():
            assert not p.requires_grad, (
                "Encoder parameters must be frozen (requires_grad=False). "
                "This project's core claim depends on the encoder never "
                "being updated during downstream training."
            )
        self._head = torch.nn.Linear(self.embedding_dim, 1)
        return self

    def extract_embeddings(self, windows):
        """Extract frozen embeddings for a batch of EEG windows.

        Used directly by the MMD diagnostic and CORAL correction,
        which both operate on embeddings, not raw signal.
        """
        import torch

        with torch.no_grad():
            return self._embed_batch(windows)


class BIOTWrapper(FrozenEncoderWithLinearHead):
    """Wrapper for the BIOT pretrained encoder.

    TODO (Week 4): load the official BIOT checkpoint per
    https://github.com/ycq091044/BIOT and confirm the expected input
    montage/sampling-rate match this project's preprocessing config.
    """

    def _load_pretrained_encoder(self):
        raise NotImplementedError("Fill in during Week 4 once the BIOT checkpoint is downloaded")

    def _embed_batch(self, batch):
        raise NotImplementedError("Fill in during Week 4")


class LaBraMWrapper(FrozenEncoderWithLinearHead):
    """Wrapper for the LaBraM pretrained encoder.

    TODO (Week 4): load the official LaBraM checkpoint per
    https://github.com/935963004/LaBraM and confirm the expected input
    montage/sampling-rate match this project's preprocessing config.
    """

    def _load_pretrained_encoder(self):
        raise NotImplementedError("Fill in during Week 4 once the LaBraM checkpoint is downloaded")

    def _embed_batch(self, batch):
        raise NotImplementedError("Fill in during Week 4")


class EEGNetBaseline:
    """EEGNet trained from scratch -- the no-pretraining control used
    throughout every results table in this project.

    TODO (Week 4): implement the standard EEGNet architecture
    (Lawhern et al., 2018) and a from-scratch training loop. Kept
    architecturally simple and well-cited on purpose: this baseline
    exists to answer "does pretraining help at all here", not to be
    independently novel.
    """

    def __init__(self, n_channels: int, window_samples: int):
        self.n_channels = n_channels
        self.window_samples = window_samples

    def build(self):
        raise NotImplementedError("Fill in during Week 4")
