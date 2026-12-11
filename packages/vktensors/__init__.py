"""vktensors: PyTorch-style Vulkan GPU deep learning & autograd built on vknumbers."""

from . import data, functional as F, nn, optim
from .compile import CompiledModule, compile
from .serialization import load, save
from .tensor import Tensor, cat, is_grad_enabled, no_grad, ones, randn, tensor, zeros

__all__ = [
    "CompiledModule",
    "F",
    "Tensor",
    "cat",
    "compile",
    "data",
    "is_grad_enabled",
    "load",
    "nn",
    "no_grad",
    "ones",
    "optim",
    "randn",
    "save",
    "tensor",
    "zeros",
]

from vkops import __version__  # noqa: F401  (the distribution owns the version)
