"""The capture-owned factory-device slot and native device-mode delegation.

TorchLens owns the meta factory device during an ADMITTED weights-free
capture; no torch ``DeviceContext`` mode is ever on the stack during the
captured forward. A scoped ``torch.device("meta")`` context is
not used; this slot replaces it: the torch mode's catch-all
``__torch_function__`` re-entry respells every dunder op (``__add__`` ->
``add``) and was measured as the sole cause of two twin-refuting
digest asymmetries, while its ONE contribution —
factory-op device injection — is already replicated by TorchLens's own
wrapper (:func:`~torchlens.backends.torch.wrappers._maybe_inject_device_kwarg`).

Nest-safe (a stack, not a flag),
owner-thread-scoped (``threading.local`` — worker threads never see the
slot), restores on ``BaseException`` (context-manager ``finally``), wraps
ONLY the user forward (armed by the capture scope in
``torchlens/_capture/trace.py``, never imports/preparation/postprocessing),
and is published through ``tl.report.doctor`` beside the root set.

Every spelling is DOCUMENTED-UNSTABLE.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import FrameType
from typing import Any

import torch

from ..._utils._torch_compat import get_device_context_type

__all__ = ["active_factory_device", "factory_device_scope"]


class _FactoryDeviceSlot(threading.local):
    """Owner-thread-scoped nest-safe stack of capture factory devices."""

    def __init__(self) -> None:
        self.stack: list[torch.device] = []


# Module-level mutable state: thread-local, mutated only by the context
# manager below; inventoried by scripts/checks/global_state_inventory.py.
_SLOT = _FactoryDeviceSlot()


def active_factory_device() -> torch.device | None:
    """The innermost armed factory device on THIS thread, or ``None``.

    Consulted by the factory-injection helper in ``wrappers.py`` after the
    torch mode-stack query: a caller-pinned non-None ``device=`` kwarg always
    wins; the slot only fills the absent/None cell, exactly like native C
    dispatch under a device context.
    """

    stack = _SLOT.stack
    return stack[-1] if stack else None


@contextmanager
def factory_device_scope(device: torch.device) -> Iterator[None]:
    """Arm the factory-device slot for the duration of one captured forward.

    Nest-safe and ``BaseException``-safe: the slot entry is popped in a
    ``finally`` so a failing forward (or a ``KeyboardInterrupt``) never leaks
    the device into later captures.

    Parameters
    ----------
    device:
        The factory placement device (``torch.device("meta")`` for admitted
        weights-free captures).
    """

    _SLOT.stack.append(device)
    try:
        yield
    finally:
        _SLOT.stack.pop()


def _is_native_device_redispatch(frame: FrameType, wrapper: Callable[..., Any]) -> bool:
    """Recognize the native DeviceContext forwarding an already wrapped Tensor operator.

    The native operator asks the mode to call its Tensor method before dispatching.
    When the mode forwards that method straight back to TorchLens, the enclosing
    operator wrapper owns the same call. Other modes and Python operations have
    different intervening frames and continue to be captured normally. A second
    native mode can forward the same call during the first mode's delegation.
    """

    outer = frame.f_back
    if outer is None or outer.f_code is not wrapper.__code__:
        return False
    mode_type = get_device_context_type()
    hook = getattr(mode_type, "__torch_function__", None)
    if frame.f_code is not getattr(hook, "__code__", None):
        return False
    delegation = frame.f_locals
    if type(delegation.get("self")) is not mode_type or delegation.get("func") is not wrapper:
        return False
    enclosing = outer.f_locals
    return enclosing.get("device_redispatch") is True or (
        enclosing["native_tensor_method"] is True
        and enclosing["is_unlogged_func"] is False
        and str(enclosing["func_name"]).startswith("__")
    )
