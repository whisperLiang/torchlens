"""Preserve native generator/device semantics for placed stochastic Torch calls."""

from __future__ import annotations

from collections.abc import Callable
from types import BuiltinFunctionType, MethodDescriptorType, WrapperDescriptorType
from typing import Any

from .. import _state
from .._utils._torch_compat import get_variable_functions_class
from .._utils._torch_symbols import torch_attr
from .._utils.rng import execute_with_restored_rng_autocast
from .errors import SplitErrorContext, SplitUnsupportedError


def stochastic_targets() -> dict[int, str]:
    """Resolve exact native identities; custom callables never inherit a name-based policy."""
    import torch

    originals, _ = _state.wrap_epoch_ledgers()
    names = (
        "rand",
        "randn",
        "rand_like",
        "randn_like",
        "randint",
        "randint_like",
        "randperm",
        "bernoulli",
        "normal",
        "poisson",
        "multinomial",
        "dropout",
        "feature_dropout",
        "alpha_dropout",
        "feature_alpha_dropout",
        "native_dropout",
        "_fused_dropout",
    )
    variable_functions = get_variable_functions_class()
    targets: dict[int, str] = {}
    native_types = (BuiltinFunctionType, MethodDescriptorType, WrapperDescriptorType)
    for name in names:
        for candidate in (torch_attr(name), getattr(variable_functions, name, None)):
            native = originals.get(id(candidate), candidate)
            if type(native) in native_types:
                targets[id(native)] = name
    attention = torch.nn.functional.scaled_dot_product_attention
    native_attention = originals.get(id(attention), attention)
    if type(native_attention) in native_types:
        targets[id(native_attention)] = "attention"
    return targets


def _map_tensors(value: Any, transform: Callable[[Any], Any]) -> Any:
    """Transport native tensor trees while retaining autograd copy edges."""
    import torch

    if isinstance(value, torch.Tensor):
        if type(value) not in (torch.Tensor, torch.nn.Parameter):
            raise ValueError("Stochastic device routing requires ordinary native tensors.")
        return transform(value)
    if isinstance(value, tuple):
        return tuple(_map_tensors(item, transform) for item in value)
    if isinstance(value, list):
        return [_map_tensors(item, transform) for item in value]
    if isinstance(value, dict):
        return {key: _map_tensors(item, transform) for key, item in value.items()}
    return value


def _uses_randomness(kind: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    """Avoid device round trips when a known stochastic operator has no active draws."""
    if kind in {"dropout", "feature_dropout", "alpha_dropout", "feature_alpha_dropout"}:
        probability = args[1] if len(args) > 1 else kwargs.get("p", 0.5)
        training = args[2] if len(args) > 2 else kwargs.get("train", True)
        return probability != 0 and training is not False
    if kind == "attention":
        return (args[4] if len(args) > 4 else kwargs.get("dropout_p", 0.0)) != 0
    return True


def route_stochastic_call(
    node: Any,
    kind: str | None,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    destination: Any,
) -> tuple[bool, Any]:
    """Execute recognized random calls on their captured device, then transport outputs.

    The original native operator and saved RNG/autocast context are retained.
    This routes the stochastic call only; other segment calls keep their placement.
    """
    if kind is None or destination is None or not _uses_randomness(kind, args, kwargs):
        return False, None
    import torch

    origin = getattr(node.op, "device_ref", None) or getattr(node.output_ref, "device", None)
    if origin is None:
        raise SplitUnsupportedError(
            "Stochastic replay requires the captured generator device.",
            context=SplitErrorContext(
                backend="torch", split_point="", reason="rng_device_unavailable"
            ),
            code=SplitUnsupportedError.code,
        )
    source, target = torch.device(str(origin)), torch.device(destination)
    if target.type == "cuda" and target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    if source == target:
        return False, None
    if kwargs.get("out") is not None or kwargs.get("generator") is not None:
        raise SplitUnsupportedError(
            "Cross-device random out= and explicit generators require an independent state contract.",
            context=SplitErrorContext(
                backend="torch", split_point="", reason="rng_device_state_unsupported"
            ),
            code=SplitUnsupportedError.code,
        )
    rng_states = getattr(node.op, "func_rng_states", None)
    has_device_state = (
        source.type == "cpu"
        and "torch" in (rng_states or {})
        or source.type == "cuda"
        and (
            len((rng_states or {}).get("torch_cuda_all", ())) > (source.index or 0)
            or source.index in (None, 0)
            and "torch_cuda" in (rng_states or {})
        )
    )
    if not has_device_state:
        raise SplitUnsupportedError(
            "Cross-device stochastic replay requires saved per-call RNG state.",
            context=SplitErrorContext(
                backend="torch", split_point="", reason="rng_state_unavailable"
            ),
            code=SplitUnsupportedError.code,
        )
    with _state.pause_logging(), torch.device(source):
        moved_args = _map_tensors(args, lambda value: value.to(source))
        moved_kwargs = _map_tensors(kwargs, lambda value: value.to(source))
        if "device" in moved_kwargs:
            moved_kwargs["device"] = source
        result = execute_with_restored_rng_autocast(
            node.target,
            moved_args,
            moved_kwargs,
            rng_states=rng_states,
            autocast_state=getattr(node.op, "func_autocast_state", None),
        )
        return True, _map_tensors(result, lambda value: value.to(target))


_RNG_FREE_TORCH_ATTR_NAMES = (
    "relu",
    "relu_",
    "conv1d",
    "conv2d",
    "conv3d",
    "conv_transpose2d",
    "batch_norm",
    "group_norm",
    "instance_norm",
    "layer_norm",
    "embedding",
    "matmul",
    "bmm",
    "mm",
    "addmm",
    "sigmoid",
    "tanh",
    "silu",
    "softmax",
    "log_softmax",
    "max_pool2d",
    "avg_pool2d",
    "flatten",
    "cat",
    "stack",
    "concat",
    "sum",
    "mean",
    "clamp",
    "where",
    "split",
    "split_with_sizes",
    "chunk",
    "squeeze",
    "unsqueeze",
    "transpose",
    "reshape",
    "permute",
    "abs",
    "neg",
    "sqrt",
    "rsqrt",
    "reciprocal",
    "sin",
    "cos",
    "exp",
    "log",
    "mul",
    "add",
    "sub",
    "div",
    "add_",
    "mul_",
    "sub_",
    "div_",
    "arange",
    "floor_divide",
    "pow",
    "linspace",
    "meshgrid",
    "topk",
    "gather",
    "grid_sampler",
    "zeros",
    "zeros_like",
    "ones",
    "ones_like",
    "full",
    "full_like",
    "_shape_as_tensor",
)

_RNG_FREE_NN_FUNC_NAMES = (
    "linear",
    "gelu",
    "silu",
    "interpolate",
    "adaptive_avg_pool2d",
    "adaptive_max_pool2d",
    "avg_pool2d",
    "max_pool2d",
    "hardtanh",
    "hardtanh_",
    "leaky_relu",
    "leaky_relu_",
    "elu",
    "prelu",
    "mish",
    "pad",
    "group_norm",
    "layer_norm",
    "batch_norm",
    "rms_norm",
    "embedding",
    "normalize",
    "pixel_shuffle",
    "unfold",
    "fold",
)

_RNG_FREE_TENSOR_METHOD_NAMES = (
    "view",
    "permute",
    "__getitem__",
    "__mul__",
    "__rmul__",
    "__add__",
    "__radd__",
    "__iadd__",
    "__imul__",
    "__isub__",
    "__itruediv__",
    "__sub__",
    "__rsub__",
    "__truediv__",
    "__rtruediv__",
    "__floordiv__",
    "__neg__",
    "__invert__",
    "__eq__",
    "__ne__",
    "__gt__",
    "__lt__",
    "__ge__",
    "__le__",
    "__and__",
    "__or__",
    "__xor__",
    "contiguous",
    "transpose",
    "reshape",
    "flatten",
    "squeeze",
    "unsqueeze",
    "unbind",
    "chunk",
    "split",
    "narrow",
    "select",
    "index_select",
    "relu",
    "relu_",
    "sigmoid",
    "tanh",
    "sin",
    "cos",
    "masked_fill",
    "masked_fill_",
    "masked_select",
    "sum",
    "mean",
    "max",
    "min",
    "clamp",
    "clamp_",
    "abs",
    "sqrt",
    "rsqrt",
    "pow",
    "exp",
    "log",
    "add",
    "mul",
    "sub",
    "div",
    "add_",
    "mul_",
    "sub_",
    "div_",
    "matmul",
    "bmm",
    "expand",
    "repeat",
    "cumsum",
    "softmax",
    "log_softmax",
    "float",
    "half",
    "bfloat16",
    "int",
    "long",
    "bool",
    "to",
    "type_as",
    "clone",
    "new_zeros",
    "prod",
    "all",
    "any",
    "numel",
    "size",
    "dim",
    "t",
    "flip",
    "roll",
    "detach",
)


def resolve_rng_free_torch_targets(torch: Any) -> tuple[Any, ...]:
    """Resolve the exact-identity set of deterministic Torch builtins and wrappers."""

    from .._utils.display import identity

    variable_functions = get_variable_functions_class()
    decorated_to_orig, _ = _state.wrap_epoch_ledgers()
    native_types = (BuiltinFunctionType, MethodDescriptorType, WrapperDescriptorType)

    nn_candidates = tuple(
        getattr(torch.nn.functional, name, None) for name in _RNG_FREE_NN_FUNC_NAMES
    )
    candidates = (
        *nn_candidates,
        getattr(variable_functions, "meshgrid", None),
        *(torch_attr(name) for name in _RNG_FREE_TORCH_ATTR_NAMES),
        *(getattr(torch.Tensor, name, None) for name in _RNG_FREE_TENSOR_METHOD_NAMES),
    )
    originals = (decorated_to_orig.get(id(target), target) for target in candidates)
    builtins = tuple(target for target in originals if type(target) in native_types)

    python_candidates = (
        identity,
        getattr(torch.Tensor, "unflatten", None),
        *(fn for fn in nn_candidates if fn is not None and type(fn) not in native_types),
    )
    python_targets = tuple(
        decorated_to_orig.get(id(fn), fn) for fn in python_candidates if fn is not None
    )
    return (*builtins, *python_targets)
