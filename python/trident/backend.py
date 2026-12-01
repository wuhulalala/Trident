# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import copy
import ctypes
import gc
import inspect
import operator
from collections.abc import Callable
from itertools import islice
from typing import TYPE_CHECKING, Any, Final

import sympy
import torch
import tvm_ffi as runtime
import tvm_ffi.utils as runtime_utils
from torch.export._trace import _extract_fake_inputs
from torch.export.graph_signature import (
    InputKind,
    SymBoolArgument,
    SymFloatArgument,
    SymIntArgument,
    TensorArgument,
)
from torch.utils import _pytree as pytree

from trident.core import (
    ir,
    passmanager,
    register_all_dialects,
    register_all_passes,
)
from trident.core.dialects import transform, tvm_ffi
from trident.core.execution_engine import ExecutionEngine
from trident.ffi import Exception
from trident.utils.runtime import find_runtime_libraries
from trident.utils.types import array_type, value_type

from . import pytree as _pytree  # noqa: F401 - Register scalar nodes before export.
from .guards import parse_guards
from .guards.scope import Scope
from .guards.tree import Root
from .importer import TridentFxImporter

if TYPE_CHECKING:
    from torch.export.dynamic_shapes import _DimHint

# Retain created MLIR ExecutionEngine instances for the lifetime of the
# process. Destroying an LLVM ORC LLJIT ExecutionEngine after repeated
# dispatcher rebuilds can leave dangling EH-frame (FDE) entries in libgcc_s,
# causing subsequent C++ exception unwinding (_Unwind_Find_FDE) to crash with
# SIGSEGV/SIGABRT or deadlock inside signal-handler backtraces.
_RETAINED_EXECUTION_ENGINES: list[ExecutionEngine] = []


_TORCH_TENSOR = torch.Tensor
_FFI_TENSOR = runtime.Tensor


def init_fast_unwrap() -> Callable[[Any], Any]:
    try:
        from trident.ffi import _fast_unwrap
    except Exception:
        return torch.from_dlpack
    try:
        probe = runtime.from_dlpack(torch.empty(0))
        handle = probe.__ctypes_handle__().value
        raw = ctypes.string_at(id(probe), 64)
        offset = None
        for off in range(16, 64, 8):
            if int.from_bytes(raw[off : off + 8], "little") == handle:
                offset = off
                break
        if offset is None:
            return torch.from_dlpack
        _fast_unwrap.init(torch.from_dlpack, offset)
        return _fast_unwrap.unwrap_tensor
    except Exception:
        return torch.from_dlpack


_FROM_DLPACK = init_fast_unwrap()
_PASSTHROUGH_TYPES = frozenset((torch.Tensor, int, float, bool, type(None)))


def _convert_input_leaf(leaf: Any) -> Any:
    if isinstance(leaf, torch.device):
        return runtime.device(f"{leaf}")
    if isinstance(leaf, torch.dtype):
        return runtime.convert(leaf)
    return leaf


def _convert_output_leaf(leaf: Any) -> Any:
    return _FROM_DLPACK(leaf) if type(leaf) is _FFI_TENSOR else leaf


def _map_containers(value: Any, convert: Callable[[Any], Any]) -> Any:
    """Convert leaves while preserving Python containers and unpacking FFI Arrays."""
    t = type(value)
    if t in _PASSTHROUGH_TYPES:
        return value
    if t is _FFI_TENSOR:
        return convert(value)
    if isinstance(value, (runtime.Array, list)):
        return [_map_containers(element, convert) for element in value]
    elif isinstance(value, tuple):
        return tuple(_map_containers(element, convert) for element in value)
    elif isinstance(value, dict):
        return {
            key: _map_containers(element, convert) for key, element in value.items()
        }
    else:
        return convert(value)


class TridentGraphModule:
    """Imports a Torch FX graph into MLIR and executes through TVM FFI.

    Maintains a list of sub-modules, one per unique guard specialization
    encountered at call time.  On each ``compile()`` call the class builds
    a fresh combined module that contains every sub-module plus a TVM FFI
    dispatcher. The first candidate whose guards match executes exactly once;
    its result or failure ends the call.
    """

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if not kwargs:
            fast = self._fast_call
            if fast is not None:
                return fast(*args)
        result = self.executor(*args, **kwargs)
        if type(result) is _TORCH_TENSOR:
            return result
        if isinstance(result, Exception):
            kind = result.get_kind()
            if kind == "GuardMiss":
                return self.compile(*args, **kwargs)
            raise RuntimeError(f"Compiled execution failed: {kind}")
        return result

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        dynamic: bool = True,
    ) -> None:
        self._signature: Final[inspect.Signature] = inspect.signature(fn)
        self.fn: Final[Callable[..., Any]] = fn
        self.dynamic: Final[bool] = dynamic
        self.ctx: Final[ir.Context] = ir.Context()
        register_all_dialects(self.ctx)
        register_all_passes()
        self._sub_modules: list[ir.Module] = []
        self._dispatcher: Root = Root()
        self._fast_call: Callable[..., Any] | None = None
        self.executor: Callable[..., Any] = self.compile

    def __name__(self) -> str:
        return self.fn.__name__

    def compile(self, *args: Any, **kwargs: Any) -> Any:
        """Export and import one specialization, then rebuild its dispatcher."""
        index = len(self._sub_modules)

        bound: inspect.BoundArguments = self._signature.bind(*args, **kwargs)
        bound.apply_defaults()
        exported_gm, gs = torch._dynamo.export(
            self.fn,
            aten_graph=True,
            assume_static_by_default=not self.dynamic,
        )(*args, **kwargs)
        fake_args, fake_kwargs, fake_mode = _extract_fake_inputs(
            exported_gm, args, kwargs
        )
        shape_env = fake_mode.shape_env
        assert shape_env is not None, "Dynamo FakeTensorMode does not have a ShapeEnv"
        dimensions: dict[sympy.Symbol, torch.export.Dim | _DimHint] = {}
        dynamic_shapes = torch.export.ShapesCollection()

        input_values, input_structure = pytree.tree_flatten((args, kwargs))
        fake_values = input_structure.flatten_up_to((fake_args, fake_kwargs))
        for value, fake_value in zip(input_values, fake_values, strict=True):
            if not isinstance(value, torch.Tensor):
                continue
            assert isinstance(fake_value, torch.Tensor), (
                "Dynamo placeholder for a Tensor input does not contain FakeTensor metadata"
            )
            assert value.dim() == fake_value.dim(), (
                f"Dynamo FakeTensor has rank {fake_value.dim()}, but its input "
                f"has rank {value.dim()}"
            )
            shape: dict[int, torch.export.Dim | _DimHint] = {}
            for dimension_index, size in enumerate(fake_value.shape):
                if not isinstance(size, torch.SymInt):
                    continue
                expression = size.node.expr
                symbols = expression.free_symbols
                concrete_size = value.shape[dimension_index]
                if not symbols:
                    assert expression.is_Integer is True, (
                        f"Dynamo dimension {expression} is neither static nor symbolic"
                    )
                    assert operator.index(round(expression)) == concrete_size, (
                        f"Dynamo dimension {expression} does not match input size "
                        f"{concrete_size}"
                    )
                    continue
                assert len(symbols) == 1, (
                    f"cannot represent Dynamo dimension {expression} with torch.export.Dim"
                )
                [symbol] = symbols
                coefficient = expression.coeff(symbol)
                offset = expression.subs(symbol, 0)
                assert (
                    coefficient.is_Integer is True
                    and coefficient > 0
                    and offset.is_Integer is True
                    and expression == coefficient * symbol + offset
                ), (
                    f"cannot represent Dynamo dimension {expression} with torch.export.Dim"
                )
                dimension = dimensions.get(symbol)
                if dimension is None:
                    value_range = shape_env.var_to_range.get(symbol)
                    options: dict[str, int] = {}
                    if value_range is not None:
                        if value_range.lower.is_Integer is True:
                            options["min"] = operator.index(round(value_range.lower))
                        if value_range.upper.is_Integer is True:
                            options["max"] = operator.index(round(value_range.upper))
                    dimension = torch.export.Dim.AUTO(**options)
                    dimensions[symbol] = dimension
                if coefficient != 1:
                    dimension = operator.index(round(coefficient)) * dimension
                if offset != 0:
                    dimension = dimension + operator.index(round(offset))
                shape[dimension_index] = dimension
            dynamic_shapes[value] = shape
        exported_program: torch.export.ExportedProgram = torch.export.export(
            copy.deepcopy(exported_gm),
            args,
            kwargs,
            dynamic_shapes=dynamic_shapes,
            strict=False,
        )
        warmup_result = torch.fx.Interpreter(exported_program.module()).run(
            *pytree.tree_leaves(exported_program.example_inputs)
        )

        self._output_spec: pytree.TreeSpec = pytree.tree_structure(warmup_result)

        importer = TridentFxImporter(context=self.ctx, specialization_id=index)
        main_func_name = f"main_{index}"

        # Describe original parameters and execution-local FX input bindings.
        with self.ctx:
            input_specs = exported_program.graph_signature.input_specs
            exported_input_values = pytree.tree_leaves(exported_program.example_inputs)
            assert len(input_specs) == len(exported_input_values), (
                f"ExportedProgram input specs do not match flattened exported inputs: got {len(input_specs)} specs and {len(exported_input_values)} values"
            )

            exported_args, exported_kwargs = exported_program.example_inputs
            exported_bound: inspect.BoundArguments = self._signature.bind(
                *exported_args, **exported_kwargs
            )
            positional_names: list[str] = [
                name
                for name, parameter in self._signature.parameters.items()
                if parameter.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            assert len(exported_args) <= len(positional_names), (
                "variadic positional inputs are unsupported"
            )
            # Traverse in export order; dispatch parameters retain signature order.
            provided_names: list[str] = [
                *islice(positional_names, len(exported_args)),
                *exported_kwargs,
            ]
            input_spec_iter = iter(input_specs)
            producers: dict[str, torch.fx.Node] = {
                node.name: node for node in exported_program.graph.nodes
            }
            input_paths: dict[str, list[int | str]] = {}

            def build_type(value: Any, input_path: list[int | str]) -> ir.Type:
                if isinstance(value, (torch.device, torch.dtype)):
                    return value_type(value)
                if isinstance(value, (list, tuple)):
                    child_types: list[ir.Type] = [
                        build_type(child, [*input_path, index])
                        for index, child in enumerate(value)
                    ]
                    return (
                        tvm_ffi.api.TupleType.get(child_types)
                        if isinstance(value, tuple)
                        else array_type(child_types)
                    )
                assert pytree.tree_structure(value).is_leaf(), (
                    f"unsupported input container: {type(value)}"
                )
                input_spec = next(input_spec_iter)
                if input_spec.kind == InputKind.USER_INPUT and isinstance(
                    input_spec.arg,
                    (SymBoolArgument, SymFloatArgument, SymIntArgument, TensorArgument),
                ):
                    input_paths[input_spec.arg.name] = input_path
                    return value_type(producers[input_spec.arg.name].meta["val"])
                return value_type(value)

            input_types: dict[str, ir.Type] = {
                name: build_type(exported_bound.arguments[name], [name])
                for name in provided_names
            }
            input_types = {
                name: input_types[name] if name in input_types else value_type(value)
                for name, value in bound.arguments.items()
            }
        importer.import_program(
            exported_program,
            func_name=main_func_name,
            input_types=input_types,
            input_paths=input_paths,
        )
        torch._dynamo.reset()
        self._dispatcher.add(parse_guards(gs), input_types, main_func_name)
        self._sub_modules.append(importer.module)
        self.executor = self.stub_compile()
        gc.collect()
        return warmup_result

    def stub_compile(self) -> Callable[..., Any]:
        """Build the combined module and semantic dispatcher, lower it,
        JIT-compile, and return a callable executor.

        Called after each export to include the new specialization.
        """
        # Merge cloned sub-modules so repeated compilation preserves the originals.
        fn_file: str = inspect.getfile(self.fn)
        _, fn_line = inspect.getsourcelines(self.fn)
        combined: ir.Module = ir.Module.create(
            loc=ir.Location.file(fn_file, fn_line, col=0, context=self.ctx)
        )
        for sub_mod in self._sub_modules:
            with self.ctx, sub_mod.operation.location:
                for attr_name in sub_mod.operation.attributes:
                    if (
                        attr_name not in combined.operation.attributes
                        and not attr_name.startswith("sym_name")
                    ):
                        combined.operation.attributes[attr_name] = (
                            sub_mod.operation.attributes[attr_name]
                        )

                transform.interpreter.copy_symbols_and_merge_into(
                    combined.operation,
                    sub_mod.operation,
                )

        self._build_dispatcher(combined)

        # Lower all functions, including the dispatcher, together.
        with self.ctx:
            passmanager.PassManager.parse(
                "builtin.module(trident-lowering-pipeline)",
            ).run(combined.operation)

        # Keep the execution engine alive through the FFI callable.
        engine: ExecutionEngine = ExecutionEngine(
            combined,
            opt_level=3,
            shared_libs=find_runtime_libraries(),
        )
        engine.initialize()
        _RETAINED_EXECUTION_ENGINES.append(engine)

        symbol: str = f"__tvm_ffi_{self.fn.__name__}"
        ptr: int = engine.raw_lookup(symbol)
        assert ptr is not None, (
            f"symbol not found: {symbol}; "
            f"available: {[op.sym_name.value for op in combined.body.operations if hasattr(op, 'sym_name')]}"
        )

        fn: runtime.Function = runtime.Function.__from_mlir_packed_safe_call__(
            ptr,
            keep_alive_object=engine,
        )

        output_spec = getattr(self, "_output_spec", None)
        output_is_leaf = output_spec is not None and output_spec.is_leaf()

        def invoke(*values: Any) -> Any:
            raw = fn(
                *(
                    value
                    if type(value) in _PASSTHROUGH_TYPES
                    else _map_containers(value, _convert_input_leaf)
                    for value in values
                )
            )
            if output_is_leaf and type(raw) is _FFI_TENSOR:
                return _FROM_DLPACK(raw)
            result = (
                raw
                if type(raw) in _PASSTHROUGH_TYPES
                else _map_containers(raw, _convert_output_leaf)
            )
            if isinstance(result, Exception):
                kind = result.get_kind()
                if kind != "GuardMiss":
                    raise RuntimeError(f"Compiled execution failed: {kind}")
                return result
            spec = self._output_spec
            if spec.is_leaf():
                return result
            count = spec.num_leaves
            leaves: list[Any] = (
                [] if count == 0 else [result] if count == 1 else list(result)
            )
            return pytree.tree_unflatten(leaves, spec)

        self._fast_call = (
            self._build_fast_call(fn, invoke, output_is_leaf)
            if output_spec is not None
            else None
        )

        return runtime_utils.kwargs_wrapper.make_kwargs_wrapper_from_signature(
            invoke, self._signature
        )

    def _build_fast_call(
        self,
        fn: runtime.Function,
        fallback_invoke: Callable[..., Any],
        output_is_leaf: bool,
    ) -> Callable[..., Any] | None:
        params = list(self._signature.parameters.values())
        if any(
            p.kind
            not in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
            for p in params
        ):
            return None
        n_total = len(params)
        n_req = sum(p.default is inspect.Parameter.empty for p in params)
        if any(type(p.default) not in _PASSTHROUGH_TYPES for p in params[n_req:]):
            return None
        defaults = tuple(p.default for p in params[n_req:])
        # Generate a tiny arity-specialized fast path avoiding kwargs_wrapper,
        # generators, lambdas, _map_containers, and pytree.tree_unflatten.
        arg_names = [f"a{i}" for i in range(n_total)]
        sig_parts = []
        for i in range(n_total):
            if i < n_req:
                sig_parts.append(arg_names[i])
            else:
                sig_parts.append(f"{arg_names[i]}=_d{i - n_req}")
        sig_str = ", ".join(sig_parts)
        call_str = ", ".join(arg_names)
        check_parts = [f"type({a}) in _PT" for a in arg_names]
        check_str = " and ".join(check_parts) if check_parts else "True"

        ns: dict[str, Any] = {
            "_fn": fn,
            "_FT": _FFI_TENSOR,
            "_from_dlpack": _FROM_DLPACK,
            "_PT": _PASSTHROUGH_TYPES,
            "_Exc": Exception,
            "_compile": self.compile,
            "_fallback": fallback_invoke,
        }
        for i, val in enumerate(defaults):
            ns[f"_d{i}"] = val

        if output_is_leaf:
            body = (
                f"def _fast({sig_str}):\n"
                f"    if {check_str}:\n"
                f"        r = _fn({call_str})\n"
                f"        if type(r) is _FT:\n"
                f"            return _from_dlpack(r)\n"
                f"        if isinstance(r, _Exc):\n"
                f"            k = r.get_kind()\n"
                f"            if k == 'GuardMiss':\n"
                f"                return _compile({call_str})\n"
                f"            raise RuntimeError(f'Compiled execution failed: {{k}}')\n"
                f"        return r\n"
                f"    r = _fallback({call_str})\n"
                f"    if isinstance(r, _Exc):\n"
                f"        return _compile({call_str})\n"
                f"    return r\n"
            )
        else:
            body = (
                f"def _fast({sig_str}):\n"
                f"    r = _fallback({call_str})\n"
                f"    if isinstance(r, _Exc):\n"
                f"        return _compile({call_str})\n"
                f"    return r\n"
            )
        exec(body, ns)
        return ns["_fast"]

    def _build_dispatcher(self, combined: ir.Module) -> None:
        """Generate the ordered guard tree directly as an execute-region CFG."""
        with self.ctx, combined.operation.location, ir.InsertionPoint(combined.body):
            any_type = tvm_ffi.api.AnyType.get()
            parameter_types: list[ir.Type] = [tvm_ffi.abi.PackArgumentsType.get()]
            dispatcher = tvm_ffi.api.PackFuncOp(
                self.fn.__name__,
                ir.TypeAttr.get(ir.FunctionType.get(parameter_types, [any_type])),
            )
            entry = dispatcher.add_entry_block()
            with ir.InsertionPoint(entry):
                [arguments] = entry.arguments
                success, payload = self._dispatcher.build(Scope(arguments))
                tvm_ffi.api.return_(success, payload)
