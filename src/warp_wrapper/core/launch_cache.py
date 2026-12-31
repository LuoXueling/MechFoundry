"""Kernel launches with cached argument packing: ``wp.launch``'s semantics, less host time.

``wp.launch`` converts every argument to its ctypes form, and for a generic kernel infers the
overload from the argument types, on every call: about 20 µs of host time per launch with a
handful of arguments (about 45 µs for a generic kernel) on the machines MechFoundry runs on,
against a few µs of GPU time for most of the small kernels of a Newton iteration.  Where the
host sets the pace (the line search, the residual, the small kernels around the assembly), that
packing is a large part of the iteration's time.

:func:`launch` keeps a few recorded launches (``wp.launch(..., record_cmd=True)``, a
``wp.Launch``) per call site, kernel overload and device: one per launch size, up to ``_WAYS``
sizes.  A call replays the launch of its size with the arguments that differ from that launch's
re-packed (none, mostly).  A size the site was called with before (a hierarchy's levels, called
in turn) gets a launch of its own (a copy of the last used one, resized), so each level's launch
is replayed as it is; a size not seen before resizes the last used launch (as sizes that change
from call to call do).
Arguments are equal when they pack to equal bytes:

* an array whose data pointer, shape, strides, dtype, gradient pointer and gradient flag equal
  (those are all the packed ``array_t`` holds; the array objects themselves are not kept alive);
* an array descriptor (``array_t``, which ``wp.launch`` takes verbatim) with the same bytes (a
  copy is kept, not the descriptor, so a tensor it keeps alive is not kept alive here either;
  the same for the descriptor ``wp.launch`` makes of a tensor passed as an array);
* a Python ``int``/``float``/``bool`` or Warp scalar of the same type and value;
* anything else (structs, vectors, matrices, ...) never: re-packed on every call.

The kernel, its overload and the packed parameters are those ``wp.launch`` would pass, so the
results are bit-identical.  Plain ``wp.launch`` is used instead when a ``wp.Tape`` is recording
(the tape needs its launch records), for adjoint launches, ``record_cmd``, adjoint inputs or
outputs, CPU devices, kernels that need Warp's deterministic launch path (atomics under
``wp.config.deterministic``), while ``wp.config.print_launches`` or ``verify_cuda`` is on, and
during an APIC capture (``wp.capture_begin(apic=True)``: a recorded launch is not captured there).

Usage: ``from .launch_cache import launch`` and call it as ``wp.launch``.
"""

from __future__ import annotations

import copy
import ctypes
import math
import operator
import sys
import threading

import warp as wp
from warp._src import context as _wp_context
from warp._src.types import array as _wp_array
from warp._src.types import array_t as _array_t
from warp._src.types import scalar_types as _wp_scalar_types

__all__ = ["launch", "clear"]

_SCALARS = frozenset(_wp_scalar_types)
_PY_SCALARS = (int, float, bool)
_tls = threading.local()
_PLAIN = object()  # a slot that always goes through wp.launch
_WAYS = 8  # recorded launches kept per call site


def clear() -> None:
    """Drop this thread's recorded launches (the next call of each site records anew)."""
    _tls.cache = {}


def _scalar_key(t, v):
    # -0.0 == 0.0, so the sign goes in the key too, for Python and NumPy floats
    # alike (a Warp scalar's value may be either); a NaN never equals itself:
    # always re-packed.
    try:
        return (t, v, math.copysign(1.0, v))
    except TypeError:
        return (t, v)


def _arg_key(a):
    """What the packed form of *a* depends on, or None (always re-pack)."""
    t = type(a)
    if t in _PY_SCALARS:
        return _scalar_key(t, a)
    if t in _SCALARS:
        return _scalar_key(t, a.value)
    if isinstance(a, _wp_array):
        g = a.grad
        return (t, a.ptr, a.shape, a.strides, a.dtype, None if g is None else g.ptr, a._retain_grad)
    if t is _array_t:
        return (t, bytes(a))
    return None


def _type_key(a, k):
    """What a generic kernel's overload depends on (``Kernel.infer_argument_types``)."""
    if k is not None and len(k) == 7:
        return (k[0], k[4], len(k[2]))
    return type(a)


def _own_copies(cmd, args, idx):
    """Replace the packed descriptors of ``args[i]`` (i in ``idx``) that are not a ``wp.array``'s
    own (a descriptor passed in, or one made of a tensor, which keeps the tensor alive) by copies
    of their bytes."""
    params, addr = cmd.params, cmd.params_addr
    for i in idx:
        p = params[i + 1]
        if type(p) is _array_t and not isinstance(args[i], _wp_array):
            c = _array_t.from_buffer_copy(p)
            params[i + 1] = c
            addr[i + 1] = ctypes.c_void_p(ctypes.addressof(c))


def _copy(cmd):
    """Another ``wp.Launch`` with ``cmd``'s parameters (``set_dim`` and ``set_param_at_index``
    replace a parameter's packed object, so the two share none they change)."""
    c = copy.copy(cmd)
    c.params = list(cmd.params)
    c.params_addr = (ctypes.c_void_p * len(cmd.params_addr))(*cmd.params_addr)
    return c


def _plain(kernel, dim, inputs, outputs, adj_inputs, adj_outputs, device, stream, adjoint, record_tape,
           record_cmd, max_blocks, block_dim):
    return wp.launch(kernel, dim, inputs=inputs, outputs=outputs, adj_inputs=adj_inputs,
                     adj_outputs=adj_outputs, device=device, stream=stream, adjoint=adjoint,
                     record_tape=record_tape, record_cmd=record_cmd, max_blocks=max_blocks,
                     block_dim=block_dim)


def launch(kernel, dim, inputs=(), outputs=(), adj_inputs=(), adj_outputs=(), device=None, stream=None,
           adjoint=False, record_tape=True, record_cmd=False, max_blocks=0, block_dim=256):
    """``wp.launch`` with the argument packing cached per call site (module docstring)."""
    rt = _wp_context.runtime
    cfg = wp.config
    if (adjoint or record_cmd or adj_inputs or adj_outputs or rt is None or (record_tape and rt.tape)
            or cfg.print_launches or cfg.verify_cuda or getattr(rt, "_apic_capture", None) is not None):
        return _plain(kernel, dim, inputs, outputs, adj_inputs, adj_outputs, device, stream, adjoint,
                      record_tape, record_cmd, max_blocks, block_dim)
    dev = stream.device if stream is not None else rt.get_device(device)
    if not dev.is_cuda:
        return _plain(kernel, dim, inputs, outputs, adj_inputs, adj_outputs, device, stream, adjoint,
                      record_tape, record_cmd, max_blocks, block_dim)
    args = list(inputs) + list(outputs) if outputs else inputs
    keys = [_arg_key(a) for a in args]
    f = sys._getframe(1)
    slot = (kernel, f.f_code, f.f_lineno, dev.ordinal, block_dim, max_blocks)
    if kernel.is_generic:
        slot = slot + tuple(_type_key(a, k) for a, k in zip(args, keys))
    try:
        dkey = operator.index(dim)  # an int, or a NumPy integer, as wp.launch takes
        size = dkey
    except TypeError:
        try:
            dkey = tuple(operator.index(d) for d in dim)
        except TypeError:
            return _plain(kernel, dim, inputs, outputs, (), (), device, stream, False, record_tape, False,
                          max_blocks, block_dim)
        size = 1
        for d in dkey:
            size *= d
    if size <= 0:
        return None  # wp.launch launches nothing either (and no tape is recording)
    cache = getattr(_tls, "cache", None)
    if cache is None:
        cache = _tls.cache = {}
    st = cache.get(slot)
    if st is _PLAIN:
        return _plain(kernel, dim, inputs, outputs, (), (), device, stream, False, record_tape, False,
                      max_blocks, block_dim)
    if st is not None:
        # st: [launch size -> entry, the entry used last, launch sizes this site was called with]
        # an entry: [recorded launch, argument keys, launch size, arguments packed on every call]
        ents, e = st[0], st[1]
        if block_dim not in kernel.module.hashers or e[0].module_exec is not kernel.module.execs.get((dev.context, block_dim)):
            # The module was rebuilt since, or marked modified (wp.set_module_options, a generic
            # kernel's new overload, ...; its next load decides whether it recompiles): record
            # anew through wp.launch.  Its hashers are per block_dim: a reload at another
            # block_dim does not make this site's executable current.
            st = None
        elif len(e[1]) != len(keys):
            # another number of arguments: wp.launch reports it
            del cache[slot]
            return _plain(kernel, dim, inputs, outputs, (), (), device, stream, False, record_tape, False,
                          max_blocks, block_dim)
        else:
            if e[2] != dkey:
                e = ents.get(dkey)
                if e is None:
                    seen = st[2]
                    e = st[1]
                    if dkey in seen and len(ents) < _WAYS:
                        # a size this site comes back to (a hierarchy's levels): a launch of its
                        # own, a copy of the last used one
                        e = [_copy(e[0]), e[1], e[2], e[3]]
                    else:
                        # a size not seen before: the last used launch (sizes that change from
                        # call to call do not fill the slot with launches used once)
                        if len(seen) >= 64:
                            seen.clear()
                        seen.add(e[2])
                        del ents[e[2]]
                    try:
                        e[0].set_dim(dkey)
                    except Exception:
                        del cache[slot]
                        return _plain(kernel, dim, inputs, outputs, (), (), device, stream, False,
                                      record_tape, False, max_blocks, block_dim)
                    e[2] = dkey  # its arguments re-packed below where they differ
                    ents[dkey] = e
                    seen.add(dkey)
            if e is not None:
                st[1] = e
                cmd, old = e[0], e[1]
                try:
                    if old == keys:
                        if e[3]:  # arguments packed on every call
                            for i in e[3]:
                                cmd.set_param_at_index(i, args[i])
                            _own_copies(cmd, args, e[3])
                    else:
                        # re-pack the arguments that differ
                        params = cmd.params
                        nones = []
                        for i, k in enumerate(keys):
                            if k is None:
                                nones.append(i)
                            elif k == old[i]:
                                continue
                            a = args[i]
                            cmd.set_param_at_index(i, a)
                            if type(params[i + 1]) is _array_t and not isinstance(a, _wp_array):
                                _own_copies(cmd, args, (i,))
                        e[1], e[3] = keys, nones
                except Exception:
                    # Let wp.launch report (or accept) the arguments as it always does.
                    del cache[slot]
                    return _plain(kernel, dim, inputs, outputs, (), (), device, stream, False, record_tape,
                                  False, max_blocks, block_dim)
                cmd.launch(stream)
                return None
    cmd = _plain(kernel, dim, inputs, outputs, (), (), device, stream, False, record_tape, True,
                 max_blocks, block_dim)
    if cmd is None:
        return None
    meta = getattr(cmd.hooks, "det_launch_meta", None)
    if type(cmd) is not _wp_context.Launch or (meta is not None and meta.needs_deterministic):
        # Warp's deterministic launch path: always through wp.launch.
        cache[slot] = _PLAIN
        return _plain(kernel, dim, inputs, outputs, (), (), device, stream, False, record_tape, False,
                      max_blocks, block_dim)
    cmd.fwd_args = None  # do not keep the arrays alive (their packed form is in cmd.params)
    _own_copies(cmd, args, range(len(args)))
    e = [cmd, keys, dkey, [i for i, k in enumerate(keys) if k is None]]
    if st is None:
        cache[slot] = [{dkey: e}, e, {dkey}]
    else:
        st[0][dkey] = e
        st[1] = e
    cmd.launch(stream)
    return None
