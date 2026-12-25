"""Reading device arrays on the host: fetch() reads several with one synchronize, into kept pinned buffers."""

from __future__ import annotations

import numpy as np
import warp as wp

_FETCH_BUFS: dict = {}  # (pointer, shape, dtype) -> pinned host buffer, for fetch()


def fetch(*arrays: wp.array) -> list[np.ndarray]:
    """The arrays as numpy, read together: device arrays are queued into pinned host buffers and waited for once (one
    synchronize instead of one per array) and returned as fresh copies; CPU arrays as array.numpy()."""
    hosts, dev = [], []
    for a in arrays:
        if not a.device.is_cuda or not a.is_contiguous:
            hosts.append(a)
            continue
        if len(_FETCH_BUFS) > 256:
            _FETCH_BUFS.clear()
        k = (a.ptr, a.shape, a.dtype)
        h = _FETCH_BUFS.get(k)
        if h is None:
            h = _FETCH_BUFS[k] = wp.empty(a.shape, dtype=a.dtype, device="cpu", pinned=True)
        wp.copy(h, a)
        hosts.append(h)
        dev.append(a.device)
    seen = set()
    for d in dev:  # warp devices are not hashable: one synchronize per device alias
        if d.alias not in seen:
            seen.add(d.alias)
            wp.synchronize_device(d)
    return [h.numpy().copy() if h is not a else a.numpy() for h, a in zip(hosts, arrays)]
