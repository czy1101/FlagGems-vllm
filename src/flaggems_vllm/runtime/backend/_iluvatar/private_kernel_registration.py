# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Install the Iluvatar FP64 override for batch_shard._pack_logprobs_kernel.

Called after public ops load; preserve the original for non-FP64 inputs.
Installation is idempotent. Optional audit logging is controlled by
FG_ILUVATAR_C3_AUDIT_FILE.
"""

import os
import sys
from datetime import datetime, timezone

_TARGET_MODULE = "flaggems_vllm.ops.batch_shard"
_TARGET_ATTR = "_pack_logprobs_kernel"

# Optional audit log; disabled by default.
_AUDIT_ENV_VAR = "FG_ILUVATAR_C3_AUDIT_FILE"

# Prevent repeated installation in this process.
_INSTALL_DONE = False


def _audit(event, detail):
    """Append an audit event if logging is enabled."""
    path = os.environ.get(_AUDIT_ENV_VAR, "")
    if not path:
        return
    try:
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        line = "%s pid=%d ppid=%d event=%s target=%s.%s %s\n" % (
            stamp,
            os.getpid(),
            os.getppid(),
            event,
            _TARGET_MODULE,
            _TARGET_ATTR,
            detail,
        )
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line)
    except OSError:
        # Audit failures must not affect installation or dispatch.
        pass


def _fail(detail):
    _audit("install_fail", "reason=" + detail)
    raise RuntimeError("private_kernel_registration: " + detail)


def _current(target_mod):
    return getattr(target_mod, _TARGET_ATTR, None)


def install_pack_logprobs_override():
    """Install once on Iluvatar; reject missing or unexpected targets."""
    global _INSTALL_DONE
    if _INSTALL_DONE:
        _audit("install_skip", "reason=already_done_in_process")
        return _current(sys.modules.get(_TARGET_MODULE))

    # Apply only to the Iluvatar backend.
    from flaggems_vllm.runtime import device as _runtime_device

    if _runtime_device.vendor_name != "iluvatar":
        _INSTALL_DONE = True
        _audit("install_skip", "reason=vendor_not_iluvatar")
        return None

    # The public target must exist before installation.
    target_mod = sys.modules.get(_TARGET_MODULE)
    if target_mod is None:
        _fail(
            "%s has not been imported; install the override after the public "
            "ops package is loaded (as ordered in flaggems_vllm/__init__.py)"
            % _TARGET_MODULE
        )
    current = _current(target_mod)
    if current is None:
        _fail(
            "%s.%s is missing; the public module is not in the expected state"
            % (_TARGET_MODULE, _TARGET_ATTR)
        )

    # Resolve the factory registered for this target.
    from flaggems_vllm.runtime.backend._iluvatar import (
        private_kernels as _c3,
    )

    adapter_cls = getattr(_c3, "_PackLogprobsFp64Dispatch", None)
    registry = getattr(_c3, "PRIVATE_KERNELS", None)
    key = (_TARGET_MODULE, _TARGET_ATTR)
    factory = registry.get(key) if isinstance(registry, dict) else None
    if adapter_cls is None or factory is None:
        _fail(
            "C3(%s) is missing _PackLogprobsFp64Dispatch, "
            "or PRIVATE_KERNELS has no entry for %r" % (_c3.__name__, key)
        )

    # Avoid wrapping the same adapter twice.
    if type(current) is adapter_cls:
        _INSTALL_DONE = True
        _audit(
            "install_skip",
            "reason=already_bound adapter=%s" % type(current).__name__,
        )
        return current

    # Verify the wrapper type, origin, and payload argument.
    type_name = type(current).__name__
    origin = getattr(type(current), "__module__", "") or ""
    if type_name != "LibEntry" or origin != "flaggems_vllm.utils.libentry":
        _fail(
            "%s.%s has type %s@%r; expected "
            "LibEntry@flaggems_vllm.utils.libentry. "
            "Refusing to overwrite an unexpected wrapper"
            % (_TARGET_MODULE, _TARGET_ATTR, type_name, origin)
        )
    names = list(getattr(current, "arg_names", ()) or ())
    if "src_logprobs_ptr" not in names:
        _fail(
            "%s.%s is missing src_logprobs_ptr in arg_names; "
            "unexpected signature, refusing to overwrite"
            % (_TARGET_MODULE, _TARGET_ATTR)
        )

    # Wrap the original kernel and bind the adapter.
    adapter = factory(current)
    setattr(target_mod, _TARGET_ATTR, adapter)
    _INSTALL_DONE = True
    _audit(
        "install_ok",
        "adapter=%s adapter_module=%s factory=%s original=%s@%s c3_file=%s"
        % (
            type(adapter).__name__,
            _c3.__name__,
            getattr(factory, "__name__", repr(factory)),
            type_name,
            origin,
            getattr(_c3, "__file__", "<unknown>"),
        ),
    )
    return adapter