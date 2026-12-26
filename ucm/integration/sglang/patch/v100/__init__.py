# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Keep v1's native dynamic factory and select UCM's implementation before capture."""

from functools import wraps

_DIRECT_MODULE = "ucm.integration.sglang.ucm_direct_linker"
_LAYERWISE_MODULE = "ucm.integration.sglang.ucm_layerwise_linker"


def _select_linker():
    from sglang.srt.mem_cache.unified_cache.linker_factory import (
        get_startup_linker_config,
    )
    from sglang.srt.runtime_context import get_context, get_memory

    memory = get_memory()
    if (
        not memory.enable_unified_cache_external_linker
        or memory.unified_cache_external_linker_backend != "dynamic"
    ):
        return False
    config = get_startup_linker_config()
    if (
        not config
        or config.get("linker_module_path") not in (_DIRECT_MODULE, _LAYERWISE_MODULE)
        or config.get("linker") not in ("UcmDirectLinker", "UcmLayerWiseLinker")
    ):
        return False
    from ucm.integration.sglang.ucm_connector import _load_extra_config_from_yaml

    document = _load_extra_config_from_yaml(
        config["linker_extra_config"]["UCM_CONFIG_FILE"]
    )
    enabled = document.get("use_layerwise", False)
    if not isinstance(enabled, bool):
        raise TypeError("use_layerwise must be a YAML boolean")
    # Legacy scripts can already name UcmLayerWiseLinker in the 0.5.x module.
    # Resolve both fields together so the v1 factory imports the right class.
    module, target = (
        (_LAYERWISE_MODULE, "UcmLayerWiseLinker")
        if enabled
        else (_DIRECT_MODULE, "UcmDirectLinker")
    )
    if (config["linker_module_path"], config["linker"]) != (module, target):
        config["linker_module_path"] = module
        config["linker"] = target
        get_context().override(
            "ucm.layerwise", unified_cache_external_linker_config=config
        )
    return enabled


def apply():
    from sglang.srt.managers.scheduler import Scheduler

    original = Scheduler.init_model_worker
    if getattr(original, "_ucm_layerwise", False):
        return

    @wraps(original)
    def init_model_worker(self):
        enabled = _select_linker()
        if enabled:
            from .layerwise_put_patch import install_layerwise_hooks
            from .unified_cache_linker_patch import install_protocol, wrap_execution

            install_protocol()
            install_layerwise_hooks(self.model_config.hf_config)
        result = original(self)
        if enabled:
            wrap_execution(self)
        return result

    init_model_worker._ucm_layerwise = True
    Scheduler.init_model_worker = init_model_worker
