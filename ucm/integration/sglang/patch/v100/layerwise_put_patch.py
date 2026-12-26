# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Notify the active linker at cache write boundaries, including BCG replay."""

from contextvars import ContextVar
from functools import wraps

import torch
from sglang.srt.model_executor.runner_utils.shared_read_event import make_external_event
from sglang.srt.runtime_context import get_stream

_active_linker = ContextVar("ucm_active_linker", default=None)


def _notify(layer_id):
    linker = _active_linker.get()
    if linker is not None and layer_id not in linker.packed_layers:
        linker.save_layer(layer_id)


def _patch_mla(cls):
    original = cls.store_mla

    @wraps(original)
    def store_mla(self, layer, *args, **kwargs):
        result = original(self, layer, *args, **kwargs)
        if not torch.compiler.is_compiling():
            _notify(layer.layer_id)
        return result

    cls.store_mla = store_mla


def _patch_deepseek(cls):
    original = cls.forward

    @wraps(original)
    def forward(self, q, k, v, layer, forward_batch, *args, **kwargs):
        save = args[1] if len(args) > 1 else kwargs.get("save_kv_cache", True)
        early = not save and self.token_to_kv_pool.request_window is None
        if early:
            _notify(layer.layer_id)
        result = original(self, q, k, v, layer, forward_batch, *args, **kwargs)
        if not early:
            _notify(layer.layer_id)
        return result

    cls.forward = forward


def _segment_callback(layers, callback, stream):
    def replay():
        linker = _active_linker.get()
        if linker is not None:
            segment_ready = None
            for layer, event in layers:
                if (
                    layer in linker.packed_layers
                    or layer not in linker.active_plan.remaining_layers
                ):
                    continue
                if event is None:
                    if segment_ready is None:
                        segment_ready = torch.cuda.Event()
                        segment_ready.record()
                    linker.save_layer(layer, segment_ready)
                else:
                    # Enqueue this wait before the next replay can re-record event.
                    stream.wait_event(event)
                    ready = torch.cuda.Event()
                    ready.record(stream)
                    linker.save_layer(layer, ready)
        if callback is not None:
            return callback()

    return replay


def _patch_kda(cls, capture_cls, current_capture):
    original = cls.forward_extend
    exit_capture = capture_cls.__exit__

    @wraps(original)
    def forward_extend(self, layer, *args, **kwargs):
        result = original(self, layer, *args, **kwargs)
        if torch.compiler.is_compiling():
            return result
        capture = current_capture()
        if capture is None:
            _notify(layer.layer_id)
        elif (
            isinstance(capture, capture_cls)
            and capture._current_graph is not None
            and torch.cuda.is_current_stream_capturing()
        ):
            segment = len(capture.cuda_graph._segments)
            layers = vars(capture).setdefault("_ucm_layers", {}).setdefault(segment, [])
            event = make_external_event(torch.cuda)
            if event is not None:
                event.record()
            layers.append((layer.layer_id, event))
        return result

    @wraps(exit_capture)
    def finish(self, *args):
        result = exit_capture(self, *args)
        segments = vars(self).pop("_ucm_layers", {})
        if segments and args[0] is None:
            callbacks = self.cuda_graph._break_fns
            # The worker has selected its rank's device and capture has ended.
            # Share one notification stream across all captured batch sizes.
            stream = get_stream("ucm_layerwise_notify")
            for index, layers in segments.items():
                if index == len(callbacks):
                    callbacks.append(None)
                callbacks[index] = _segment_callback(layers, callbacks[index], stream)
        return result

    cls.forward_extend = forward_extend
    capture_cls.__exit__ = finish


def install_layerwise_hooks(config):
    from sglang.srt.configs.model_config import is_deepseek_v4

    if is_deepseek_v4(config):
        from sglang.srt.layers.attention.deepseek_v4_backend import (
            DeepseekV4AttnBackend,
        )

        _patch_deepseek(DeepseekV4AttnBackend)
        return
    from sglang.srt.mem_cache.kv.router import KVLayer

    _patch_mla(KVLayer)
    if "Glm5NextForConditionalGeneration" in config.architectures:
        from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
            BreakableCUDAGraphCapture,
            get_breakable_capture_recorder,
        )

        _patch_kda(
            KDAAttnBackend, BreakableCUDAGraphCapture, get_breakable_capture_recorder
        )
