"""Resolve an offline HF text config and one SRT server snapshot."""

import json
from dataclasses import asdict
from math import lcm

from .cache import POLICIES, CacheLayout
from .srt import get_mamba_tracking_slots, mamba_path_state_cap_of
from .trace import BLOCK


def _positive(data, name):
    value = data.get(name)
    if type(value) is not int or value < 1:
        raise ValueError(f"Expected positive {name}")
    return value


def _width(dtype):
    widths = {"bfloat16": 2, "float16": 2, "float32": 4}
    if dtype not in widths:
        raise ValueError(f"Unsupported cache dtype {dtype}")
    return widths[dtype]


def _layers(text):
    n = _positive(text, "num_hidden_layers")
    kinds = text.get("layer_types")
    kda = (text.get("linear_attn_config") or {}).get("kda_layers")
    if kinds is not None:
        if len(kinds) != n or set(kinds) - {
            "linear_attention",
            "full_attention",
            "deepseek_sparse_attention",
        }:
            raise ValueError("Unsupported layer_types")
        ids = [i for i, kind in enumerate(kinds) if kind == "linear_attention"]
        if kda is not None and sorted(kda) != ids:
            raise ValueError("Conflicting KDA layer indices")
    elif kda is not None:
        if len(set(kda)) != len(kda) or not set(kda) <= set(range(n)):
            raise ValueError("Invalid KDA layer indices")
        ids = kda
    elif (
        "full_attention_interval" in text or text.get("model_type") == "glm5_next_text"
    ):
        interval = text.get("full_attention_interval", 4)
        if type(interval) is not int or interval < 1:
            raise ValueError("Invalid full_attention_interval")
        ids = [i for i in range(n) if (i + 1) % interval]
    else:
        raise ValueError("Missing layer_types or attention interval")
    if not 0 < len(ids) < n:
        raise ValueError("Expected a hybrid attention model")
    return n - len(ids), len(ids)


def _sizes(text, cfg, full, linear, tp):
    dtype = cfg.get("kv_cache_dtype", "auto")
    if dtype == "auto":
        dtype = text.get("dtype") or text.get("torch_dtype")
    width = _width(dtype)
    if "kv_lora_rank" in text:
        # The separate DSA pool is bounded by tokens. Index buffers live outside it.
        rope = text.get("qk_rope_head_dim")
        if type(rope) is not int or rope < 0:
            raise ValueError("Expected nonnegative qk_rope_head_dim")
        kv = _positive(text, "kv_lora_rank") + rope
        kda = text.get("linear_attn_config") or {}
        hk = hv = kda.get("num_heads", text.get("linear_num_heads"))
        dk = dv = kda.get("head_dim", text.get("linear_head_dim"))
        kernel = kda.get("short_conv_kernel_size", text.get("linear_conv_kernel_dim"))
        kind = "kda"
    else:
        heads = _positive(text, "num_key_value_heads")
        if max(heads, tp) % min(heads, tp):
            raise ValueError("Invalid KV sharding")
        kv = 2 * max(1, heads // tp) * _positive(text, "head_dim")
        hk, hv = text.get("linear_num_key_heads"), text.get("linear_num_value_heads")
        dk, dv = text.get("linear_key_head_dim"), text.get("linear_value_head_dim")
        kernel = text.get("linear_conv_kernel_dim")
        kind = "gdn"
    if (
        any(type(x) is not int or x < 1 for x in (hk, hv, dk, dv, kernel))
        or hk % tp
        or hv % tp
    ):
        raise ValueError("Invalid linear attention geometry or TP sharding")
    temporal = (
        hv
        * dk
        * dv
        * _width(cfg.get("mamba_ssm_dtype") or text.get("mamba_ssm_dtype") or "float32")
    )
    conv = (
        (2 * hk * dk + hv * dv)
        * (kernel - 1)
        * _width(cfg.get("mamba_conv_dtype") or "bfloat16")
    )
    return kind, full * kv * width, linear * (temporal + conv) // tp


def _validate(cfg):
    if cfg.get("retraction_policy", "length") != "length":
        raise ValueError("Expected length-based retraction")
    for name in (
        "disable_radix_cache",
        "enable_hierarchical_cache",
        "enable_dp_attention",
        "enable_int8_mamba_checkpoint",
        "enable_session_radix_cache",
        "enable_mixed_chunk",
        "speculative_algorithm",
        "enable_lmcache",
        "schedule_low_priority_values_first",
    ):
        if cfg.get(name):
            raise ValueError(f"Unsupported {name}")
    if cfg.get("disaggregation_mode") not in (None, "null") or any(
        cfg.get(k, 1) != 1 for k in ("pp_size", "dp_size", "attn_cp_size")
    ):
        raise ValueError("Expected one non-disaggregated TP worker group")
    if cfg.get("enable_priority_scheduling") and not cfg.get(
        "disable_priority_preemption"
    ):
        raise ValueError("Priority preemption is unsupported")
    if _positive(cfg, "max_running_requests") > 2 or cfg.get(
        "schedule_policy", "fcfs"
    ) not in ("fcfs", "lpm"):
        raise ValueError("Expected one or two slots and FCFS or LPM")
    if type(cfg.get("enable_unified_memory")) is not bool:
        raise ValueError("Missing resolved enable_unified_memory")
    for key in (
        "disable_overlap_schedule",
        "enable_priority_scheduling",
        "protect_stateless_fork",
    ):
        if type(cfg.get(key, False)) is not bool:
            raise ValueError(f"Expected boolean {key}")
    cap = cfg.get("mamba_max_states_per_path")
    if cap is not None and type(cap) is not int:
        raise ValueError("Invalid mamba_max_states_per_path")


def _policy(cfg):
    name = cfg.get("radix_eviction_policy", "lru")
    options = cfg.get("radix_eviction_policy_config") or {}
    if isinstance(options, str):
        options = json.loads(options)
    keys = {
        "tlru": {"threshold", "next_prompt_estimate"},
        "slru": {"protected_threshold"},
    }
    if (
        name not in POLICIES
        or not isinstance(options, dict)
        or options.keys() - keys.get(name, set())
    ):
        raise ValueError("Unsupported radix eviction policy or parameters")
    if any(type(x) is not int or x < 0 for x in options.values()):
        raise ValueError("Invalid eviction parameter")
    if name == "tlru" and options.get("threshold", 0) <= options.get(
        "next_prompt_estimate", 0
    ):
        raise ValueError("TLRU requires threshold > next_prompt_estimate")
    if name == "tlru":
        options = {"next_prompt_estimate": 0, **options}
    return name, options


def resolve(hf_config, server_info, profile=None):
    """Use public metadata only. Never load model code, weights or request results."""
    text = hf_config.get("text_config", hf_config)
    cfg = server_info.get("config", server_info.get("server_args", server_info))
    if not isinstance(text, dict) or not isinstance(cfg, dict):
        raise ValueError("Expected text config and SRT arguments")
    if "mamba_ssm_dtype" not in text and "mamba_ssm_dtype" in hf_config:
        text = dict(text, mamba_ssm_dtype=hf_config["mamba_ssm_dtype"])
    _validate(cfg)
    tp = _positive(cfg, "tp_size")
    full, linear = _layers(text)
    kind, kv, state = _sizes(text, cfg, full, linear, tp)
    page = _positive(cfg, "page_size")
    chunk = hf_config.get("mamba_chunk_size", text.get("mamba_chunk_size", BLOCK))
    if type(chunk) is not int or chunk < 1 or max(chunk, page) % min(chunk, page):
        raise ValueError("Incompatible Mamba chunk and KV page")
    grid = max(chunk, page)
    interval = cfg.get("mamba_track_interval", 256)
    if type(interval) is not int or interval < 1 or interval % page:
        raise ValueError("Invalid mamba_track_interval")
    overlap = not cfg.get("disable_overlap_schedule", False)
    strategy = cfg.get("mamba_radix_cache_strategy", "auto")
    if strategy == "auto":
        if kind == "kda" and overlap and text.get("model_type") == "glm5_next_text":
            strategy = "extra_buffer_lazy"
        elif overlap or page > 1:
            strategy = "extra_buffer"
    if strategy not in ("extra_buffer", "extra_buffer_lazy"):
        raise ValueError("Expected resolved extra-buffer tracking")
    tracking = get_mamba_tracking_slots(
        extra_buffer=True, overlap=overlap, lazy=strategy == "extra_buffer_lazy"
    )
    unified = cfg["enable_unified_memory"]
    if unified and kind == "kda":
        raise ValueError("Unified DSA index storage is unsupported")
    sink = max(page * kv, state) if unified else 0
    capacity = cfg.get("unified_memory_pool_bytes") if unified else None
    if capacity is None:
        key = (
            "max_total_tokens"
            if unified or not cfg.get("max_total_num_tokens")
            else "max_total_num_tokens"
        )
        tokens = _positive(cfg, key)
        if tokens % page:
            raise ValueError("Unaligned KV token limit")
        capacity = tokens * kv + sink
        if unified:
            capacity += _positive(cfg, "max_mamba_cache_size") * state
    if type(capacity) is not int or capacity <= sink:
        raise ValueError("Invalid cache pool size")
    name, options = _policy(cfg)
    layout = CacheLayout(
        kv_bytes=kv,
        state_bytes=state,
        sink_bytes=sink,
        page_size=page,
        checkpoint_grid=grid,
        track=lcm(grid, interval),
        tracking_slots=tracking,
        lazy_tracking=strategy == "extra_buffer_lazy",
        chunked_prefill_size=_positive(cfg, "chunked_prefill_size"),
        max_mamba_cache_size=None
        if unified
        else _positive(cfg, "max_mamba_cache_size"),
        hybrid_cache_checkpoints_level=_positive(cfg, "hybrid_cache_checkpoints_level"),
        mamba_max_states_per_path=cfg.get("mamba_max_states_per_path"),
        protect_stateless_fork=cfg.get("protect_stateless_fork", False),
        **options,
    )
    if (
        mamba_path_state_cap_of(layout) >= 0
        and "protect_stateless_fork" not in cfg
        and cfg.get("version", server_info.get("version")) != "1.0.1"
    ):
        raise ValueError("Specify protect_stateless_fork for this SRT revision")
    runtime = dict(
        overlap=overlap,
        per_req_token_overhead=page,
        context_length=_positive(cfg, "context_length"),
        enable_priority_scheduling=cfg.get("enable_priority_scheduling", False),
    )
    calibration = {
        k: v
        for k, v in (profile or {}).items()
        if k
        in (
            "decode",
            "chunk",
            "alpha",
            "decode_scale",
            "extend_scale",
            "lengths",
            "short_roots",
            "ingress",
            "cadence",
            "max_new_tokens",
            "project_decode",
            "initial_phase",
            "length_bucket",
        )
    }
    return dict(
        attention=kind,
        full_layers=full,
        linear_layers=linear,
        tp_size=tp,
        capacity=capacity,
        pool="unified" if unified else "split",
        layout=asdict(layout),
        policies=[name],
        slots=cfg["max_running_requests"],
        schedule_policy=cfg.get("schedule_policy", "fcfs"),
        profile={**calibration, **runtime},
    )
