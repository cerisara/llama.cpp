"""Black-box (Option 2) transformer-ladder implementation."""
import importlib

_LAZY = {
    "InlineServer": "server", "CaptureServer": "server",
    "ServerManager": "server",
    "LadderRunner": "generate", "DecodeConfig": "generate",
    "decode_prompt_rewrite": "generate", "generate": "generate",
    "train_ladder": "train", "evaluate_ladder": "train",
    "load_rollouts": "train",
    "run_unit_tests": "gate", "check_zero_bias_server": "gate",
    "benchmark_decode": "bench", "summarize_telemetry": "bench",
}


def __getattr__(name):
    if name in _LAZY:
        mod = importlib.import_module("." + _LAZY[name], __name__)
        return getattr(mod, name)
    raise AttributeError(name)


from .ladder_model import (LadderConfig, TransformerLadder,
                           TransformerLadderNumpy, TransformerLadderTorch,
                           LadderStateNumpy, LadderStateTorch,
                           load_ladder, save_ladder, make_ladder, HAS_TORCH,
                           ladder_state, SeqLadder,
                           LadderModel, LadderModelConfig)
from .static_weights import (StaticWeights, extract_static_weights,
                             load_static_weights)
from .capture_log import (CaptureLog, CaptureBatch, mark, read_chunks,
                          read_triples, read_since, read_rollout,
                          read_rollout_full, append_triple_file,
                          CaptureAlignmentError)

__all__ = [
    "LadderConfig", "TransformerLadder", "TransformerLadderNumpy",
    "TransformerLadderTorch", "LadderStateNumpy", "LadderStateTorch",
    "load_ladder", "save_ladder", "make_ladder", "HAS_TORCH",
    "ladder_state", "SeqLadder", "LadderModel", "LadderModelConfig",
    "StaticWeights", "extract_static_weights", "load_static_weights",
    "CaptureLog", "CaptureBatch", "mark", "read_chunks", "read_triples",
    "read_since", "read_rollout", "read_rollout_full", "append_triple_file",
    "CaptureAlignmentError", "InlineServer", "CaptureServer", "ServerManager",
    "LadderRunner", "DecodeConfig", "decode_prompt_rewrite", "generate",
    "train_ladder", "evaluate_ladder", "load_rollouts", "run_unit_tests",
    "check_zero_bias_server", "benchmark_decode", "summarize_telemetry",
]
