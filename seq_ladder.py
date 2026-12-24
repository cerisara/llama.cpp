"""Compatibility import for the transformer ladder (black-box Option 2)."""
from blackbox.ladder_model import (  # noqa: F401
    LadderConfig, LadderStateNumpy, LadderStateTorch, LadderModel,
    LadderModelConfig, SeqLadder, TransformerLadder,
    TransformerLadderNumpy, TransformerLadderTorch, ladder_state,
    load_ladder, make_ladder, save_ladder)

SeqLadderState = ladder_state
