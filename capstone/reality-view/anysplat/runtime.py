"""Pinned official runtime, isolated dependencies, strict full pretrained loading."""
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

UPSTREAM = Path('C:/Users/doggi/.codex/data/AnySplat-official-20261206')
WEIGHTS = Path('C:/Users/doggi/.codex/data/anysplat-weights-20261206')
DEPS = Path('C:/Users/doggi/.codex/data/anysplat-deps-20261206')
COMMIT = '5f5e208a7dd57d52e43ea0d553a95eab526e8775'
SHA = '1c4de2ba5a29c540b899af901bf02107395b5f0617655d347e262f814b4c0c7c'
sys.path[:0] = [str(DEPS), str(UPSTREAM)]
import torch
from safetensors.torch import load_file
from src.model.model.anysplat import AnySplat
from src.model.encoder.anysplat import EncoderAnySplatCfg
from src.model.decoder.decoder_splatting_cuda import DecoderSplattingCUDACfg
from src.model.encoder.vggt.models.vggt import VGGT


def load_base():
    actual = subprocess.check_output(['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != COMMIT or subprocess.check_output(['git', '-C', str(UPSTREAM), 'diff', '--name-only'], text=True).strip():
        raise ValueError('Official implementation changed')
    with (WEIGHTS / 'model.safetensors').open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != SHA:
            raise ValueError('Official checkpoint changed')
    cfg = json.loads((WEIGHTS / 'config.json').read_text())
    # The complete AnySplat state replaces every retained VGGT weight below.
    with patch.object(VGGT, 'from_pretrained', side_effect=lambda *a, **k: VGGT()):
        model = AnySplat(EncoderAnySplatCfg(**cfg['encoder_cfg']), DecoderSplattingCUDACfg(**cfg['decoder_cfg']))
    state = load_file(str(WEIGHTS / 'model.safetensors'), device='cpu')
    model.load_state_dict(state, strict=True)
    assert all(torch.equal(v.cpu(), state[k].to(v.dtype)) for k, v in model.state_dict().items())
    del state
    gc.collect()
    return model.eval().requires_grad_(False)
