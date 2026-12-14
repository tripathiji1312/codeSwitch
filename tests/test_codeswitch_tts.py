"""Comprehensive Unit & Regression Tests for CodeSwitch-TTS."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from codeswitch_tts.config import CodeSwitchTTSConfig
from codeswitch_tts.frontend.normalizer import TanglishNormalizer
from codeswitch_tts.models.draft_transformer import DraftTransformer, DraftOutput
from codeswitch_tts.models.residual_decoder import ResidualDecoder, ResidualOutput
from codeswitch_tts.engine.speculative_engine import SpeculativeEngine
from codeswitch_tts.engine.streaming_pipeline import ChunkedStreamingPipeline
from codeswitch_tts.utils.audio import (
    AudioProcessor, DACWrapper, crossfade_chunks, apply_highpass_filter, save_wav
)


def test_normalizer_native_tamil():
    norm = TanglishNormalizer()
    res = norm.normalize("உங்கள் பயணம் வெற்றிகரமாக முடிந்தது.")
    assert "உங்கள் பயணம்" in res.normalized_text
    assert res.detected_language == "ta"


def test_normalizer_tanglish_loanwords_preservation():
    norm = TanglishNormalizer()
    res = norm.normalize("Unga cab ippo pickup location-ku vandhuchu.")
    # English transit loanwords must be preserved
    assert "cab" in res.normalized_text
    assert "pickup" in res.normalized_text
    assert "location-க்கு" in res.normalized_text
    # Tanglish words must be transliterated
    assert "உங்க" in res.normalized_text
    assert "இப்போ" in res.normalized_text
    assert "வந்துச்சு" in res.normalized_text
    assert res.detected_language == "code-mixed"


def test_normalizer_transit_entities():
    norm = TanglishNormalizer()
    res = norm.normalize("Driver-ku OTP 5291 sollunga, total fare Rs. 245.")
    # OTP digits spelled out
    assert "OTP five two nine one" in res.normalized_text
    # Fare expanded
    assert "two hundred forty-five rupees" in res.normalized_text
    # English stem + Tamil suffix
    assert "Driver-க்கு" in res.normalized_text


def test_draft_transformer_forward():
    model = DraftTransformer()
    model.eval()
    draft_out = model.generate_chunk("Hello", num_frames=86)
    assert isinstance(draft_out, DraftOutput)
    assert draft_out.logits.shape == (1, 86, 1024)
    assert draft_out.probabilities.shape == (1, 86, 1024)
    assert draft_out.tokens.shape == (1, 86)
    # Probabilities must sum to 1.0 along vocabulary dimension
    probs_sum = draft_out.probabilities.sum(dim=-1)
    assert torch.allclose(probs_sum, torch.ones_like(probs_sum), atol=1e-4)


def test_generate_chunk_argmax_is_deterministic():
    model = DraftTransformer()
    model.eval()
    out_a = model.generate_chunk("Hello", num_frames=8, sample=False)
    out_b = model.generate_chunk("Hello", num_frames=8, sample=False)
    assert torch.equal(out_a.tokens, out_b.tokens)
    assert torch.equal(out_a.tokens, out_a.probabilities.argmax(dim=-1))


def test_draft_forward_uses_per_sample_frame_lengths():
    """Short samples must not be stretched over a longer batch-mate's frames."""
    from codeswitch_tts import DraftModelConfig

    config = DraftModelConfig(d_model=16, n_heads=2, num_layers=1, d_ff=32)
    model = DraftTransformer(config).eval()
    input_ids, mask = model.tokenizer.batch_encode(["Hello", "Hello there"])
    with torch.no_grad():
        batched = model(
            input_ids=input_ids,
            attention_mask=mask,
            frame_lengths=torch.tensor([4, 7]),
            sample=False,
        )
        one = model(
            input_ids=input_ids[:1],
            attention_mask=mask[:1],
            num_frames=4,
            sample=False,
        )
    assert batched.logits.shape == (2, 7, 1024)
    assert batched.tokens.shape == (2, 7)
    # The first sample's four valid frames must match a dedicated four-frame
    # forward pass; only the padded tail may differ.
    assert torch.allclose(batched.logits[0, :4], one.logits[0], atol=1e-5)


def test_frame_decoder_forward_and_per_sample_masking():
    """The opt-in frame decoder must condition on text and mask padded frames."""
    from codeswitch_tts import DraftModelConfig

    config = DraftModelConfig(
        d_model=16, n_heads=2, num_layers=1, d_ff=32,
        frame_decoder_layers=1, max_frames=32,
    )
    model = DraftTransformer(config).eval()
    input_ids, mask = model.tokenizer.batch_encode(["Hello", "Hello there"])
    with torch.no_grad():
        batched = model(
            input_ids=input_ids,
            attention_mask=mask,
            frame_lengths=torch.tensor([4, 7]),
            sample=False,
        )
        one = model(
            input_ids=input_ids[:1],
            attention_mask=mask[:1],
            num_frames=4,
            sample=False,
        )
        again = model(
            input_ids=input_ids,
            attention_mask=mask,
            frame_lengths=torch.tensor([4, 7]),
            sample=False,
        )
    assert batched.logits.shape == (2, 7, 1024)
    assert batched.tokens.shape == (2, 7)
    assert torch.allclose(batched.logits[0, :4], one.logits[0], atol=1e-5)
    assert torch.equal(batched.tokens, again.tokens)
    assert torch.equal(batched.tokens, batched.probabilities.argmax(dim=-1))


def test_legacy_draft_checkpoint_has_no_frame_decoder_keys():
    """Default configs keep the old state dict so v2/v3/v4 checkpoints load."""
    from codeswitch_tts import DraftModelConfig

    config = DraftModelConfig(d_model=16, n_heads=2, num_layers=1, d_ff=32)
    model = DraftTransformer(config)
    assert config.frame_decoder_layers == 0
    assert model.frame_decoder is None
    assert not any(key.startswith("frame_decoder.") for key in model.state_dict())
    restored = DraftTransformer(config)
    restored.load_state_dict(model.state_dict())


def _oracle_draft(max_frames=16):
    """Small E2 draft: frame decoder plus previous-CB0 oracle conditioning."""
    from codeswitch_tts import DraftModelConfig

    config = DraftModelConfig(
        d_model=16, n_heads=2, num_layers=1, d_ff=32,
        frame_decoder_layers=1, max_frames=max_frames,
        prev_cb0_conditioning=True,
    )
    return DraftTransformer(config).eval()


def test_prev_cb0_oracle_conditions_logits_and_is_required():
    """The oracle context must change the output and be mandatory when enabled."""
    model = _oracle_draft()
    input_ids, mask = model.tokenizer.batch_encode(["Hello"])
    null_id = model.config.codebook_size
    ctx = torch.full((1, 6), null_id, dtype=torch.long)
    ctx[0, 1:] = torch.tensor([7, 8, 9, 10, 11])

    with torch.no_grad():
        out = model(
            input_ids=input_ids, attention_mask=mask,
            frame_lengths=torch.tensor([6]), sample=False, prev_cb0=ctx,
        )
        other = model(
            input_ids=input_ids, attention_mask=mask,
            frame_lengths=torch.tensor([6]), sample=False,
            prev_cb0=torch.zeros_like(ctx),
        )

    assert out.logits.shape == (1, 6, 1024)
    assert not torch.allclose(out.logits, other.logits)

    with pytest.raises(ValueError, match="prev_cb0 is required"):
        model(
            input_ids=input_ids, attention_mask=mask,
            frame_lengths=torch.tensor([6]), sample=False,
        )
    with pytest.raises(ValueError, match="prev_cb0 shape"):
        model(
            input_ids=input_ids, attention_mask=mask,
            frame_lengths=torch.tensor([6]), sample=False,
            prev_cb0=ctx[:, :5],
        )
    bad = ctx.clone()
    bad[0, 0] = null_id + 1
    with pytest.raises(ValueError, match="prev_cb0 ids"):
        model(
            input_ids=input_ids, attention_mask=mask,
            frame_lengths=torch.tensor([6]), sample=False, prev_cb0=bad,
        )


def test_prev_cb0_oracle_does_not_leak_the_next_frame_target():
    """Causal self-attention must hide frame t+1, whose input is label t."""
    model = _oracle_draft()
    input_ids, mask = model.tokenizer.batch_encode(["Hello"])
    null_id = model.config.codebook_size
    ctx = torch.full((1, 6), null_id, dtype=torch.long)
    ctx[0, 1:] = torch.tensor([7, 8, 9, 10, 11])

    with torch.no_grad():
        base = model(
            input_ids=input_ids, attention_mask=mask,
            frame_lengths=torch.tensor([6]), sample=False, prev_cb0=ctx,
        ).logits
        changed = ctx.clone()
        changed[0, 2] = 999  # frame 2's input is target[1], the label for frame 1
        other = model(
            input_ids=input_ids, attention_mask=mask,
            frame_lengths=torch.tensor([6]), sample=False, prev_cb0=changed,
        ).logits

    assert torch.allclose(base[0, :2], other[0, :2], atol=1e-6)
    assert not torch.allclose(base[0, 2:], other[0, 2:])


def test_draft_prev_cb0_oracle_cli_flag():
    import train_draft_distill as T

    args = T.build_arg_parser().parse_args(["--draft-prev-cb0-oracle"])
    assert args.draft_prev_cb0_oracle is True


def test_load_draft_checkpoint_rejects_e2_oracle_draft(tmp_path):
    """An oracle draft needs previous-CB0 tokens, so residual-only must refuse it."""
    from codeswitch_tts import DraftModelConfig
    from train_draft_distill import load_draft_checkpoint, save_checkpoint

    config = DraftModelConfig(
        d_model=16, n_heads=2, num_layers=1, d_ff=32,
        frame_decoder_layers=1, max_frames=32,
        prev_cb0_conditioning=True,
    )
    model = DraftTransformer(config)
    save_checkpoint(tmp_path / "draft_cb0.pt", model, config, {"test": True})
    with pytest.raises(ValueError, match="E2 oracle draft"):
        load_draft_checkpoint(str(tmp_path), torch.device("cpu"))


def test_draft_trainer_oracle_prev_cb0_shifts_targets_and_masks_padding():
    """Frame t must see the real CB0 at t-1, never the target at t."""
    from codeswitch_tts.data.shards import SpeechShard
    from train_draft_distill import DraftTrainer

    def shard(index, frames):
        text = "abcd"[:frames]
        codes = (np.arange(9 * frames).reshape(9, frames) % 1024).astype(np.int64)
        return SpeechShard(
            index=index, raw_text=text, norm_text=text, n_chars=len(text),
            frames=frames, codes=codes, audio_sec=frames / 50.0,
            target_source="test", gen_ms=0.0,
        )

    model = _oracle_draft()
    trainer = DraftTrainer(model, torch.device("cpu"), batch_size=2)
    short, long = shard(0, 3), shard(1, 5)
    collated = trainer._collate([short, long])
    prev_cb0 = collated[-1]
    null_id = model.config.codebook_size

    assert prev_cb0.shape == (2, 5)
    assert int(prev_cb0[0, 0]) == null_id
    assert torch.equal(prev_cb0[0, 1:3], torch.from_numpy(short.codes[0, :2]))
    assert (prev_cb0[0, 3:] == null_id).all()
    assert int(prev_cb0[1, 0]) == null_id
    assert torch.equal(prev_cb0[1, 1:5], torch.from_numpy(long.codes[0, :4]))



def test_arg_parser_exposes_sample_mode():
    import run_full_evaluation as R

    assert R.build_arg_parser().parse_args([]).sample_mode == "sample"
    assert R.build_arg_parser().parse_args(["--sample-mode", "argmax"]).sample_mode == "argmax"


def test_residual_decoder_forward():
    decoder = ResidualDecoder()
    decoder.eval()
    cb0_tokens = torch.randint(0, 1024, (1, 86))
    res_out = decoder(cb0_tokens)
    assert isinstance(res_out, ResidualOutput)
    # 8 residual codebooks
    assert res_out.residual_codebooks.shape == (1, 8, 86)
    # 9 full codebooks (CB0 + CB1-8)
    assert res_out.full_codebooks.shape == (1, 9, 86)
    # Verify first codebook matches cb0_tokens
    assert torch.equal(res_out.full_codebooks[:, 0, :], cb0_tokens)


def test_draft_generate_sequence_chunks_past_max_frames():
    """30 s utterances exceed max_frames; chunking must keep them usable."""
    model = _duration_model(duration_conditioning=True, max_frames=32)
    short = model.generate_chunk(text="abc", num_frames=20, sample=False)
    same = model.generate_sequence(text="abc", num_frames=20, sample=False)
    assert torch.equal(short.tokens, same.tokens)

    long = model.generate_sequence(text="abc", num_frames=70, sample=False)
    assert long.tokens.shape == (1, 70)
    assert long.probabilities.shape == (1, 70, 1024)
    assert long.frame_features.shape == (1, 70, 16)


def test_diagnose_residual_tokens_passes_text_and_confidence():
    """The gate must feed the same conditioning the trainer used."""
    import diagnose_audio_bug as D
    from codeswitch_tts.config import ResidualModelConfig

    model = ResidualDecoder(ResidualModelConfig(
        d_model=32, num_layers=2, text_conditioning=True,
        confidence_conditioning=True, text_d_model=16, confidence_bins=8,
    )).eval()
    cb0 = np.random.RandomState(0).randint(0, 1024, size=12).astype(np.int64)
    feats = np.random.RandomState(1).randn(12, 16).astype(np.float32)
    conf = np.random.RandomState(2).rand(12).astype(np.float32)
    full, residual = D.residual_tokens(
        model, cb0, False, torch.device("cpu"),
        text_features=feats, confidence=conf,
    )
    assert full.shape == (9, 12)
    assert residual.shape == (8, 12)
    with pytest.raises(ValueError, match="text_features"):
        D.residual_tokens(model, cb0, False, torch.device("cpu"))


def test_gate_decomposition_uses_conditional_c_and_w(monkeypatch):
    """rd_a = p*c + (1-p)*w must hold with c/w conditioned on draft-CB0 correctness."""
    from types import SimpleNamespace

    import diagnose_gate_ceiling as D
    from codeswitch_tts.config import ResidualModelConfig

    frames = 200  # deliberately not divisible by 86: the trailing window overlaps
    rng = np.random.RandomState(0)
    codes = np.stack(
        [np.arange(frames) % 2]
        + [rng.randint(0, 1024, size=frames) for _ in range(8)]
    ).astype(np.int16)
    shard = SimpleNamespace(
        index=0, norm_text="test", frames=frames, codes=codes,
    )

    def fake_draft_pass(draft, text, n, device, sample, seed=42):
        tokens = np.zeros(n, dtype=np.int64)
        probs = np.full((n, 1024), 1.0 / 1024.0, dtype=np.float32)
        probs[np.arange(n), 0] = 1.0
        return tokens, probs, np.zeros((n, 32), dtype=np.float32)

    monkeypatch.setattr(D, "_draft_pass", fake_draft_pass)
    residual = ResidualDecoder(ResidualModelConfig(
        d_model=32, num_layers=2, text_conditioning=True, text_d_model=32,
        confidence_conditioning=True, confidence_bins=8,
    )).eval()

    gate = D.gate_decomposition(None, residual, [shard], torch.device("cpu"))
    # 200 frames -> windows [0:86], [86:172], [114:200]; 258 window frames.
    assert gate["p"] == pytest.approx(50.0)
    assert gate["correct_frames"] == 129
    assert gate["wrong_frames"] == 129
    assert gate["rd_a_from_terms"] == pytest.approx(gate["rd_a_overall"], abs=1e-9)
    assert gate["decomposition_error"] < 1e-9
    assert gate["rd_a_gate_style"] == pytest.approx(gate["rd_a_overall"], abs=1e-9)
    assert gate["gate_style_identity_error"] < 1e-9


def test_cb0_prev_context_is_causal_and_ablation_keys_present():
    """The E1 ablation must not condition on the current CB0 (self-leak)."""
    from types import SimpleNamespace

    import diagnose_gate_ceiling as D

    codes = np.array([[10, 20, 30, 40, 50]], dtype=np.int64)
    data = {
        "codes": codes,
        "char": np.zeros(5, dtype=np.int64),
        "prev_char": np.zeros(5, dtype=np.int64),
        "next_char": np.zeros(5, dtype=np.int64),
        "pos_bin": np.zeros(5, dtype=np.int64),
    }
    prev, pad = D._contexts(data, "cb0_prev")
    assert pad.tolist() == [0, 0, 0, 0, 0]
    # Frame 0 pads with its own value; every later frame uses the true previous
    # CB0, never the current target.
    assert prev.tolist() == [10, 10, 20, 30, 40]

    class _Shard:
        has_durations = True

        def __init__(self, text, codes):
            self.norm_text = text
            self.char_durations = np.ones(len(text), dtype=np.int64)
            self.frames = len(text)
            self.codes = codes

    shards = []
    for _ in range(20):
        text = "ababab" * 4
        t = len(text)
        frame_codes = np.stack(
            [(np.arange(t) % 2) * 10 + cb for cb in range(9)]
        ).astype(np.int64)
        shards.append(_Shard(text, frame_codes))

    report = D.ngram_ceilings(shards, seed=42)
    for key in ("cb0_text", "cb0_only", "cb0_text_cb0", "cb0_ar"):
        assert key in report
    assert report["cb0_text_cb0"] == report["cb0_ar"]


def test_residual_text_confidence_conditioning_and_null_cb0():
    """The w-term lever: a residual that can fall back to text when CB0 is wrong.

    Also exercises the learned null-CB0 embedding used by corruption/dropout
    training, and the legacy ablation (no text features -> zero text branch)
    without adding keys to the default checkpoint.
    """
    from codeswitch_tts.config import ResidualModelConfig

    config = ResidualModelConfig(
        d_model=32,
        num_layers=2,
        text_conditioning=True,
        confidence_conditioning=True,
        text_d_model=16,
        confidence_bins=8,
    )
    model = ResidualDecoder(config).eval()
    assert model.text_proj is not None
    assert model.confidence_embedding is not None
    assert model.fusion_gate is not None
    assert model.cb0_null_embedding is not None

    cb0 = torch.randint(0, 1024, (2, 12))
    text = torch.randn(2, 12, 16)
    conf = torch.rand(2, 12)
    with torch.inference_mode():
        out = model(cb0_tokens=cb0, text_features=text, cb0_confidence=conf)
        assert out.residual_codebooks.shape == (2, 8, 12)
        assert out.full_codebooks.shape == (2, 9, 12)

        # Unknown-CB0 path (corruption/dropout) must not index embedding -1.
        null = model(
            cb0_tokens=torch.full((2, 12), -1, dtype=torch.long),
            text_features=text,
            cb0_confidence=torch.zeros(2, 12),
        )
        assert null.residual_codebooks.shape == (2, 8, 12)

        # Explicit text ablation still runs (used to quantify the text branch).
        ablated = model(cb0_tokens=cb0, text_features=None, cb0_confidence=None)
        assert ablated.residual_codebooks.shape == (2, 8, 12)

    with pytest.raises(ValueError, match="text_features must be"):
        model(cb0_tokens=cb0, text_features=torch.randn(2, 11, 16))

    # Legacy checkpoints must remain byte-compatible: no new keys by default.
    legacy = ResidualDecoder(ResidualModelConfig(d_model=32, num_layers=2))
    assert legacy.text_proj is None
    assert legacy.confidence_embedding is None
    assert legacy.fusion_gate is None
    assert not any(
        key.startswith(("text_proj.", "confidence_embedding.", "fusion_gate."))
        for key in legacy.state_dict()
    )
    clone = ResidualDecoder(ResidualModelConfig(d_model=32, num_layers=2))
    clone.load_state_dict(legacy.state_dict())



def test_speculative_verification():
    engine = SpeculativeEngine()
    draft_tokens = torch.randint(0, 1024, (1, 16))
    draft_probs = torch.softmax(torch.randn(1, 16, 1024), dim=-1)
    
    verif_res = engine.verify_chunk(draft_tokens, draft_probs)
    assert verif_res.draft_tokens_evaluated > 0
    assert 0.0 <= verif_res.acceptance_rate <= 100.0
    assert verif_res.verified_tokens.dim() == 2


def test_audio_crossfade_and_filter():
    chunk1 = np.sin(np.linspace(0, 10, 1000)).astype(np.float32)
    chunk2 = np.cos(np.linspace(0, 10, 1000)).astype(np.float32)
    blended = crossfade_chunks(chunk1, chunk2, crossfade_samples=256)
    assert isinstance(blended, np.ndarray)
    assert len(blended) == len(chunk1) + len(chunk2) - 256

    filtered = apply_highpass_filter(blended, cutoff_hz=60.0, sample_rate=44100)
    assert len(filtered) == len(blended)


def test_dacwrapper_refuses_random_hf_local_weights(monkeypatch):
    """A missing pretrained DAC must fail, not silently install random weights."""
    from transformers import DacModel

    monkeypatch.setattr(
        DacModel, "from_pretrained",
        classmethod(lambda cls, *a, **k: (_ for _ in ()).throw(RuntimeError("offline"))),
    )
    try:  # make the test hermetic when descript-audio-codec is installed
        import dac

        monkeypatch.setattr(
            dac.utils, "download",
            lambda **k: (_ for _ in ()).throw(RuntimeError("offline")),
        )
    except ImportError:
        pass

    with pytest.raises(RuntimeError):
        DACWrapper()
    wrapper = DACWrapper(allow_fallback=True)
    assert wrapper.backend == "fallback_neural"
    assert wrapper.model is None
    assert "offline" in (wrapper.load_error or "")


def test_audioprocessor_passed_model_skips_loading():
    ap = AudioProcessor(dac_model=object())
    assert ap.dac.backend == "passed_model"


def test_end_to_end_streaming_pipeline(tmp_path, monkeypatch):
    # Local/CPU runs have no Indic Parler-TTS weights, so explicitly allow the
    # telemetry-only fallback (its audio is synthetic, not speech). Stub the DAC
    # loader so this test never downloads the 306 MB pretrained checkpoint.
    monkeypatch.setattr(
        DACWrapper, "_load_dac",
        lambda self: (setattr(self, "backend", "fallback_neural"),
                      setattr(self, "model", None)),
    )
    config = CodeSwitchTTSConfig()
    config.system.allow_untrained_fallback = True
    pipeline = ChunkedStreamingPipeline(config=config)
    benchmark_res = pipeline.synthesize("Test streaming audio.")
    assert benchmark_res.duration_sec > 0.0
    assert benchmark_res.ttfa_ms > 0.0
    assert len(benchmark_res.audio_waveform) > 0
    
    test_out = tmp_path / "test.wav"
    save_wav(test_out, benchmark_res.audio_waveform, sample_rate=benchmark_res.sample_rate)
    assert test_out.exists()


def test_assets_loading():
    """Verify voice profiles, gazetteers, and character vocabularies load from assets."""
    from codeswitch_tts import (
        load_voice_profiles,
        load_proper_nouns,
        load_character_vocab,
        TanglishNormalizer,
    )
    import os

    # 1. Voice profiles
    voices = load_voice_profiles()
    assert "ta_female_neutral" in voices
    assert "ta_male_neutral" in voices
    assert os.path.exists(voices["ta_female_neutral"].ref_audio_path)
    assert len(voices["ta_female_neutral"].ref_text) > 0

    # 2. Gazetteer proper nouns
    proper_nouns = load_proper_nouns()
    assert "chennai central" in proper_nouns or "omr" in proper_nouns
    assert "rapido" in proper_nouns

    # 3. Character vocab dictionary
    vocab = load_character_vocab()
    assert len(vocab) > 1000

    # 4. Normalizer integration
    norm = TanglishNormalizer()
    res = norm.normalize("Rapido pickup at OMR, OTP 4321.")
    assert "OTP four three two one" in res.normalized_text
    assert "OMR" in res.normalized_text or "omr" in res.normalized_text.lower()


def test_protobuf_runtime_version_fallback_api():
    """Protobuf gencode calls ``runtime_version.Domain.PUBLIC`` at import time.

    The fallback shim must therefore expose ``Domain`` as a class with PUBLIC,
    never as a function (that regressed into "'function' object has no
    attribute 'PUBLIC'" on Kaggle and broke the Parler-TTS import).
    """
    from codeswitch_tts._compat import install_protobuf_runtime_version_fallback

    install_protobuf_runtime_version_fallback()

    from google.protobuf import runtime_version

    assert hasattr(runtime_version, "Domain")
    assert runtime_version.Domain.PUBLIC is not None
    assert runtime_version.Domain.GOOGLE_INTERNAL is not None
    # Must be callable with the exact signature used by modern *_pb2.py gencode.
    assert (
        runtime_version.ValidateProtobufRuntimeVersion(
            runtime_version.Domain.PUBLIC, 5, 29, 5, "", "regression_pb2.py"
        )
        is None
    )



# ===========================================================================
# Duration-conditioned FrameDecoder
# ===========================================================================
def _duration_model(duration_conditioning=True, max_frames=64):
    from codeswitch_tts.config import DraftModelConfig

    config = DraftModelConfig(
        d_model=16,
        n_heads=2,
        num_layers=1,
        d_ff=32,
        frame_decoder_layers=1,
        max_frames=max_frames,
        duration_conditioning=duration_conditioning,
        duration_hidden=16,
    )
    return DraftTransformer(config).eval()


def test_normalize_token_durations_sums_exactly_and_masks_sentinels():
    from codeswitch_tts.models.draft_transformer import normalize_token_durations

    durations = torch.tensor([[99.0, 1.0, 1.0, 1.0, 99.0]])
    lengths = torch.tensor([10])
    valid = torch.tensor([[False, True, True, True, False]])
    out = normalize_token_durations(durations, lengths, valid)
    assert out.dtype == torch.long
    assert int(out.sum()) == 10
    assert out[0, 0].item() == 0
    assert out[0, -1].item() == 0
    assert (out[0, 1:4] > 0).all()


def test_duration_conditioning_forward_uses_ground_truth_layout():
    model = _duration_model()
    text = "abcd"
    input_ids, mask = model.tokenizer.batch_encode([text])
    durations = torch.zeros_like(input_ids, dtype=torch.float32)
    durations[0, 1:5] = 4.0  # 16 frames exactly
    with torch.no_grad():
        out = model(
            input_ids=input_ids,
            attention_mask=mask,
            frame_lengths=torch.tensor([16]),
            token_durations=durations,
            sample=False,
        )
    assert out.logits.shape == (1, 16, 1024)
    assert out.duration_logits is not None
    assert out.duration_logits.shape == input_ids.shape
    assert out.frame_durations is not None
    assert int(out.frame_durations.sum()) == 16
    assert out.frame_durations[0, 0].item() == 0
    assert out.frame_durations[0, -1].item() == 0


def test_duration_conditioning_predicts_layout_without_external_aligner():
    model = _duration_model()
    input_ids, mask = model.tokenizer.batch_encode(["நாளை வருகிறேன்"])
    with torch.no_grad():
        out = model(
            input_ids=input_ids,
            attention_mask=mask,
            frame_lengths=torch.tensor([23]),
            sample=False,
        )
    assert out.frame_durations is not None
    assert int(out.frame_durations.sum()) == 23
    assert out.frame_durations[0, 0].item() == 0
    assert out.frame_durations[0, -1].item() == 0


def test_inference_inverts_log1p_duration_target():
    """Use expm1, not softplus: softplus(log1p([1, 99])) gives [19, 81]."""
    model = _duration_model(max_frames=128)
    input_ids, mask = model.tokenizer.batch_encode(["ab"])
    assert input_ids.shape[1] >= 4
    logits = torch.zeros(input_ids.shape, dtype=torch.float32)
    logits[0, 1] = math.log1p(1.0)
    logits[0, 2] = math.log1p(99.0)
    model.duration_predictor.forward = lambda memory: logits
    with torch.no_grad():
        out = model(
            input_ids=input_ids,
            attention_mask=mask,
            frame_lengths=torch.tensor([100]),
            sample=False,
        )
    assert out.frame_durations is not None
    assert out.frame_durations[0, 1].item() == 1
    assert out.frame_durations[0, 2].item() == 99
    assert int(out.frame_durations.sum()) == 100


def test_duration_head_and_projection_receive_gradients():
    model = _duration_model()
    input_ids, mask = model.tokenizer.batch_encode(["abcd"])
    durations = torch.zeros_like(input_ids, dtype=torch.float32)
    durations[0, 1:5] = 4.0
    out = model(
        input_ids=input_ids,
        attention_mask=mask,
        frame_lengths=torch.tensor([16]),
        token_durations=durations,
        sample=False,
    )
    assert out.duration_logits is not None
    duration_mask = (durations > 0) & mask
    duration_loss = torch.nn.functional.smooth_l1_loss(
        out.duration_logits[duration_mask],
        torch.log1p(durations[duration_mask]),
    )
    loss = duration_loss + out.logits.float().pow(2).mean()
    loss.backward()
    head_grad = model.duration_predictor.net[0].weight.grad
    proj_grad = model.frame_decoder.duration_proj[0].weight.grad
    assert head_grad is not None and head_grad.abs().sum().item() > 0.0
    assert proj_grad is not None and proj_grad.abs().sum().item() > 0.0


def test_duration_conditioning_requires_frame_decoder():
    from codeswitch_tts.config import DraftModelConfig

    config = DraftModelConfig(
        d_model=16,
        n_heads=2,
        num_layers=1,
        d_ff=32,
        duration_conditioning=True,
    )
    with pytest.raises(ValueError, match="duration_conditioning"):
        DraftTransformer(config)


def test_legacy_checkpoint_has_no_duration_head_keys():
    from codeswitch_tts.config import DraftModelConfig

    config = DraftModelConfig(d_model=16, n_heads=2, num_layers=1, d_ff=32)
    model = DraftTransformer(config)
    assert model.duration_predictor is None
    assert not any(key.startswith("duration_predictor") for key in model.state_dict())
    assert not any(key.startswith("frame_decoder.duration_proj") for key in model.state_dict())
