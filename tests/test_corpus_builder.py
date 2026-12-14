"""Tests for the corpus builder and the shared Tamil->Latin transliterator.

Covers the pieces that decide the *training text distribution* and the
script-robust CER metric:
  * transliteration rules (consonants, vowel signs, virama, mixed tokens)
  * Latin-normalised CER scoring
  * entity injection / augmentation registers
  * register-balanced corpus assembly + eval-set disjointness
  * the writer's file format
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

import build_codeswitch_corpus as B
import codeswitch_benchmark_data as data
import run_full_evaluation as R
from codeswitch_tts.frontend.tamil_latin import latinize_text, transliterate_word


# ===========================================================================
# Transliteration
# ===========================================================================
def test_transliterate_inherent_vowel_and_signs():
    assert transliterate_word("கடை") == "katai"
    assert transliterate_word("வணக்கம்") == "vanakkam"
    assert transliterate_word("நன்றி") == "nanri"
    # virama kills the inherent vowel
    assert transliterate_word("சொல்") == "sol"


def test_transliterate_keeps_latin_digits_and_punctuation():
    assert transliterate_word("order") == "order"
    assert transliterate_word("OTP1234") == "OTP1234"
    assert transliterate_word("8402.") == "8402."
    assert transliterate_word("டாக்சி-ல") == "taaksi-la"


def test_latinize_text_mixed_script():
    text = "உங்க order நாளைக்கு வரும்."
    out = latinize_text(text)
    assert "order" in out
    assert "ungka" in out or "ungal" in out
    assert "ந" not in out
    # pure-Latin input is returned untouched (fast path)
    assert latinize_text("order ready") == "order ready"


def test_score_latin_removes_script_mismatch_penalty():
    ref = "ஆர்டர் தயார்"
    # a "perfect" transcription written in Latin script
    latin_hyp = latinize_text(ref)
    scripted_cer, _ = R.ASREvaluator.score(ref, latin_hyp)
    latin_cer, _ = R.ASREvaluator.score_latin(ref, latin_hyp)
    assert scripted_cer is not None and latin_cer is not None
    assert latin_cer < scripted_cer
    assert latin_cer == pytest.approx(0.0, abs=1e-9)
    # identical Tamil-script hypothesis is 0 either way
    cer_same, _ = R.ASREvaluator.score(ref, ref)
    assert cer_same == pytest.approx(0.0, abs=1e-9)
    assert R.ASREvaluator.score_latin(ref, None) == (None, None)


# ===========================================================================
# Corpus augmentation
# ===========================================================================
def test_fill_entity_slots_are_deterministic():
    rng = random.Random(3)
    filled = B.fill_entity("Order ID {otp4} ready, fare Rs. {fare}.", rng)
    assert "{otp4}" not in filled and "{fare}" not in filled
    otp = [w for w in filled.split() if w.isdigit() and len(w) == 4]
    assert otp, filled
    assert 1000 <= int(otp[0]) <= 9999


def test_inject_entity_preserves_tamil_sentence():
    rng = random.Random(5)
    base = "நாளை காலையில் வருகிறேன்."
    for _ in range(20):
        out = B.inject_entity(base, "OTP", rng)
        assert "OTP" in out
        # the base sentence survives in at least one of the two clauses
        assert any(tok in out for tok in ("நாளை", "காலையில்", "வருகிறேன்"))


def test_augment_assigns_registers():
    rng = random.Random(11)
    regs = set()
    for _ in range(200):
        text, reg = B.augment("நாளை காலையில் வருகிறேன்.", rng, 0.5, 0.4, 0.15)
        regs.add(reg)
        assert B.classify_register(text) == reg
    assert regs == {"native_tamil", "romanized_tanglish", "transit_codemixed"}


def test_classify_register_rules():
    assert B.classify_register("நாளை வருகிறேன்.") == "native_tamil"
    assert B.classify_register("naalai varen.") == "romanized_tanglish"
    assert B.classify_register("நாளை OTP வரும்.") == "transit_codemixed"


# ===========================================================================
# Corpus assembly
# ===========================================================================
def test_corpus_is_register_balanced_and_disjoint(tmp_path: Path):
    corpus, counts = B.build_corpus(
        n_templates=700, n_wikipedia=0, code_mix_rate=0.35, romanize_rate=0.30,
        numeric_rate=0.12, seed=13, passes=3,
    )
    assert len(corpus) == sum(counts.values()) > 100
    # every register is represented and no quota exceeds 50% of the corpus
    for reg in B.REGISTERS:
        assert counts.get(reg, 0) > 0
        assert counts[reg] / len(corpus) <= 0.5
    assert len(set(corpus)) == len(corpus)
    # disjoint from the benchmark (the assert raises on leakage)
    data.assert_corpus_disjoint_from_eval(corpus)
    # the corpus file is plain text, one sentence per line, UTF-8
    out = tmp_path / "corpus.txt"
    out.write_text("\n".join(corpus) + "\n", encoding="utf-8")
    lines = [ln for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == len(corpus)
    # and it round-trips through the loader used by train_draft_distill
    assert data.load_corpus_json(out) == corpus


def test_corpus_extra_file_accepts_txt_and_json(tmp_path: Path):
    txt = tmp_path / "extra.txt"
    txt.write_text("# comment\nநாளை காலையில் வருகிறேன்.\nஇன்று மழை பெய்யும்.\n", encoding="utf-8")
    js = tmp_path / "extra.json"
    js.write_text(json.dumps([{"text": "எங்கள் கடை திறந்திருக்கும்."}], ensure_ascii=False),
                  encoding="utf-8")
    loaded = B.load_extra_files([str(txt), str(js)])
    assert len(loaded) == 3
    assert B.load_extra_files([str(tmp_path / "missing.txt")]) == []


def test_corpus_clean_sentence_filters():
    assert B.clean_sentence("இவர் ஒரு இந்திய அரசியல்வாதி") == "இவர் ஒரு இந்திய அரசியல்வாதி."
    assert B.clean_sentence("短") is None                      # no Tamil at all
    assert B.clean_sentence("https://example.com இங்கே பாருங்கள்") is None
    assert B.clean_sentence("(இது) ஒரு சோதனை வாக்கியம் ஆகும்") is None
    assert B.clean_sentence("12345678 என்ற எண்") is None        # long digit run
    assert B.clean_sentence("one two three four five") is None  # Latin-dominant
    assert B.clean_sentence("மிகச் சிறிய") is None               # too few words


def test_build_corpus_arg_parser_defaults():
    args = B.build_arg_parser().parse_args([])
    assert args.out == "codeswitch_corpus.txt"
    assert args.templates == 2000 and args.wikipedia == 0
    assert args.passes == 3
    assert args.balance == "0.34,0.33,0.33"


# ===========================================================================
# Perceptual / spectral metrics
# ===========================================================================
def test_mcd_between_identical_and_different_signals():
    sr = 16000
    rng = np.random.RandomState(0)
    t = np.linspace(0, 1.0, sr, endpoint=False)
    tone = 0.4 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    noise = (0.2 * rng.randn(sr)).astype(np.float32)
    same = R.mcd_between(tone, tone, sample_rate=sr)
    assert same is not None and same < 1.0
    diff = R.mcd_between(tone, noise, sample_rate=sr)
    assert diff is not None and diff > same


def test_attach_mcd_from_audio_reads_wavs(tmp_path: Path):
    import soundfile as sf

    sr = 16000
    t = np.linspace(0, 0.5, sr // 2, endpoint=False)
    a = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    b = (0.3 * np.sin(2 * np.pi * 260 * t)).astype(np.float32)
    for name, wav in (("a.wav", a), ("b.wav", b), ("c.wav", a.copy())):
        sf.write(tmp_path / name, wav, sr)
    rows = [
        {"config": "A", "utt_id": "ta-01", "audio_path": str(tmp_path / "a.wav")},
        {"config": "B", "utt_id": "ta-01", "audio_path": str(tmp_path / "b.wav")},
        {"config": "C", "utt_id": "ta-01", "audio_path": str(tmp_path / "c.wav")},
        {"config": "B", "utt_id": "ta-02", "audio_path": str(tmp_path / "missing.wav")},
    ]
    computed = R.attach_mcd_from_audio(rows, verbose=False)
    assert computed == 2
    assert rows[0]["mcd_vs_a"] == pytest.approx(0.0)
    assert 0.0 <= rows[2]["mcd_vs_a"] < 1.0     # identical signal
    assert rows[1]["mcd_vs_a"] > rows[2]["mcd_vs_a"]
    assert "mcd_vs_a" not in rows[3]            # missing wav is skipped, not zero


def test_utmos_scorer_disabled_path():
    scorer = R.UTMOSScorer("cpu", enabled=False)
    assert scorer.available is False
    assert scorer.score(np.zeros(1600, dtype=np.float32), 16000) is None


def test_code_stats_flags_constant_argmax():
    from diagnose_audio_bug import code_stats

    constant = code_stats(np.full(100, 7, dtype=np.int64))
    assert constant["n"] == 100
    assert constant["unique"] == 1
    assert constant["top_token"] == 7
    assert constant["top_frac"] == 1.0
    assert constant["longest_run"] == 100
    assert constant["entropy_nats"] == 0.0

    varied = code_stats(np.array([7, 7, 8, 8, 8, 9], dtype=np.int64))
    assert varied["unique"] == 3
    assert varied["top_frac"] == pytest.approx(0.5)
    assert varied["longest_run"] == 3
    assert varied["entropy_nats"] > 0.0


def test_draft_prior_adjustment_changes_argmax():
    from tune_draft_prior import apply_prior_adjustment

    logits = np.array([[2.0, 0.0, 0.0]], dtype=np.float32)
    # token 0 has a strong global prior; token 1 wins after prior correction.
    log_prior = np.log(np.array([0.8, 0.1, 0.1], dtype=np.float32))
    adjusted = apply_prior_adjustment(logits, log_prior, alpha=1.0)
    assert int(adjusted.argmax(axis=-1)[0]) == 1
    with pytest.raises(ValueError):
        apply_prior_adjustment(np.zeros((1, 2), dtype=np.float32), log_prior, 1.0)


def test_teacher_prior_uses_cb0_only():
    from tune_draft_prior import teacher_prior

    class _Shard:
        codes = np.array([[0, 0, 0, 1], [9, 9, 9, 9]], dtype=np.int64)

    log_prior, counts = teacher_prior([_Shard(), _Shard()])
    assert log_prior.shape == (1024,)
    assert int(counts[0]) == 6 and int(counts[1]) == 2
    assert int(log_prior.argmax()) == 0


# ===========================================================================
# Teacher-cache validation (corpus change safety)
# ===========================================================================
def test_same_sentence_ignores_whitespace_and_case():
    import train_draft_distill as T

    assert T._same_sentence("நாளை வருகிறேன்.", "  நாளை   வருகிறேன். ")
    assert T._same_sentence("Order ready", "order ready")
    assert not T._same_sentence("நாளை வருகிறேன்.", "இன்று வருகிறேன்.")
    assert not T._same_sentence("", "x")
    assert T._same_sentence(None, "")


def test_teacher_cache_recollects_when_the_corpus_changes(tmp_path, monkeypatch):
    """A positional cache must not feed the student the previous corpus's codes."""
    import numpy as np
    import train_draft_distill as T

    out_dir = tmp_path / "teacher"
    out_dir.mkdir(parents=True, exist_ok=True)
    codes = np.zeros((9, 20), dtype=np.int32)
    stale = T.TeacherShard(index=0, raw_text="வணக்கம் சார்.", norm_text="வணக்கம் சார்.",
                           n_chars=12, frames=20, codes=codes, audio_sec=0.5,
                           target_source="lm", gen_ms=1.0)
    T.TeacherShard.save(stale, out_dir / "shard_00000.npz")

    collected: list[str] = []

    from types import SimpleNamespace

    class _Collector(T.TeacherCollector):
        def __init__(self):  # noqa: D107 - bypass the real engine
            self.out_dir = out_dir
            self.target_source = "lm"
            self.verbose = False
            self.stats: dict = {}
            self._lm_capture_ok = True
            self.max_frames = 10000
            self.engine = SimpleNamespace(ar_model=SimpleNamespace(
                config=SimpleNamespace(sampling_rate=44100),
                audio_encoder=SimpleNamespace(
                    config=SimpleNamespace(codebook_size=1024))))

        def _prepare_prompt(self, text):
            return text, text

        def _generate_and_capture(self, prompt, index):
            collected.append(prompt)
            audio = np.zeros(1600, dtype=np.float32)
            new_codes = np.ones((9, 24), dtype=np.int64)
            return audio, new_codes

    shards, _ = _Collector().collect(["மாற்றம் செய்யப்பட்ட வாக்கியம்."])
    assert collected == ["மாற்றம் செய்யப்பட்ட வாக்கியம்."]     # stale shard recollected
    assert shards[0].raw_text == "மாற்றம் செய்யப்பட்ட வாக்கியம்."
    assert shards[0].frames == 24
    assert shards[0].codes.shape == (9, 24)

    # and an unchanged sentence is reused without touching the engine
    collected.clear()
    shards2, _ = _Collector().collect(["மாற்றம் செய்யப்பட்ட வாக்கியம்."])
    assert collected == []
    assert shards2[0].raw_text == shards[0].raw_text


def test_teacher_shard_names_are_content_addressed():
    """Same sentence -> same cache file; whitespace/case do not matter."""
    import train_draft_distill as T

    assert T.teacher_shard_name("நாளை வருகிறேன்.") == T.teacher_shard_name("  நாளை   வருகிறேன். ")
    assert T.teacher_shard_name("a") != T.teacher_shard_name("b")
    assert T.teacher_shard_name("x").startswith("shard_") and len(T.teacher_shard_name("x")) == 6 + 16 + 4


def test_corpus_cap_keeps_the_register_mix_and_prefix():
    """--max-sentences caps the size; a smaller cap is a prefix of a bigger one."""
    import build_codeswitch_corpus as B

    small, counts_small = B.build_corpus(n_templates=300, max_sentences=120, seed=7)
    big, counts_big = B.build_corpus(n_templates=300, max_sentences=300, seed=7)
    assert len(small) == 120 and len(big) == 300
    assert all(0.25 <= c / len(small) <= 0.42 for c in counts_small.values())
    # deterministic selection: raising the cap only adds sentences
    assert set(small) <= set(big)


def test_content_addressed_cache_only_collects_new_sentences(tmp_path):
    """Growing/reordering the corpus must not re-collect cached sentences."""
    from types import SimpleNamespace

    import numpy as np
    import train_draft_distill as T

    out_dir = tmp_path / "teacher"
    out_dir.mkdir(parents=True, exist_ok=True)
    collected: list[str] = []

    class _Collector(T.TeacherCollector):
        def __init__(self):  # noqa: D107 - bypass the real engine
            self.out_dir = out_dir
            self.target_source = "lm"
            self.verbose = False
            self.stats: dict = {}
            self._lm_capture_ok = True
            self.max_frames = 10000
            self.engine = SimpleNamespace(ar_model=SimpleNamespace(
                config=SimpleNamespace(sampling_rate=44100),
                audio_encoder=SimpleNamespace(
                    config=SimpleNamespace(codebook_size=1024))))

        def _prepare_prompt(self, text):
            return text, text

        def _generate_and_capture(self, prompt, index):
            collected.append(prompt)
            return np.zeros(1600, dtype=np.float32), np.ones((9, 24), dtype=np.int64)

    first = ["வணக்கம் சார்.", "நாளை வருகிறேன்."]
    _Collector().collect(first)
    assert collected == first

    # the same sentences in a different order + one new line: only the new line costs
    collected.clear()
    shards, _ = _Collector().collect(["நாளை வருகிறேன்.", "புதிய வாக்கியம்.", "வணக்கம் சார்."])
    assert collected == ["புதிய வாக்கியம்."]
    assert [s.index for s in shards] == [0, 1, 2]              # positions refreshed
    assert [s.raw_text for s in shards] == ["நாளை வருகிறேன்.", "புதிய வாக்கியம்.", "வணக்கம் சார்."]


def test_legacy_position_named_shards_are_adopted(tmp_path):
    """A pre-content-addressing cache is renamed, not re-synthesised."""
    from types import SimpleNamespace

    import numpy as np
    import train_draft_distill as T

    out_dir = tmp_path / "teacher"
    out_dir.mkdir(parents=True, exist_ok=True)
    sentence = "பழைய தரவு சேமிப்பு."
    legacy = T.TeacherShard(index=0, raw_text=sentence, norm_text=sentence, n_chars=len(sentence),
                            frames=20, codes=np.zeros((9, 20), dtype=np.int32), audio_sec=0.5,
                            target_source="lm", gen_ms=1.0)
    T.TeacherShard.save(legacy, out_dir / "shard_00000.npz")
    collected: list[str] = []

    class _Collector(T.TeacherCollector):
        def __init__(self):  # noqa: D107
            self.out_dir = out_dir
            self.target_source = "lm"
            self.verbose = False
            self.stats: dict = {}
            self._lm_capture_ok = True
            self.max_frames = 10000
            self.engine = SimpleNamespace(ar_model=SimpleNamespace(
                config=SimpleNamespace(sampling_rate=44100),
                audio_encoder=SimpleNamespace(
                    config=SimpleNamespace(codebook_size=1024))))

        def _prepare_prompt(self, text):
            return text, text

        def _generate_and_capture(self, prompt, index):
            collected.append(prompt)
            return np.zeros(1600, dtype=np.float32), np.ones((9, 24), dtype=np.int64)

    shards, _ = _Collector().collect([sentence])
    assert collected == []                                     # adopted, not re-synthesised
    assert shards[0].raw_text == sentence
    assert (out_dir / T.teacher_shard_name(sentence)).is_file()
    assert not (out_dir / "shard_00000.npz").exists()          # renamed in place


def _fake_teacher_shards(n: int = 12, frames: int = 120):
    """Minimal TeacherShard list, enough to build residual/draft windows."""
    import numpy as np
    import train_draft_distill as T

    return [
        T.TeacherShard(
            index=i,
            raw_text=f"sentence {i}",
            norm_text=f"sentence {i}",
            n_chars=12,
            frames=frames,
            codes=np.random.RandomState(i).randint(0, 1024, size=(9, frames)).astype(np.int16),
            audio_sec=frames / 86.0,
            target_source="lm",
            gen_ms=1.0,
        )
        for i in range(n)
    ]


def test_main_records_corpus_hours_and_warns_under_one_hour(tmp_path, capsys):
    """A real pilot can be data-limited; the checkpoint meta must say so."""
    import train_draft_distill as T

    shards = _fake_teacher_shards()
    cache = tmp_path / "cache"
    cache.mkdir()
    for shard in shards:
        shard.save(cache / f"shard_{shard.index:05d}.npz")

    ckpt_dir = tmp_path / "ckpt"
    argv = [
        "--skip-teacher", "--skip-draft", "--skip-residual",
        "--teacher-cache", str(cache), "--ckpt-dir", str(ckpt_dir),
        "--device", "cpu", "--dtype", "fp32",
    ]
    assert T.main(argv) == 0

    meta = json.loads((ckpt_dir / "meta.json").read_text(encoding="utf-8"))
    expected_hours = sum(float(s.audio_sec) for s in shards) / 3600.0
    assert meta["corpus_hours"] == pytest.approx(expected_hours)
    assert "[Data] WARNING: corpus is under 1 h" in capsys.readouterr().out


def test_min_epochs_blocks_premature_early_stopping():
    """A small, noisy validation split must not be able to end training early.

    The 300-sentence pilot early-stopped the draft at epoch 10 of ~9 batches and
    left the residual at its uniform-noise level; --min-epochs is the floor that
    makes the same wall-clock budget produce a trained student.
    """
    import torch
    import train_draft_distill as T

    shards = _fake_teacher_shards()

    class _Residual(T.ResidualTrainer):
        def _epoch(self, windows, optimizer, scaler, train, sched_p=0.0, rng=None):
            return 6.9, []          # never improves -> `stale` grows immediately

        @torch.inference_mode()
        def evaluate(self, windows, sched_p=0.0, rng=None):
            return float(len(windows)), [0.0] * 8

    plain = _Residual(T.ResidualDecoder(), torch.device("cpu"), batch_size=4)
    stats = plain.train(shards, epochs=30, patience=1, max_minutes=5.0, min_epochs=0)
    assert stats["epochs_run"] == 2                       # patience honoured as before

    floored = _Residual(T.ResidualDecoder(), torch.device("cpu"), batch_size=4)
    stats = floored.train(shards, epochs=30, patience=1, max_minutes=5.0, min_epochs=6)
    assert stats["epochs_run"] == 6                       # floor wins over patience

    class _Draft(T.DraftTrainer):
        def _run_epoch(self, shards_, optimizer, scaler, train):
            return 5.0

        @torch.inference_mode()
        def evaluate_topk(self, shards_):
            return 0.0, 0.0

    draft = _Draft(T.DraftTransformer(), torch.device("cpu"), batch_size=4)
    stats = draft.train(shards, epochs=30, patience=1, max_minutes=5.0, min_epochs=5)
    assert stats["epochs_run"] == 5


def test_residual_selects_on_draft_cb0_and_records_full_ramp():
    """The saved residual must be selected on the inference distribution.

    v2 selected the best checkpoint on teacher-CB0 validation, so the saved
    state was an early epoch that had never seen the draft CB0 it runs on.
    """
    import torch
    import train_draft_distill as T
    from codeswitch_tts import ResidualModelConfig

    shards = _fake_teacher_shards()

    class _Residual(T.ResidualTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.seen = []
            self.val_calls = 0

        def precompute_draft_cb0(self, shards_):
            return {int(s.index): np.zeros(s.frames, dtype=np.int64) for s in shards_}

        def _epoch(self, windows, optimizer, scaler, train, sched_p=0.0, rng=None):
            self.seen.append((train, sched_p))
            if train:
                return 1.0, []
            self.val_calls += 1
            # Draft validation improves every epoch; teacher validation is
            # deliberately worse and flat.
            return (4.0 - 0.1 * self.val_calls) if sched_p >= 1.0 else 9.0, []

        @torch.inference_mode()
        def evaluate(self, windows, sched_p=0.0, rng=None):
            return float(len(windows)), [0.1] * 8

    model = T.ResidualDecoder(ResidualModelConfig(d_model=32, num_layers=4))
    trainer = _Residual(
        model, torch.device("cpu"), batch_size=4,
        draft_model=object(), sched_target=1.0,
    )
    stats = trainer.train(
        shards, epochs=4, patience=10, max_minutes=5.0,
        sched_target=1.0, min_epochs=4, ramp_epochs=3,
    )

    train_ps = [p for is_train, p in trainer.seen if is_train]
    val_ps = [p for is_train, p in trainer.seen if not is_train]
    assert train_ps == pytest.approx([0.0, 0.5, 1.0, 1.0])
    assert val_ps[:4] == [1.0, 1.0, 1.0, 1.0]
    assert stats["best_epoch"] == 4
    assert stats["best_sched_p"] == pytest.approx(1.0)
    assert stats["final_sched_p"] == pytest.approx(1.0)
    assert stats["ramp_epochs"] == 3
    assert stats["selected_full_draft"] is True
    assert stats["selection_metric"] == "draft_cb0_val_loss_full_ramp"
    assert stats["best_val_sched_p"] == pytest.approx(1.0)
    assert stats["best_epoch_any"] == 4
    assert stats["best_full_epoch"] == 4
    assert stats["cb_top1_draft_mean"] == pytest.approx(0.1)


def test_residual_deploys_full_draft_state_even_if_pre_ramp_val_is_better():
    """Deployment must use the full-draft hold, not an early teacher-ish state."""
    import torch
    import train_draft_distill as T
    from codeswitch_tts import ResidualModelConfig

    shards = _fake_teacher_shards()

    class _Residual(T.ResidualTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.val_calls = 0

        def precompute_draft_cb0(self, shards_):
            return {int(s.index): np.zeros(s.frames, dtype=np.int64) for s in shards_}

        def _epoch(self, windows, optimizer, scaler, train, sched_p=0.0, rng=None):
            if train:
                return 1.0, []
            self.val_calls += 1
            # The un-ramped state looks best, but only the final epoch is at
            # 100% draft; the selected checkpoint must be that full-draft state.
            return float(self.val_calls), []

        @torch.inference_mode()
        def evaluate(self, windows, sched_p=0.0, rng=None):
            return float(len(windows)), [0.1] * 8

    model = T.ResidualDecoder(ResidualModelConfig(d_model=32, num_layers=4))
    trainer = _Residual(
        model, torch.device("cpu"), batch_size=4,
        draft_model=object(), sched_target=1.0,
    )
    stats = trainer.train(
        shards, epochs=5, patience=10, max_minutes=5.0,
        sched_target=1.0, min_epochs=5, ramp_epochs=5,
    )

    assert stats["best_epoch_any"] == 1
    assert stats["best_val_loss_any"] == pytest.approx(1.0)
    assert stats["best_epoch"] == 5
    assert stats["best_val_loss"] == pytest.approx(5.0)
    assert stats["best_sched_p"] == pytest.approx(1.0)
    assert stats["best_full_epoch"] == 5
    assert stats["selected_full_draft"] is True
    assert stats["selection_metric"] == "draft_cb0_val_loss_full_ramp"


def test_residual_refuses_scheduled_sampling_without_a_draft():
    """A missing --draft-ckpt must fail, not silently train on teacher CB0."""
    import torch
    import train_draft_distill as T
    from codeswitch_tts import ResidualModelConfig

    trainer = T.ResidualTrainer(
        T.ResidualDecoder(ResidualModelConfig(d_model=32, num_layers=4)),
        torch.device("cpu"), batch_size=4,
        draft_model=None, sched_target=1.0,
    )
    with pytest.raises(RuntimeError, match="no draft CB0"):
        trainer.train(
            _fake_teacher_shards(), epochs=1, patience=10, max_minutes=5.0,
            sched_target=1.0, min_epochs=1, ramp_epochs=1,
        )


def test_residual_capacity_and_draft_checkpoint_flags(tmp_path):
    """The residual-only retrain can load v2 and use a larger 6-block decoder."""
    import dataclasses
    import inspect

    import torch
    import train_draft_distill as T
    from codeswitch_tts import ResidualModelConfig

    args = T.build_arg_parser().parse_args([
        "--skip-draft", "--draft-ckpt", "codeswitch_ckpt_v2",
        "--residual-d-model", "512", "--residual-layers", "6",
        "--residual-ramp-epochs", "100",
    ])
    assert args.skip_draft is True
    assert args.draft_ckpt == "codeswitch_ckpt_v2"
    assert args.residual_d_model == 512
    assert args.residual_layers == 6
    assert args.residual_ramp_epochs == 100
    assert "requires --draft-ckpt" in inspect.getsource(T.main)

    model = T.ResidualDecoder(ResidualModelConfig(d_model=32, num_layers=6))
    assert len(model.blocks) == 6
    with torch.inference_mode():
        out = model(cb0_tokens=torch.zeros(1, 86, dtype=torch.long))
    assert out.residual_codebooks.shape == (1, 8, 86)
    with pytest.raises(ValueError):
        T.ResidualDecoder(ResidualModelConfig(d_model=32, num_layers=7))

    cfg = T.DraftModelConfig(
        d_model=32, n_heads=4, num_layers=1, d_ff=64, max_text_len=64,
    )
    source_model = T.DraftTransformer(cfg)
    src_dir = tmp_path / "v2"
    src_dir.mkdir()
    torch.save(
        {
            "state_dict": source_model.state_dict(),
            "config": dataclasses.asdict(cfg),
            "meta": {"best_epoch": 13},
        },
        src_dir / "draft_cb0.pt",
    )
    (src_dir / "meta.json").write_text(
        json.dumps({"draft": {"best_epoch": 13, "val_top1": 0.082483}}),
        encoding="utf-8",
    )

    loaded, path, payload = T.load_draft_checkpoint(str(src_dir), torch.device("cpu"))
    assert path == src_dir / "draft_cb0.pt"
    assert loaded.config.d_model == 32
    meta = T.load_draft_source_meta(path, payload)
    assert meta["best_epoch"] == 13
    assert meta["val_top1"] == pytest.approx(0.082483)
    assert meta["reused"] is True
    assert meta["loaded_from"] == str(path)

    dst = T.copy_draft_checkpoint(path, tmp_path / "v3")
    assert dst.read_bytes() == path.read_bytes()


def test_length_bucketed_order_keeps_lengths_together():
    import train_draft_distill as T

    lengths = [100, 5, 90, 7]
    order = T.length_bucketed_order(lengths, batch_size=2, shuffle=False)
    assert order == [1, 3, 2, 0]
    assert [lengths[i] for i in order] == [5, 7, 90, 100]


def test_sequence_diversity_stats_flags_constant_and_varied_argmax():
    import train_draft_distill as T

    constant = T.sequence_diversity_stats(np.full(100, 568, dtype=np.int64))
    assert constant["unique"] == 1
    assert constant["top_frac"] == 1.0
    assert constant["longest_run"] == 100
    assert constant["entropy_nats"] == 0.0

    varied = T.sequence_diversity_stats(np.array([1, 1, 2, 3, 3, 3], dtype=np.int64))
    assert varied["unique"] == 3
    assert varied["top_frac"] == pytest.approx(0.5)
    assert varied["longest_run"] == 3
    assert varied["entropy_nats"] > 0.0


def test_draft_collate_carries_per_sample_frame_lengths():
    import torch
    import train_draft_distill as T
    from codeswitch_tts import DraftModelConfig

    model = T.DraftTransformer(
        DraftModelConfig(d_model=16, n_heads=2, num_layers=1, d_ff=32)
    )
    shards = _fake_teacher_shards(n=3)
    shards[0].frames = 40
    shards[0].codes = shards[0].codes[:, :40]
    shards[1].frames = 80
    shards[1].codes = shards[1].codes[:, :80]
    shards[2].frames = 120
    trainer = T.DraftTrainer(model, torch.device("cpu"), batch_size=3)
    (
        input_ids,
        attn,
        targets,
        max_t,
        lengths,
        durations,
        duration_supervised,
        prev_cb0,
    ) = trainer._collate(shards)
    assert max_t == 120
    assert lengths.tolist() == [40, 80, 120]
    assert targets.shape == (3, 120)
    assert int((targets[0] != -100).sum()) == 40
    assert durations.shape == input_ids.shape
    assert not duration_supervised.any()  # legacy teacher shards have no aligner
    assert torch.allclose(durations.sum(dim=1), lengths.float())
    assert prev_cb0 is None  # oracle context is opt-in


def test_min_epochs_flag_is_wired_into_both_trainers():
    import inspect

    import train_draft_distill as T

    args = T.build_arg_parser().parse_args(["--corpus-json", "x.txt", "--min-epochs", "150"])
    assert args.min_epochs == 150
    source = inspect.getsource(T.main)
    assert source.count("min_epochs=args.min_epochs") == 2, (
        "--min-epochs must be passed to both the draft and the residual trainer"
    )


def test_draft_frame_decoder_layers_flag_is_wired():
    import inspect

    import train_draft_distill as T

    args = T.build_arg_parser().parse_args(
        ["--draft-frame-decoder-layers", "2"]
    )
    assert args.draft_frame_decoder_layers == 2
    source = inspect.getsource(T.main)
    assert "config.draft.frame_decoder_layers = int(args.draft_frame_decoder_layers)" in source


def test_residual_text_conditioning_flags_and_trainer_plumbing():
    """Text/confidence conditioning must be opt-in, wired, and actually consumed."""
    import inspect

    import torch
    import train_draft_distill as T
    from codeswitch_tts import DraftModelConfig, ResidualModelConfig

    args = T.build_arg_parser().parse_args([
        "--residual-text-conditioning",
        "--residual-confidence-conditioning",
        "--residual-cb0-dropout", "0.25",
        "--residual-cb0-corruption", "0.10",
    ])
    assert args.residual_text_conditioning is True
    assert args.residual_confidence_conditioning is True
    assert args.residual_cb0_dropout == pytest.approx(0.25)
    assert args.residual_cb0_corruption == pytest.approx(0.10)

    source = inspect.getsource(T.main)
    assert "config.residual.text_conditioning = True" in source
    assert "config.residual.confidence_conditioning = True" in source
    assert "config.residual.text_d_model = int(" in source
    assert "cb0_dropout=args.residual_cb0_dropout" in source
    assert "cb0_corruption=args.residual_cb0_corruption" in source

    # Confidence conditioning without text conditioning is rejected outright.
    bad = T.build_arg_parser().parse_args(["--residual-confidence-conditioning"])
    assert bad.residual_text_conditioning is False
    # The parser accepts it; main() must refuse the combination.  The check is
    # in main so a CLI typo cannot silently train a half-conditioned model.
    assert "--residual-confidence-conditioning requires" in source

    draft = T.DraftTransformer(DraftModelConfig(
        d_model=32, n_heads=4, num_layers=1, d_ff=64,
        max_text_len=64, max_frames=256, frame_decoder_layers=1,
    ))
    residual = T.ResidualDecoder(ResidualModelConfig(
        d_model=32, num_layers=2, text_conditioning=True,
        confidence_conditioning=True, text_d_model=32, confidence_bins=8,
    ))
    shards = _fake_teacher_shards(n=4, frames=100)
    trainer = T.ResidualTrainer(
        residual, torch.device("cpu"), batch_size=2, seed=7,
        draft_model=draft, sched_target=1.0, cb0_dropout=0.25,
    )
    draft_cb0 = trainer.precompute_draft_cb0(shards)
    assert set(draft_cb0) == {s.index for s in shards}
    assert trainer._draft_features[0].shape == (100, 32)
    assert trainer._draft_confidence[0].shape == (100,)

    windows = trainer.build_windows(
        shards, draft_cb0, trainer._draft_confidence, trainer._draft_features
    )
    assert windows and len(windows[0]) == 5
    cb0, tgt, feats, conf = next(
        trainer._batches(windows, shuffle=False, sched_p=1.0, corrupt=True)
    )
    assert cb0.shape == tgt.shape[:1] + (tgt.shape[2],)
    assert feats.shape == (2, 86, 32)
    assert conf.shape == (2, 86)
    # With 172 frames at p=0.25, at least one null token is effectively certain.
    assert (cb0 == -1).any()
    assert torch.all(conf[cb0 == -1] == 0.0)

    optimizer = torch.optim.AdamW(residual.parameters(), lr=1e-3)
    loss, _ = trainer._epoch(windows, optimizer, None, train=True, sched_p=1.0)
    assert np.isfinite(loss)
    total, per_cb = trainer.evaluate_text_only(windows)
    assert total > 0
    assert len(per_cb) == 8



def test_residual_precompute_chunks_long_shards():
    """30 s utterances exceed the draft's max_frames; features must still exist."""
    import torch
    import train_draft_distill as T
    from codeswitch_tts import DraftModelConfig, ResidualModelConfig

    draft = T.DraftTransformer(DraftModelConfig(
        d_model=32, n_heads=4, num_layers=1, d_ff=64,
        max_text_len=64, max_frames=64, frame_decoder_layers=1,
    ))
    residual = T.ResidualDecoder(ResidualModelConfig(
        d_model=32, num_layers=2, text_conditioning=True, text_d_model=32,
    ))
    shards = _fake_teacher_shards(n=1, frames=150)
    trainer = T.ResidualTrainer(
        residual, torch.device("cpu"), batch_size=1,
        draft_model=draft, sched_target=1.0,
    )
    draft_cb0 = trainer.precompute_draft_cb0(shards)
    assert draft_cb0[0].shape == (150,)
    assert trainer._draft_features[0].shape == (150, 32)
    assert trainer._draft_confidence[0].shape == (150,)
    windows = trainer.build_windows(
        shards, draft_cb0, trainer._draft_confidence, trainer._draft_features
    )
    assert all(w[4].shape == (86, 32) for w in windows)


def test_text_residual_skips_shards_without_frame_features():
    """One failed draft pass must not crash text-conditioned training later."""
    import numpy as np
    import torch
    import train_draft_distill as T
    from codeswitch_tts import ResidualModelConfig

    residual = T.ResidualDecoder(ResidualModelConfig(
        d_model=32, num_layers=2, text_conditioning=True, text_d_model=32,
    ))
    shards = _fake_teacher_shards(n=2, frames=120)
    trainer = T.ResidualTrainer(
        residual, torch.device("cpu"), batch_size=1, sched_target=0.0,
    )
    feats = {0: np.zeros((120, 32), dtype=np.float16)}
    windows = trainer.build_windows(shards, {}, {}, feats)
    # Only shard 0 is usable; its 120 frames tile into two 86-frame windows.
    assert len(windows) == 2
    assert all(w[4].shape == (86, 32) for w in windows)


def test_draft_trainer_consumes_ctc_durations_and_reports_duration_loss():
    import torch
    import train_draft_distill as T
    from codeswitch_tts import DraftModelConfig

    text = "abcde"
    frames = 12
    durations = np.array([2, 3, 3, 2, 2], dtype=np.int32)
    shard = T.TeacherShard(
        index=0,
        raw_text=text,
        norm_text=text,
        n_chars=len(text),
        frames=frames,
        codes=np.zeros((9, frames), dtype=np.int16),
        audio_sec=frames / 86.0,
        target_source="real_dac",
        gen_ms=1.0,
        char_durations=durations,
        duration_source="ctc:unit",
        language="ta",
    )
    config = DraftModelConfig(
        d_model=16,
        n_heads=2,
        num_layers=1,
        d_ff=32,
        frame_decoder_layers=1,
        max_frames=64,
        duration_conditioning=True,
        duration_hidden=16,
    )
    model = T.DraftTransformer(config)
    trainer = T.DraftTrainer(
        model, torch.device("cpu"), batch_size=1, duration_loss_weight=0.1
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = trainer._run_epoch([shard], optimizer, None, train=True)
    assert np.isfinite(loss)
    assert trainer.last_duration_loss is not None
    assert np.isfinite(trainer.last_duration_loss)
    top1, top5 = trainer.evaluate_topk([shard], use_gt_durations=True)
    assert 0.0 <= top1 <= 1.0
    assert 0.0 <= top5 <= 1.0
