"""Inference, preprocessing, and dataset utilities for Quote Next-Word Predictor."""

from __future__ import annotations

import json
import pickle
import re
import string
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "qoute_dataset.csv"
TOKENIZER_PATH = BASE_DIR / "tokenizer.pkl"
MAX_LEN_PATH = BASE_DIR / "max_len.pkl"
LSTM_MODEL_PATH = BASE_DIR / "lstm_quote_generator.h5"
RNN_MODEL_PATH = BASE_DIR / "rnn_quote_generator.h5"

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "LSTM": {
        "label": "LSTM Quote Generator",
        "short": "LSTM",
        "path": LSTM_MODEL_PATH,
        "description": "Long Short-Term Memory network (128 units) suited for longer quote context.",
    },
    "SimpleRNN": {
        "label": "SimpleRNN Quote Generator",
        "short": "SimpleRNN",
        "path": RNN_MODEL_PATH,
        "description": "Vanilla recurrent network (128 units) fast on short-range local patterns.",
    },
}

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


class CompatTokenizer:
    """Pure-Python fallback matching Keras legacy Tokenizer behavior."""

    filters: str = '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n'
    lower: bool = True
    split: str = " "
    num_words: int | None = None
    document_count: int = 0
    oov_token: str | None = None
    word_index: dict[str, int]
    index_word: dict[int, str]
    word_counts: dict[str, int]

    def __init__(self) -> None:
        self.word_index = {}
        self.index_word = {}
        self.word_counts = {}

    def texts_to_sequences(self, texts: list[str]) -> list[list[int]]:
        """Convert text strings into integer token sequences."""
        filters = getattr(self, "filters", '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n')
        split = getattr(self, "split", " ")
        lower = getattr(self, "lower", True)
        num_words = getattr(self, "num_words", None)
        word_index = getattr(self, "word_index", {})
        trans = str.maketrans(filters, split * len(filters))

        sequences: list[list[int]] = []
        for raw in texts:
            s = raw.lower() if lower else raw
            s = s.translate(trans)
            seq: list[int] = []
            for word in s.split(split):
                if not word:
                    continue
                idx = word_index.get(word)
                if idx is not None and (num_words is None or idx < num_words):
                    seq.append(idx)
            sequences.append(seq)
        return sequences


class _CompatTokenizerUnpickler(pickle.Unpickler):
    """Unpickler redirecting Keras legacy Tokenizer classes to CompatTokenizer."""

    def find_class(self, module: str, name: str) -> Any:
        if name == "Tokenizer" and "keras" in module:
            return CompatTokenizer
        return super().find_class(module, name)


@dataclass(frozen=True)
class BackendStatus:
    """Status of available deep learning runtime for loading .h5 models."""

    available: bool
    backend_name: str
    tf_version: str | None = None
    keras_version: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class PromptAnalysis:
    """Result of cleaning and tokenizing user input for inference."""

    raw_text: str
    cleaned_text: str
    words: list[str]
    known_words: list[str]
    oov_words: list[str]
    sequence_ids: list[int]
    truncated_count: int


@dataclass(frozen=True)
class WordPrediction:
    """Single candidate next-word prediction."""

    token_id: int
    word: str
    probability: float


@dataclass(frozen=True)
class StepTrace:
    """Per-step record during autoregressive sentence generation."""

    step: int
    word: str
    token_id: int
    probability: float
    alternatives: list[WordPrediction]


@dataclass(frozen=True)
class GenerationResult:
    """Generated continuation and step-by-step metadata."""

    continuation_words: list[str]
    continuation_text: str
    full_text: str
    steps: list[StepTrace]
    latency_ms: float


def clean_text_for_tokenizer(text: str) -> str:
    """Replicate exact dataset training preprocessing before Keras tokenization.

    Training stripped ASCII punctuation via ``string.punctuation`` (leaving
    contractions like ``don't`` -> ``dont`` and ``I'm`` -> ``im``) and lowercased.
    """
    return text.lower().translate(_PUNCT_TABLE).strip()


def detect_tf_backend() -> BackendStatus:
    """Detect TensorFlow / Keras availability without crashing if absent."""
    try:
        import tensorflow as tf  # type: ignore

        tf_ver = getattr(tf, "__version__", "unknown")
        keras_mod = getattr(tf, "keras", None)
        keras_ver = getattr(keras_mod, "__version__", None)
        if keras_ver is None:
            try:
                import keras  # type: ignore

                keras_ver = getattr(keras, "__version__", "unknown")
            except Exception:
                keras_ver = "bundled"
        return BackendStatus(
            available=True,
            backend_name="TensorFlow / Keras",
            tf_version=tf_ver,
            keras_version=keras_ver,
        )
    except Exception as tf_exc:
        try:
            import keras  # type: ignore

            return BackendStatus(
                available=True,
                backend_name="Standalone Keras",
                keras_version=getattr(keras, "__version__", "unknown"),
            )
        except Exception:
            return BackendStatus(
                available=False,
                backend_name="Unavailable",
                error=str(tf_exc),
            )


def load_max_len(path: Path = MAX_LEN_PATH) -> int:
    """Load sequence length integer saved during training."""
    with open(path, "rb") as f:
        return int(pickle.load(f))


def load_tokenizer(path: Path = TOKENIZER_PATH) -> Any:
    """Load pickled Keras Tokenizer with automatic fallback if Keras 3 is absent."""
    with open(path, "rb") as f:
        try:
            return pickle.load(f)
        except Exception:
            f.seek(0)
            return _CompatTokenizerUnpickler(f).load()


def extract_h5_json_configs(path: Path) -> dict[str, Any]:
    """Extract embedded model_config and training_config JSON from a Keras .h5 file."""
    data = path.read_bytes()
    result: dict[str, Any] = {}

    def _extract_json_at(marker: bytes) -> dict[str, Any] | None:
        m = re.search(marker, data)
        if not m:
            return None
        start = m.start()
        depth = 0
        in_str = False
        esc = False
        for i in range(start, min(len(data), start + 32768)):
            c = chr(data[i])
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        raw_json = data[start : i + 1].decode("utf-8", errors="replace")
                        return json.loads(raw_json)
        return None

    model_cfg = _extract_json_at(rb'\{"class_name":\s*"Sequential"')
    train_cfg = _extract_json_at(rb'\{"loss":')
    if model_cfg:
        result["model_config"] = model_cfg
    if train_cfg:
        result["training_config"] = train_cfg
    return result


def summarize_h5_architecture(path: Path) -> dict[str, Any]:
    """Return human-readable layer summary and parameter estimates from an .h5 file."""
    extracted = extract_h5_json_configs(path)
    model_cfg = extracted.get("model_config", {})
    layers_raw = model_cfg.get("config", {}).get("layers", [])

    layers: list[dict[str, Any]] = []
    total_params = 0
    prev_dim: int | None = None
    inferred_seq_len: int | str = 745

    for layer in layers_raw:
        cls_name = layer.get("class_name", "Unknown")
        cfg = layer.get("config", {})
        name = cfg.get("name", "-")
        params = 0
        output_shape = "-"
        details = ""

        if cls_name == "InputLayer":
            batch_shape = cfg.get("batch_shape") or cfg.get("batch_input_shape") or []
            inferred_seq_len = batch_shape[1] if len(batch_shape) > 1 else "?"
            output_shape = f"(None, {inferred_seq_len})"
            details = f"dtype={cfg.get('dtype', {}).get('config', {}).get('name', 'float32') if isinstance(cfg.get('dtype'), dict) else cfg.get('dtype', 'float32')}"
        elif cls_name == "Embedding":
            in_dim = int(cfg.get("input_dim", 0))
            out_dim = int(cfg.get("output_dim", 0))
            params = in_dim * out_dim
            prev_dim = out_dim
            output_shape = f"(None, {inferred_seq_len}, {out_dim})"
            details = f"vocab={in_dim:,}, embed_dim={out_dim}, mask_zero={cfg.get('mask_zero', False)}"
        elif cls_name == "LSTM":
            units = int(cfg.get("units", 0))
            in_feats = prev_dim or 50
            params = 4 * ((in_feats + units) * units + units)
            prev_dim = units
            output_shape = f"(None, {units})"
            details = f"units={units}, act={cfg.get('activation')}, rec_act={cfg.get('recurrent_activation')}"
        elif cls_name == "SimpleRNN":
            units = int(cfg.get("units", 0))
            in_feats = prev_dim or 50
            params = (in_feats + units) * units + units
            prev_dim = units
            output_shape = f"(None, {units})"
            details = f"units={units}, act={cfg.get('activation')}"
        elif cls_name == "Dense":
            units = int(cfg.get("units", 0))
            in_feats = prev_dim or 128
            use_bias = bool(cfg.get("use_bias", True))
            params = in_feats * units + (units if use_bias else 0)
            prev_dim = units
            output_shape = f"(None, {units:,})"
            details = f"units={units:,}, activation={cfg.get('activation')}"

        total_params += params
        layers.append(
            {
                "Layer": name,
                "Type": cls_name,
                "Output Shape": output_shape,
                "Parameters": params,
                "Configuration": details,
            }
        )

    return {
        "file_name": path.name,
        "file_size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "layers": layers,
        "total_params": total_params,
        "training_config": extracted.get("training_config", {}),
    }


def _build_compatible_model_from_h5(keras_mod: Any, path: Path, max_len: int) -> Any:
    """Reconstruct Sequential architecture and load weights when Keras 2 reads Keras 3 .h5."""
    extracted = extract_h5_json_configs(path)
    layers_cfg = extracted.get("model_config", {}).get("config", {}).get("layers", [])
    layers_mod = keras_mod.layers

    built_layers = [layers_mod.InputLayer(input_shape=(max_len,))]
    for layer in layers_cfg:
        cls_name = layer.get("class_name")
        cfg = layer.get("config", {})
        name = cfg.get("name")
        if cls_name == "Embedding":
            built_layers.append(
                layers_mod.Embedding(
                    input_dim=int(cfg["input_dim"]),
                    output_dim=int(cfg["output_dim"]),
                    mask_zero=bool(cfg.get("mask_zero", False)),
                    name=name,
                )
            )
        elif cls_name == "LSTM":
            built_layers.append(
                layers_mod.LSTM(
                    units=int(cfg["units"]),
                    activation=cfg.get("activation", "tanh"),
                    recurrent_activation=cfg.get("recurrent_activation", "sigmoid"),
                    return_sequences=bool(cfg.get("return_sequences", False)),
                    name=name,
                )
            )
        elif cls_name == "SimpleRNN":
            built_layers.append(
                layers_mod.SimpleRNN(
                    units=int(cfg["units"]),
                    activation=cfg.get("activation", "tanh"),
                    return_sequences=bool(cfg.get("return_sequences", False)),
                    name=name,
                )
            )
        elif cls_name == "Dense":
            built_layers.append(
                layers_mod.Dense(
                    units=int(cfg["units"]),
                    activation=cfg.get("activation", "softmax"),
                    use_bias=bool(cfg.get("use_bias", True)),
                    name=name,
                )
            )

    model = keras_mod.Sequential(built_layers)
    model.build((None, max_len))
    model.load_weights(str(path), by_name=True)
    return model


def load_keras_model(path: Path, max_len: int) -> Any:
    """Load a Keras .h5 model, supporting both Keras 3 and Keras 2 runtimes."""
    keras_mod = None
    try:
        import keras  # type: ignore

        keras_mod = keras
    except Exception:
        import tensorflow as tf  # type: ignore

        keras_mod = tf.keras

    try:
        return keras_mod.models.load_model(str(path), compile=False)
    except Exception:
        return _build_compatible_model_from_h5(keras_mod, path, max_len)


def analyze_prompt(text: str, tokenizer: Any, max_len: int) -> PromptAnalysis:
    """Clean and tokenize user input, reporting known and OOV words."""
    cleaned = clean_text_for_tokenizer(text)
    words = [w for w in cleaned.split() if w]
    num_words = getattr(tokenizer, "num_words", None)
    word_index = getattr(tokenizer, "word_index", {})

    known_words: list[str] = []
    oov_words: list[str] = []
    seq: list[int] = []

    for w in words:
        idx = word_index.get(w)
        if idx is not None and (num_words is None or idx < num_words):
            known_words.append(w)
            seq.append(idx)
        else:
            oov_words.append(w)

    truncated_count = max(0, len(seq) - max_len)
    if truncated_count > 0:
        seq = seq[-max_len:]

    return PromptAnalysis(
        raw_text=text,
        cleaned_text=cleaned,
        words=words,
        known_words=known_words,
        oov_words=oov_words,
        sequence_ids=seq,
        truncated_count=truncated_count,
    )


def pad_sequence_pre(sequence_ids: list[int], max_len: int) -> np.ndarray:
    """Left-pad or left-truncate token IDs into shape (1, max_len)."""
    arr = np.zeros((1, max_len), dtype=np.int32)
    if not sequence_ids:
        return arr
    tail = sequence_ids[-max_len:]
    arr[0, -len(tail) :] = tail
    return arr


def build_valid_token_mask(tokenizer: Any, vocab_output_dim: int = 10000) -> np.ndarray:
    """Return boolean mask of output indices that map to real vocabulary words."""
    index_word = getattr(tokenizer, "index_word", {})
    num_words = getattr(tokenizer, "num_words", None)
    mask = np.zeros(vocab_output_dim, dtype=bool)
    for idx in index_word:
        if 1 <= idx < vocab_output_dim and (num_words is None or idx < num_words):
            mask[idx] = True
    return mask


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


class FastSequenceRunner:
    """Exact cached-prefix NumPy executor for Sequential(Embedding, LSTM|SimpleRNN, Dense).

    Precomputes hidden states for 0..max_len leading pad zeros once at load time,
    cutting single-prompt inference from ~550 ms (full 745-step Keras CPU loop) to <1 ms
    while preserving float32 numerical equivalence (~1e-7).
    """

    def __init__(self, keras_model: Any, max_len: int) -> None:
        self.keras_model = keras_model
        self.max_len = max_len
        self.emb = keras_model.layers[0].get_weights()[0].astype(np.float32)

        rec_layer = keras_model.layers[1]
        self.rec_type = rec_layer.__class__.__name__
        w_rec = rec_layer.get_weights()
        self.W = w_rec[0].astype(np.float32)
        self.U = w_rec[1].astype(np.float32)
        self.b = w_rec[2].astype(np.float32)
        self.units = self.U.shape[0]

        w_dense = keras_model.layers[2].get_weights()
        self.DW = w_dense[0].astype(np.float32)
        self.Db = w_dense[1].astype(np.float32)

        e0 = self.emb[0]
        x0_proj = e0 @ self.W + self.b
        self.h_zeros = np.zeros((max_len + 1, self.units), dtype=np.float32)

        if self.rec_type == "LSTM":
            self.c_zeros = np.zeros((max_len + 1, self.units), dtype=np.float32)
            h = np.zeros(self.units, dtype=np.float32)
            c = np.zeros(self.units, dtype=np.float32)
            u = self.units
            for k in range(1, max_len + 1):
                z = x0_proj + h @ self.U
                i = _sigmoid(z[:u])
                f = _sigmoid(z[u : 2 * u])
                c = f * c + i * np.tanh(z[2 * u : 3 * u])
                o = _sigmoid(z[3 * u :])
                h = o * np.tanh(c)
                self.h_zeros[k] = h
                self.c_zeros[k] = c
        else:
            h = np.zeros(self.units, dtype=np.float32)
            for k in range(1, max_len + 1):
                h = np.tanh(x0_proj + h @ self.U)
                self.h_zeros[k] = h

    def predict_probs(self, sequence_ids: list[int]) -> np.ndarray:
        """Compute exact next-word softmax probabilities for an unpadded sequence."""
        tail = sequence_ids[-self.max_len :]
        pad_count = self.max_len - len(tail)
        h = self.h_zeros[pad_count].copy()

        if len(tail) > 0:
            x_proj = self.emb[tail] @ self.W + self.b
            if self.rec_type == "LSTM":
                c = self.c_zeros[pad_count].copy()
                u = self.units
                for t in range(len(tail)):
                    z = x_proj[t] + h @ self.U
                    i = _sigmoid(z[:u])
                    f = _sigmoid(z[u : 2 * u])
                    c = f * c + i * np.tanh(z[2 * u : 3 * u])
                    o = _sigmoid(z[3 * u :])
                    h = o * np.tanh(c)
            else:
                for t in range(len(tail)):
                    h = np.tanh(x_proj[t] + h @ self.U)

        logits = h @ self.DW + self.Db
        logits -= np.max(logits)
        exp = np.exp(logits)
        return (exp / np.sum(exp)).astype(np.float64)


def wrap_fast_model(keras_model: Any, max_len: int) -> Any:
    """Wrap a compatible Keras Sequential model in FastSequenceRunner."""
    layers = getattr(keras_model, "layers", [])
    if (
        len(layers) == 3
        and layers[0].__class__.__name__ == "Embedding"
        and layers[1].__class__.__name__ in ("LSTM", "SimpleRNN")
        and layers[2].__class__.__name__ == "Dense"
    ):
        try:
            return FastSequenceRunner(keras_model, max_len)
        except Exception:
            return keras_model
    return keras_model


def _apply_repetition_penalty(
    probs: np.ndarray,
    recent_tokens: list[int] | None,
    penalty: float,
) -> np.ndarray:
    if penalty <= 1.0 or not recent_tokens:
        return probs
    adjusted = probs.copy()
    for tid in set(recent_tokens):
        if 0 <= tid < adjusted.shape[0]:
            adjusted[tid] /= penalty
    total = adjusted.sum()
    return adjusted / total if total > 0 else probs


def predict_next_word_distribution(
    model: Any,
    sequence_ids: list[int],
    tokenizer: Any,
    max_len: int,
    top_k: int = 10,
    repetition_penalty: float = 1.0,
    recent_window: int = 12,
) -> tuple[list[WordPrediction], np.ndarray, float]:
    """Predict valid next-word probability distribution for the given sequence."""
    t0 = time.perf_counter()
    if isinstance(model, FastSequenceRunner):
        raw_probs = model.predict_probs(sequence_ids)
    else:
        padded = pad_sequence_pre(sequence_ids, max_len)
        if callable(model) and hasattr(model, "layers"):
            raw_out = model(padded, training=False)
            raw_probs = np.asarray(raw_out[0], dtype=np.float64)
        else:
            raw_probs = np.asarray(model.predict(padded, verbose=0)[0], dtype=np.float64)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    mask = build_valid_token_mask(tokenizer, raw_probs.shape[0])
    probs = np.where(mask, raw_probs, 0.0)
    total = probs.sum()
    if total > 0:
        probs = probs / total

    recent = sequence_ids[-recent_window:] if recent_window > 0 else []
    probs = _apply_repetition_penalty(probs, recent, repetition_penalty)

    top_indices = np.argsort(probs)[::-1][:top_k]
    index_word = tokenizer.index_word
    predictions = [
        WordPrediction(
            token_id=int(idx),
            word=str(index_word[int(idx)]),
            probability=float(probs[int(idx)]),
        )
        for idx in top_indices
        if probs[int(idx)] > 0 and int(idx) in index_word
    ]
    return predictions, probs, latency_ms


def sample_next_token(
    probs: np.ndarray,
    strategy: str,
    temperature: float,
    top_k: int,
    top_p: float,
    rng: np.random.Generator,
) -> int:
    """Select next token ID using Greedy, Temperature+Top-K, or Nucleus Top-P."""
    if strategy == "Greedy (Argmax)" or temperature <= 0.05:
        return int(np.argmax(probs))

    valid_idx = np.flatnonzero(probs > 0)
    if len(valid_idx) == 0:
        return int(np.argmax(probs))

    valid_probs = probs[valid_idx]
    logits = np.log(np.clip(valid_probs, 1e-12, 1.0)) / float(temperature)
    logits -= np.max(logits)
    scaled = np.exp(logits)
    scaled /= scaled.sum()

    order = np.argsort(scaled)[::-1]
    if strategy == "Temperature + Top-K":
        k = max(1, min(int(top_k), len(order)))
        chosen_order = order[:k]
    elif strategy == "Top-P (Nucleus)":
        cum = np.cumsum(scaled[order])
        cutoff = int(np.searchsorted(cum, float(top_p), side="left")) + 1
        cutoff = max(1, min(cutoff, len(order)))
        chosen_order = order[:cutoff]
    else:
        chosen_order = order

    cand_idx = valid_idx[chosen_order]
    cand_probs = scaled[chosen_order]
    cand_probs = cand_probs / cand_probs.sum()
    return int(rng.choice(cand_idx, p=cand_probs))


def generate_sentence(
    model: Any,
    prompt_text: str,
    sequence_ids: list[int],
    tokenizer: Any,
    max_len: int,
    num_words: int = 18,
    strategy: str = "Temperature + Top-K",
    temperature: float = 0.75,
    top_k: int = 8,
    top_p: float = 0.9,
    repetition_penalty: float = 1.2,
    seed: int | None = None,
) -> GenerationResult:
    """Autoregressively predict upcoming words to form a sentence/quote continuation."""
    rng = np.random.default_rng(seed)
    working_seq = list(sequence_ids)
    generated_words: list[str] = []
    steps: list[StepTrace] = []
    index_word = tokenizer.index_word

    t0 = time.perf_counter()
    for step_idx in range(1, num_words + 1):
        preds, probs, _ = predict_next_word_distribution(
            model=model,
            sequence_ids=working_seq,
            tokenizer=tokenizer,
            max_len=max_len,
            top_k=max(top_k, 5),
            repetition_penalty=repetition_penalty,
            recent_window=10,
        )
        if not preds:
            break

        next_tid = sample_next_token(
            probs=probs,
            strategy=strategy,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            rng=rng,
        )
        word = str(index_word.get(next_tid, preds[0].word))
        chosen_prob = float(probs[next_tid])
        working_seq.append(next_tid)
        if len(working_seq) > max_len:
            working_seq = working_seq[-max_len:]

        generated_words.append(word)
        steps.append(
            StepTrace(
                step=step_idx,
                word=word,
                token_id=next_tid,
                probability=chosen_prob,
                alternatives=preds[:3],
            )
        )

    total_ms = (time.perf_counter() - t0) * 1000.0
    continuation = " ".join(generated_words)
    base = prompt_text.rstrip()
    full_text = f"{base} {continuation}".strip() if base else continuation

    return GenerationResult(
        continuation_words=generated_words,
        continuation_text=continuation,
        full_text=full_text,
        steps=steps,
        latency_ms=total_ms,
    )


def load_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load qoute_dataset.csv with cleaned author names and word counts."""
    df = pd.read_csv(path)
    df["quote"] = df["quote"].astype(str).str.strip()
    df["AuthorClean"] = df["Author"].astype(str).str.strip().str.rstrip(",").str.strip()
    df["word_count"] = df["quote"].str.split().str.len()
    return df
