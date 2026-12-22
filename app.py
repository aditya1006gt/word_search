# To run it use in bash:
#  /Users/adi/.venvs/word_search/bin/streamlit run app.py

"""Streamlit UI/UX for Next-Word & Sentence Quote Prediction."""

from __future__ import annotations

import html
import inspect
import sys

import altair as alt
import pandas as pd
import streamlit as st

from engine import (
    DATASET_PATH,
    LSTM_MODEL_PATH,
    MAX_LEN_PATH,
    MODEL_SPECS,
    RNN_MODEL_PATH,
    TOKENIZER_PATH,
    GenerationResult,
    PromptAnalysis,
    WordPrediction,
    analyze_prompt,
    detect_tf_backend,
    generate_sentence,
    load_dataset,
    load_keras_model,
    load_max_len,
    load_tokenizer,
    predict_next_word_distribution,
    summarize_h5_architecture,
    wrap_fast_model,
)

st.set_page_config(
    page_title="QuoteSense · Next-Word & Sentence Predictor",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.0rem;
        padding-bottom: 2.0rem;
        max-width: 1240px;
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.10) 0%, rgba(99, 102, 241, 0.10) 55%, rgba(19, 26, 38, 0.92) 100%);
        border: 1px solid rgba(245, 158, 11, 0.25);
        border-radius: 14px;
        padding: 0.9rem 1.25rem;
        margin-bottom: 0.7rem;
    }
    .hero-title {
        font-size: 1.45rem;
        font-weight: 750;
        letter-spacing: -0.02em;
        margin: 0;
        color: #F8FAFC;
    }
    .hero-subtitle {
        color: #CBD5E1;
        margin: 0.2rem 0 0.55rem 0;
        font-size: 0.9rem;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .badge {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.24rem 0.68rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid #2A3850;
        color: #E2E8F0;
    }
    .badge-amber {
        border-color: rgba(245, 158, 11, 0.55);
        color: #FCD34D;
        background: rgba(245, 158, 11, 0.12);
    }
    .badge-green {
        border-color: rgba(34, 197, 94, 0.45);
        color: #86EFAC;
        background: rgba(34, 197, 94, 0.10);
    }
    .badge-warn {
        border-color: rgba(248, 113, 113, 0.5);
        color: #FCA5A5;
        background: rgba(239, 68, 68, 0.12);
    }
    .quote-card {
        background: #131A26;
        border: 1px solid #263348;
        border-left: 4px solid #F59E0B;
        border-radius: 12px;
        padding: 1.25rem 1.35rem;
        margin: 0.4rem 0 0.8rem 0;
        line-height: 1.75;
        font-size: 1.08rem;
    }
    .quote-seed {
        color: #E2E8F0;
        font-weight: 500;
    }
    .quote-pred {
        color: #FCD34D;
        background: rgba(245, 158, 11, 0.13);
        padding: 0.12rem 0.35rem;
        border-radius: 6px;
        font-weight: 600;
    }
    .quote-meta {
        margin-top: 0.75rem;
        font-size: 0.8rem;
        color: #94A3B8;
        display: flex;
        flex-wrap: wrap;
        gap: 1rem;
    }
    .top-word-card {
        background: linear-gradient(145deg, #151E2E 0%, #101622 100%);
        border: 1px solid #27344A;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.75rem;
    }
    .top-word-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94A3B8;
        margin-bottom: 0.2rem;
    }
    .top-word-value {
        font-size: 1.65rem;
        font-weight: 750;
        color: #FBBF24;
        line-height: 1.2;
    }
    .top-word-conf {
        font-size: 0.85rem;
        color: #CBD5E1;
        margin-top: 0.2rem;
    }
    .oov-pill {
        display: inline-block;
        padding: 0.12rem 0.5rem;
        margin: 0 0.2rem;
        border-radius: 6px;
        background: rgba(248, 113, 113, 0.15);
        border: 1px solid rgba(248, 113, 113, 0.45);
        color: #FCA5A5;
        font-family: monospace;
        font-size: 0.82rem;
    }
    .truth-card {
        background: rgba(34, 197, 94, 0.07);
        border: 1px solid rgba(34, 197, 94, 0.3);
        border-radius: 12px;
        padding: 0.95rem 1.15rem;
        margin-top: 0.65rem;
        font-size: 0.95rem;
        color: #DCFCE7;
    }
</style>
"""

STARTER_PROMPTS = [
    "You must be the change you wish to see in the",
    "There are only two ways to live your",
    "The world as we have",
    "It is our choices that",
    "Life is what happens to",
]

_ALTAIR_HAS_WIDTH = "width" in inspect.signature(st.altair_chart).parameters


def _render_altair_chart(chart: alt.Chart) -> None:
    if _ALTAIR_HAS_WIDTH:
        st.altair_chart(chart, width="stretch")
    else:
        st.altair_chart(chart, use_container_width=True)


@st.cache_resource(show_spinner=False)
def get_tokenizer_and_maxlen() -> tuple[object, int]:
    """Load and cache tokenizer.pkl and max_len.pkl."""
    return load_tokenizer(TOKENIZER_PATH), load_max_len(MAX_LEN_PATH)


@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    """Load and cache qoute_dataset.csv."""
    return load_dataset(DATASET_PATH)


@st.cache_data(show_spinner=False)
def get_architecture_summaries() -> dict[str, dict]:
    """Load and cache H5 architecture metadata."""
    return {
        key: summarize_h5_architecture(spec["path"])
        for key, spec in MODEL_SPECS.items()
        if spec["path"].exists()
    }


@st.cache_resource(show_spinner="Loading neural model...")
def get_model(model_key: str, max_len: int) -> object:
    """Load, optimize, and cache either LSTM or SimpleRNN model."""
    keras_model = load_keras_model(MODEL_SPECS[model_key]["path"], max_len=max_len)
    return wrap_fast_model(keras_model, max_len=max_len)


def _init_session_state(df: pd.DataFrame) -> None:
    if "prompt_text" not in st.session_state:
        st.session_state.prompt_text = STARTER_PROMPTS[0]
    if "sample_nonce" not in st.session_state:
        st.session_state.sample_nonce = 42
    if "challenge_truth" not in st.session_state:
        st.session_state.challenge_truth = None
    if "challenge_author" not in st.session_state:
        st.session_state.challenge_author = None


def _set_prompt(text: str, truth: str | None = None, author: str | None = None) -> None:
    st.session_state.prompt_text = text
    st.session_state.challenge_truth = truth
    st.session_state.challenge_author = author


def _append_word_to_prompt(word: str) -> None:
    current = st.session_state.prompt_text.rstrip()
    st.session_state.prompt_text = f"{current} {word}".strip()


def _pick_random_quote_challenge(df: pd.DataFrame) -> None:
    eligible = df[(df["word_count"] >= 8) & (df["word_count"] <= 45)].reset_index(drop=True)
    if eligible.empty:
        eligible = df
    sample_row = eligible.sample(n=1).iloc[0]
    words = str(sample_row["quote"]).split()
    split_at = max(3, len(words) // 2)
    prefix = " ".join(words[:split_at])
    rest = " ".join(words[split_at:])
    _set_prompt(prefix, truth=rest, author=str(sample_row["AuthorClean"]))


def _bump_sample_nonce() -> None:
    st.session_state.sample_nonce += 1


def _build_probability_chart(predictions: list[WordPrediction], accent_color: str = "#F59E0B") -> alt.Chart:
    chart_df = pd.DataFrame(
        [
            {
                "Word": p.word,
                "Probability (%)": round(p.probability * 100.0, 2),
                "Token ID": p.token_id,
            }
            for p in predictions
        ]
    )
    return (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, color=accent_color)
        .encode(
            x=alt.X("Probability (%):Q", title="Probability (%)"),
            y=alt.Y("Word:N", sort="-x", title=None),
            tooltip=["Word:N", "Probability (%):Q", "Token ID:Q"],
        )
        .properties(height=max(180, len(predictions) * 28))
    )


def _render_hero_header(
    model_choice: str,
    vocab_count: int,
    max_len: int,
    df: pd.DataFrame,
    backend_available: bool,
    backend_label: str,
) -> None:
    runtime_cls = "badge-green" if backend_available else "badge-warn"
    runtime_text = f"● {backend_label}" if backend_available else "● TensorFlow Runtime Needed"
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">✦ QuoteSense Studio</div>
            <p class="hero-subtitle">
                Interactive next-word & upcoming sentence prediction powered by your LSTM and SimpleRNN models trained on <code>qoute_dataset.csv</code>.
            </p>
            <div class="badge-row">
                <span class="badge badge-amber">Model: {html.escape(model_choice)}</span>
                <span class="badge">Vocab: {vocab_count:,} words</span>
                <span class="badge">Context Window: {max_len} tokens</span>
                <span class="badge">Corpus: {len(df):,} quotes · {df['AuthorClean'].nunique():,} authors</span>
                <span class="badge {runtime_cls}">{html.escape(runtime_text)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_quote_card(
    prompt_text: str,
    generation: GenerationResult,
    model_label: str,
) -> None:
    safe_seed = html.escape(prompt_text.strip())
    safe_cont = html.escape(generation.continuation_text)
    seed_html = f'<span class="quote-seed">{safe_seed}</span> ' if safe_seed else ""
    st.markdown(
        f"""
        <div class="quote-card">
            {seed_html}<span class="quote-pred">{safe_cont}</span>
            <div class="quote-meta">
                <span>Model: <strong>{html.escape(model_label)}</strong></span>
                <span>Generated: <strong>{len(generation.continuation_words)} words</strong></span>
                <span>Generation time: <strong>{generation.latency_ms:.0f} ms</strong></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_token_status_bar(analysis: PromptAnalysis, max_len: int) -> None:
    col1, col2, col3 = st.columns([1.2, 1.2, 2.2])
    with col1:
        st.caption(f"Recognized tokens: **{len(analysis.known_words)} / {max_len}**")
    with col2:
        if analysis.truncated_count > 0:
            st.caption(f"Truncated oldest **{analysis.truncated_count}** tokens")
        else:
            st.caption(f"Pre-padded zeros: **{max_len - len(analysis.sequence_ids)}**")
    with col3:
        if analysis.oov_words:
            pills = " ".join(f'<span class="oov-pill">{html.escape(w)}</span>' for w in analysis.oov_words[:6])
            st.markdown(
                f"<span style='font-size:0.83rem;color:#FCA5A5;'>Ignored OOV words:</span> {pills}",
                unsafe_allow_html=True,
            )
        else:
            st.caption("All input words matched vocabulary ✓")


def _render_token_inspector_expander(analysis: PromptAnalysis, tokenizer: object) -> None:
    with st.expander("Inspect exact preprocessed tokens & IDs", expanded=False):
        if not analysis.words:
            st.info("Type some words above to preview preprocessing and token IDs.")
        else:
            word_index = getattr(tokenizer, "word_index", {})
            num_words = getattr(tokenizer, "num_words", None)
            rows = []
            for w in analysis.words:
                tid = word_index.get(w)
                in_vocab = tid is not None and (num_words is None or tid < num_words)
                rows.append(
                    {
                        "Preprocessed Token": w,
                        "Token ID": tid if in_vocab else None,
                        "Status": "Matched" if in_vocab else "Out of Vocabulary (ignored)",
                    }
                )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _render_single_model_panel(
    model_key: str,
    model: object,
    analysis: PromptAnalysis,
    tokenizer: object,
    max_len: int,
    num_words: int,
    strategy: str,
    temperature: float,
    top_k_pool: int,
    top_p: float,
    top_k_display: int,
    repetition_penalty: float,
    seed: int | None,
    accent_color: str = "#F59E0B",
    allow_append_chips: bool = True,
) -> tuple[list[WordPrediction], GenerationResult]:
    preds, _, next_ms = predict_next_word_distribution(
        model=model,
        sequence_ids=analysis.sequence_ids,
        tokenizer=tokenizer,
        max_len=max_len,
        top_k=top_k_display,
        repetition_penalty=repetition_penalty,
    )
    gen = generate_sentence(
        model=model,
        prompt_text=analysis.raw_text,
        sequence_ids=analysis.sequence_ids,
        tokenizer=tokenizer,
        max_len=max_len,
        num_words=num_words,
        strategy=strategy,
        temperature=temperature,
        top_k=top_k_pool,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        seed=seed,
    )

    left_col, right_col = st.columns([1.0, 1.3], gap="large")

    with left_col:
        st.subheader("Next Upcoming Word")
        if preds:
            best = preds[0]
            st.markdown(
                f"""
                <div class="top-word-card">
                    <div class="top-word-label">Top Predicted Next Word · {model_key}</div>
                    <div class="top-word-value">{html.escape(best.word)}</div>
                    <div class="top-word-conf">
                        Confidence: <strong>{best.probability * 100:.2f}%</strong> · Token #{best.token_id} · {next_ms:.0f} ms
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if allow_append_chips:
                st.caption("Click any suggestion to append it and predict the next word:")
                chip_cols = st.columns(4)
                for idx, pred in enumerate(preds[:8]):
                    with chip_cols[idx % 4]:
                        st.button(
                            f"+ {pred.word}",
                            key=f"chip_{model_key}_{idx}_{pred.token_id}",
                            help=f"Append '{pred.word}' ({pred.probability * 100:.1f}%)",
                            on_click=_append_word_to_prompt,
                            args=(pred.word,),
                            width="stretch",
                        )

            _render_altair_chart(_build_probability_chart(preds, accent_color=accent_color))
        else:
            st.warning("No valid vocabulary predictions returned.")

    with right_col:
        st.subheader("Predicted Upcoming Sentence")
        _render_quote_card(analysis.raw_text, gen, MODEL_SPECS[model_key]["label"])

        if st.session_state.challenge_truth:
            author = st.session_state.challenge_author or "Unknown"
            truth = st.session_state.challenge_truth
            st.markdown(
                f"""
                <div class="truth-card">
                    <strong>Original Quote Continuation ({html.escape(author)}):</strong><br/>
                    {html.escape(truth)}
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("Copy full generated quote", expanded=False):
            st.code(gen.full_text, language=None)

        with st.expander("Step-by-step word generation trace", expanded=False):
            trace_rows = [
                {
                    "Step": step.step,
                    "Chosen Word": step.word,
                    "Confidence": f"{step.probability * 100:.2f}%",
                    "Top Alternatives": ", ".join(
                        f"{alt_p.word} ({alt_p.probability * 100:.1f}%)" for alt_p in step.alternatives
                    ),
                }
                for step in gen.steps
            ]
            st.dataframe(pd.DataFrame(trace_rows), width="stretch", hide_index=True)

    return preds, gen


def _render_compare_panel(
    models: dict[str, object],
    analysis: PromptAnalysis,
    tokenizer: object,
    max_len: int,
    num_words: int,
    strategy: str,
    temperature: float,
    top_k_pool: int,
    top_p: float,
    top_k_display: int,
    repetition_penalty: float,
    seed: int | None,
) -> None:
    results: dict[str, tuple[list[WordPrediction], GenerationResult, float]] = {}
    for key, mdl in models.items():
        preds, _, next_ms = predict_next_word_distribution(
            model=mdl,
            sequence_ids=analysis.sequence_ids,
            tokenizer=tokenizer,
            max_len=max_len,
            top_k=top_k_display,
            repetition_penalty=repetition_penalty,
        )
        gen = generate_sentence(
            model=mdl,
            prompt_text=analysis.raw_text,
            sequence_ids=analysis.sequence_ids,
            tokenizer=tokenizer,
            max_len=max_len,
            num_words=num_words,
            strategy=strategy,
            temperature=temperature,
            top_k=top_k_pool,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=seed,
        )
        results[key] = (preds, gen, next_ms)

    lstm_top = results["LSTM"][0][0] if results["LSTM"][0] else None
    rnn_top = results["SimpleRNN"][0][0] if results["SimpleRNN"][0] else None
    if lstm_top and rnn_top:
        if lstm_top.word == rnn_top.word:
            st.success(
                f"Both models agree on the top next word: **`{lstm_top.word}`** "
                f"(LSTM {lstm_top.probability * 100:.1f}% vs SimpleRNN {rnn_top.probability * 100:.1f}%)."
            )
        else:
            st.info(
                f"Models diverge — **LSTM** favors **`{lstm_top.word}`** ({lstm_top.probability * 100:.1f}%), "
                f"while **SimpleRNN** favors **`{rnn_top.word}`** ({rnn_top.probability * 100:.1f}%)."
            )

    col_lstm, col_rnn = st.columns(2, gap="large")
    specs_ui = [("LSTM", col_lstm, "#F59E0B"), ("SimpleRNN", col_rnn, "#38BDF8")]
    for key, container, color in specs_ui:
        preds, gen, next_ms = results[key]
        with container:
            st.subheader(f"{key} Prediction")
            if preds:
                best = preds[0]
                st.markdown(
                    f"""
                    <div class="top-word-card">
                        <div class="top-word-label">Next Word · {key}</div>
                        <div class="top-word-value" style="color:{color};">{html.escape(best.word)}</div>
                        <div class="top-word-conf">
                            Confidence: <strong>{best.probability * 100:.2f}%</strong> · {next_ms:.0f} ms
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            _render_quote_card(analysis.raw_text, gen, MODEL_SPECS[key]["label"])
            if preds:
                _render_altair_chart(_build_probability_chart(preds, accent_color=color))

    if st.session_state.challenge_truth:
        st.markdown(
            f"""
            <div class="truth-card">
                <strong>Original Quote Continuation ({html.escape(st.session_state.challenge_author or 'Unknown')}):</strong><br/>
                {html.escape(st.session_state.challenge_truth)}
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_dataset_tab(df: pd.DataFrame, tokenizer: object) -> None:
    word_index = getattr(tokenizer, "word_index", {})
    word_counts = getattr(tokenizer, "word_counts", {})

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Quotes", f"{len(df):,}")
    m2.metric("Unique Authors", f"{df['AuthorClean'].nunique():,}")
    m3.metric("Active Vocabulary", f"{len(word_index):,}")
    m4.metric("Median Words / Quote", f"{int(df['word_count'].median())}")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader("Quote Length Distribution (≤ 100 words)")
        clipped = df[df["word_count"] <= 100]
        hist_chart = (
            alt.Chart(clipped)
            .mark_bar(color="#F59E0B", cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("word_count:Q", bin=alt.Bin(maxbins=25), title="Words per Quote"),
                y=alt.Y("count():Q", title="Number of Quotes"),
                tooltip=[alt.Tooltip("count():Q", title="Quotes")],
            )
            .properties(height=270)
        )
        _render_altair_chart(hist_chart)

    with c2:
        st.subheader("Top 12 Most Quoted Authors")
        top_authors = (
            df["AuthorClean"]
            .value_counts()
            .head(12)
            .reset_index()
        )
        top_authors.columns = ["Author", "Quotes"]
        author_chart = (
            alt.Chart(top_authors)
            .mark_bar(color="#38BDF8", cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("Quotes:Q", title="Quote Count"),
                y=alt.Y("Author:N", sort="-x", title=None),
                tooltip=["Author:N", "Quotes:Q"],
            )
            .properties(height=270)
        )
        _render_altair_chart(author_chart)

    st.divider()
    st.subheader("Search Corpus & Load Quote Prefix")
    f1, f2 = st.columns([2, 1])
    with f1:
        search_q = st.text_input("Search quotes or authors", placeholder="e.g. Einstein, miracle, dream, courage...")
    with f2:
        author_options = ["All Authors"] + sorted(df["AuthorClean"].unique().tolist())
        selected_author = st.selectbox("Filter by author", options=author_options)

    filtered = df
    if selected_author != "All Authors":
        filtered = filtered[filtered["AuthorClean"] == selected_author]
    if search_q.strip():
        q_low = search_q.strip().lower()
        filtered = filtered[
            filtered["quote"].str.lower().str.contains(q_low, regex=False)
            | filtered["AuthorClean"].str.lower().str.contains(q_low, regex=False)
        ]

    st.caption(f"Showing {min(len(filtered), 100)} of {len(filtered):,} matching quotes")
    display_df = filtered[["AuthorClean", "word_count", "quote"]].head(100).rename(
        columns={"AuthorClean": "Author", "word_count": "Words", "quote": "Quote"}
    )
    st.dataframe(display_df, width="stretch", hide_index=True, height=280)

    if not filtered.empty:
        pick_options = {
            f"[{row.AuthorClean}] {row.quote[:80]}{'...' if len(row.quote) > 80 else ''}": row
            for row in filtered.head(40).itertuples()
        }
        chosen_label = st.selectbox("Pick a quote to send its opening half to the Predict tab", options=list(pick_options.keys()))
        chosen_row = pick_options[chosen_label]
        q_words = str(chosen_row.quote).split()
        split_idx = max(2, len(q_words) // 2)
        prefix_preview = " ".join(q_words[:split_idx])
        truth_preview = " ".join(q_words[split_idx:])
        st.button(
            "Send Prefix to Predict Studio",
            on_click=_set_prompt,
            args=(prefix_preview, truth_preview or None, chosen_row.AuthorClean),
            type="primary",
        )

    st.divider()
    st.subheader("Tokenizer Vocabulary Inspector")
    v1, v2 = st.columns([1, 1.5], gap="large")
    with v1:
        lookup = st.text_input("Check if a word is in the trained vocabulary", placeholder="e.g. wisdom, dont, freedom")
        if lookup.strip():
            cleaned_lookup = lookup.strip().lower()
            idx = word_index.get(cleaned_lookup)
            cnt = word_counts.get(cleaned_lookup, 0)
            if idx is not None:
                st.success(f"**`{cleaned_lookup}`** is in vocabulary — Token ID **#{idx}**, Corpus Count **{cnt:,}**")
            else:
                st.warning(f"**`{cleaned_lookup}`** was not found in the trained tokenizer vocabulary.")
    with v2:
        top_vocab = sorted(word_index.items(), key=lambda kv: kv[1])[:25]
        vocab_df = pd.DataFrame(
            [{"Word": w, "Token ID": idx, "Count": word_counts.get(w, 0)} for w, idx in top_vocab]
        )
        vocab_chart = (
            alt.Chart(vocab_df)
            .mark_bar(color="#A78BFA", cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("Count:Q", title="Corpus Frequency"),
                y=alt.Y("Word:N", sort="-x", title=None),
                tooltip=["Word:N", "Token ID:Q", "Count:Q"],
            )
            .properties(height=340)
        )
        _render_altair_chart(vocab_chart)


def _render_architecture_tab(max_len: int, tokenizer: object) -> None:
    st.subheader("Training & Inference Pipeline")
    st.markdown(
        f"""
        1. **Text Cleaning**: Input is lowercased and ASCII punctuation (`string.punctuation`) is stripped — matching exact training preprocessing (e.g. `don't` → `dont`, `I'm` → `im`).
        2. **Tokenization**: Mapped via `tokenizer.pkl` (`num_words={getattr(tokenizer, 'num_words', 10000)}`, `{len(getattr(tokenizer, 'word_index', {})):,}` unique words, `document_count={getattr(tokenizer, 'document_count', 3038):,}`).
        3. **Sequence Padding**: Left-padded / truncated (`padding='pre'`) to length **`{max_len}`** (`max_len.pkl`) before feeding the recurrent network.
        4. **Next-Word & Sentence Prediction**: Output softmax probabilities over `{getattr(tokenizer, 'num_words', 10000):,}` classes are masked to valid vocabulary indices (`1..{len(getattr(tokenizer, 'index_word', {})):,}`), optionally temperature-scaled, and decoded word-by-word.
        """
    )

    summaries = get_architecture_summaries()
    if not summaries:
        st.info("No .h5 model files found in workspace.")
        return

    cols = st.columns(len(summaries), gap="large")
    for col, (key, info) in zip(cols, summaries.items()):
        with col:
            st.markdown(f"### {MODEL_SPECS[key]['label']}")
            st.caption(
                f"File: `{info['file_name']}` ({info['file_size_mb']} MB) · "
                f"Total Parameters: **{info['total_params']:,}**"
            )
            st.dataframe(pd.DataFrame(info["layers"]), width="stretch", hide_index=True)
            train_cfg = info.get("training_config", {})
            if train_cfg:
                opt_cfg = train_cfg.get("optimizer_config", {})
                opt_name = opt_cfg.get("class_name", "Unknown")
                lr = opt_cfg.get("config", {}).get("learning_rate")
                lr_str = f"{lr:.4g}" if isinstance(lr, (int, float)) else "-"
                st.caption(
                    f"Loss: `{train_cfg.get('loss', '-')}` · "
                    f"Optimizer: `{opt_name}` (`lr={lr_str}`)"
                )


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    tokenizer, max_len = get_tokenizer_and_maxlen()
    df = get_dataset()
    backend = detect_tf_backend()
    _init_session_state(df)

    # Sidebar controls
    with st.sidebar:
        st.header("Controls")
        model_choice = st.radio(
            "Model Architecture",
            options=["LSTM", "SimpleRNN", "Compare Both"],
            index=0,
            help="Compare your LSTM model against your SimpleRNN model, or run both side-by-side.",
        )

        st.subheader("Sentence Generation")
        num_words = st.slider("Words to predict", min_value=1, max_value=60, value=18, step=1)
        strategy = st.selectbox(
            "Decoding Strategy",
            options=["Temperature + Top-K", "Top-P (Nucleus)", "Greedy (Argmax)"],
            index=0,
            help="Temperature/Top-K prevents repetitive loops while keeping quotes coherent.",
        )

        temperature = 0.75
        top_k_pool = 8
        top_p = 0.90
        if strategy != "Greedy (Argmax)":
            temperature = st.slider(
                "Temperature (creativity)",
                min_value=0.20,
                max_value=1.50,
                value=0.75,
                step=0.05,
            )
        if strategy == "Temperature + Top-K":
            top_k_pool = st.slider("Sampling Top-K pool", min_value=2, max_value=20, value=8, step=1)
        elif strategy == "Top-P (Nucleus)":
            top_p = st.slider("Nucleus Top-P threshold", min_value=0.50, max_value=0.99, value=0.90, step=0.01)

        repetition_penalty = st.slider(
            "Repetition penalty",
            min_value=1.00,
            max_value=2.00,
            value=1.20,
            step=0.05,
            help="Penalizes recently used words to prevent repetitive loops.",
        )
        top_k_display = st.slider("Next-word candidates shown", min_value=3, max_value=15, value=8, step=1)

        lock_seed = st.checkbox("Lock random seed", value=True)
        seed_val: int | None = None
        if lock_seed:
            seed_val = int(st.session_state.sample_nonce)

        st.divider()
        st.subheader("Workspace Artifacts")
        artifacts = [
            ("LSTM Model", LSTM_MODEL_PATH),
            ("SimpleRNN Model", RNN_MODEL_PATH),
            ("Tokenizer", TOKENIZER_PATH),
            ("Max Seq Len", MAX_LEN_PATH),
            ("Quote Dataset", DATASET_PATH),
        ]
        for label, path in artifacts:
            icon = "✓" if path.exists() else "✕"
            st.caption(f"{icon} `{path.name}`")

    _render_hero_header(
        model_choice=model_choice,
        vocab_count=len(getattr(tokenizer, "word_index", {})),
        max_len=max_len,
        df=df,
        backend_available=backend.available,
        backend_label=f"{backend.backend_name} ({backend.tf_version or backend.keras_version})",
    )

    tab_predict, tab_dataset, tab_arch = st.tabs(
        ["Predict & Compose", "Dataset & Vocabulary", "Model & Pipeline"]
    )

    with tab_predict:
        st.markdown("**Quick Starters & Challenge**")
        with st.container(horizontal=True):
            for idx, starter in enumerate(STARTER_PROMPTS):
                st.button(
                    starter,
                    key=f"starter_{idx}",
                    on_click=_set_prompt,
                    args=(starter,),
                    width="content",
                )
            st.button(
                "🎲 Random Quote",
                key="btn_random_quote",
                help="Load the opening half of a real quote from qoute_dataset.csv and compare against the author!",
                on_click=_pick_random_quote_challenge,
                args=(df,),
                width="content",
            )

        st.text_area(
            "Enter your starting words or partial quote",
            key="prompt_text",
            height=70,
            placeholder="Type a few words like: You must be the change you wish to see in the...",
        )

        with st.container(horizontal=True):
            st.button("✨ Predict Next & Sentence", type="primary", width="content")
            st.button(
                "🔄 New Variation",
                on_click=_bump_sample_nonce,
                disabled=(strategy == "Greedy (Argmax)"),
                width="content",
            )
            st.button("🧹 Clear", on_click=_set_prompt, args=("",), width="content")

        analysis = analyze_prompt(st.session_state.prompt_text, tokenizer=tokenizer, max_len=max_len)
        _render_token_status_bar(analysis, max_len=max_len)

        if not backend.available:
            st.warning(
                f"**TensorFlow / Keras is not installed in the active Python environment** (`{sys.executable}`).\n\n"
                "Tokenization diagnostics, dataset exploration, and model architecture inspection work right now, "
                "but loading `lstm_quote_generator.h5` and `rnn_quote_generator.h5` requires TensorFlow.\n\n"
                "Install dependencies into a Python 3.13 virtual environment (outside `AI:ML_SCS` because `:` in paths breaks `venv`) and relaunch:\n"
                "```bash\n"
                "python3.13 -m venv ~/.venvs/word_search\n"
                "source ~/.venvs/word_search/bin/activate\n"
                "pip install -r requirements.txt\n"
                "streamlit run app.py\n"
                "```"
            )
        elif not analysis.sequence_ids:
            st.info("Enter at least one word present in the quote vocabulary to generate next-word and sentence predictions.")
        else:
            if model_choice == "Compare Both":
                loaded_models = {
                    "LSTM": get_model("LSTM", max_len),
                    "SimpleRNN": get_model("SimpleRNN", max_len),
                }
                _render_compare_panel(
                    models=loaded_models,
                    analysis=analysis,
                    tokenizer=tokenizer,
                    max_len=max_len,
                    num_words=num_words,
                    strategy=strategy,
                    temperature=temperature,
                    top_k_pool=top_k_pool,
                    top_p=top_p,
                    top_k_display=top_k_display,
                    repetition_penalty=repetition_penalty,
                    seed=seed_val,
                )
            else:
                loaded_model = get_model(model_choice, max_len)
                accent = "#F59E0B" if model_choice == "LSTM" else "#38BDF8"
                _render_single_model_panel(
                    model_key=model_choice,
                    model=loaded_model,
                    analysis=analysis,
                    tokenizer=tokenizer,
                    max_len=max_len,
                    num_words=num_words,
                    strategy=strategy,
                    temperature=temperature,
                    top_k_pool=top_k_pool,
                    top_p=top_p,
                    top_k_display=top_k_display,
                    repetition_penalty=repetition_penalty,
                    seed=seed_val,
                    accent_color=accent,
                    allow_append_chips=True,
                )

        _render_token_inspector_expander(analysis, tokenizer=tokenizer)

    with tab_dataset:
        _render_dataset_tab(df, tokenizer)

    with tab_arch:
        _render_architecture_tab(max_len, tokenizer)


if __name__ == "__main__":
    main()
