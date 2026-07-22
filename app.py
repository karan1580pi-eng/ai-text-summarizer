import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

st.set_page_config(page_title="AI Text Summarizer", page_icon="📝")

st.title("📝 AI Text Summarizer")
st.write("Paste any long text below and get a concise, AI-generated summary.")

MODEL_ID = "sshleifer/distilbart-cnn-12-6"


@st.cache_resource
def load_summarizer():
    # Newer transformers versions removed the pipeline("summarization") shortcut,
    # so we load the tokenizer + model directly instead.
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    return tokenizer, model


tokenizer, model = load_summarizer()

text_input = st.text_area("Enter text to summarize:", height=250, placeholder="Paste your text here...")

col1, col2 = st.columns(2)
with col1:
    max_len = st.slider("Max summary length (words, approx.)", 30, 200, 100, step=10)
with col2:
    min_len = st.slider("Min summary length (words, approx.)", 10, 100, 30, step=10)

if st.button("Summarize", type="primary"):
    # Requirement: handle empty input
    if not text_input or not text_input.strip():
        st.warning("⚠️ Please enter some text before summarizing.")
    else:
        word_count = len(text_input.split())
        if word_count < 20:
            st.warning("⚠️ Text is very short — please enter at least a paragraph for a meaningful summary.")
        else:
            with st.spinner("Generating summary..."):
                try:
                    inputs = tokenizer(
                        text_input,
                        return_tensors="pt",
                        truncation=True,
                        max_length=1024,
                    )
                    output_ids = model.generate(
                        **inputs,
                        max_length=max_len,
                        min_length=min_len,
                        do_sample=False,
                    )
                    summary = tokenizer.decode(output_ids[0], skip_special_tokens=True)

                    st.subheader("Summary")
                    st.success(summary)

                    st.caption(
                        f"Original: {word_count} words → Summary: {len(summary.split())} words "
                        f"({round((1 - len(summary.split()) / word_count) * 100)}% shorter)"
                    )
                except Exception as e:
                    st.error(f"Something went wrong while summarizing: {e}")

st.markdown("---")
st.caption("Model: sshleifer/distilbart-cnn-12-6 (Hugging Face transformers)")