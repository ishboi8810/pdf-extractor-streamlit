import io

import streamlit as st
from pypdf import PdfReader

from openai import OpenAI
from openai import AuthenticationError, RateLimitError, APIError


# ---------- Helper: call OpenAI ----------
def call_openai(api_key: str, system_prompt: str, user_prompt: str):
    """
    Sends a chat completion request to OpenAI and
    returns (answer_text, error_message).
    If something goes wrong, answer_text will be None and error_message will be a string.
    """
    client = OpenAI(api_key=api_key)

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",   # change model here if you want
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
        )
        return response.choices[0].message.content.strip(), None

    except AuthenticationError:
        return None, (
            "Authentication failed. Check that your **OpenAI API key** is correct "
            "and belongs to the API (not your ChatGPT password)."
        )
    except RateLimitError:
        return None, (
            "You’ve hit a **rate limit or quota limit** on your OpenAI account. "
            "Check your usage and billing on the OpenAI dashboard."
        )
    except APIError as e:
        return None, f"OpenAI API error: {e}"
    except Exception as e:
        return None, f"Unexpected error: {e}"


# ---------- Streamlit UI ----------
st.set_page_config(page_title="Simple PDF Text Extractor", layout="wide")

st.title("Simple PDF Text Extractor")
st.caption(
    "Upload a PDF, download the extracted text, and use AI (via OpenAI) "
    "to summarise it and ask questions."
)

uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file is None:
    st.info("👆 Upload a PDF to get started.")
else:
    # ----- Extract text from PDF -----
    pdf_bytes = uploaded_file.read()
    reader = PdfReader(io.BytesIO(pdf_bytes))

    pages = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            txt = page.extract_text() or ""
        except Exception as e:
            txt = f"[Error extracting page {i}: {e}]"
        pages.append(txt)

    full_text = "\n\n".join(pages)

    st.subheader(f"Extracted text ({len(reader.pages)} pages)")
    st.text_area("Text", full_text, height=400)

    st.caption(f"File: {uploaded_file.name} — Size: {len(pdf_bytes):,} bytes")

    # ----- ✅ Download button for extracted text -----
    st.download_button(
        label="Download extracted text (.txt)",
        data=full_text.encode("utf-8"),
        file_name=uploaded_file.name.replace(".pdf", "") + "_extracted.txt",
        mime="text/plain",
    )

    st.divider()

    # ----- 🤖 AI: summarise + Q&A -----
    st.subheader("AI tools: summarise & ask questions")

    st.markdown(
        "To use the AI features, provide an **OpenAI API key** "
        "(from https://platform.openai.com/). "
        "The key is used only locally on your machine."
    )

    api_key = st.text_input("OpenAI API key", type="password")

    if not api_key:
        st.info("Enter your OpenAI API key above to enable AI summarisation and Q&A.")
    else:
        # To avoid sending HUGE texts, truncate to first N characters
        MAX_CHARS = 12000
        truncated_text = full_text[:MAX_CHARS]

        # --- AI summary ---
        if st.button("Generate AI summary"):
            with st.spinner("Summarising the document with AI..."):
                system_prompt = (
                    "You are an assistant that summarises PDF documents. "
                    "Write a clear, concise summary in bullet points, then a short "
                    "explanation in simple language."
                )
                user_prompt = (
                    "Here is the extracted text from a PDF document. "
                    "Summarise it and explain the main points clearly:\n\n"
                    + truncated_text
                )
                summary, err = call_openai(api_key, system_prompt, user_prompt)

            if err:
                st.error(err)
            else:
                st.markdown("### AI Summary")
                st.write(summary)

        st.markdown("---")

        # --- AI Q&A about the PDF ---
        question = st.text_input("Ask a question about this PDF")

        if st.button("Ask AI about the document"):
            if not question.strip():
                st.warning("Type a question first.")
            else:
                with st.spinner("Thinking..."):
                    system_prompt = (
                        "You are an assistant that answers questions about a PDF "
                        "document. Base your answer ONLY on the provided text. "
                        "If the answer is not in the text, say you are not sure."
                    )
                    user_prompt = (
                        "Here is the extracted text from the PDF:\n\n"
                        + truncated_text
                        + "\n\nNow answer this question about it:\n"
                        + question
                    )
                    answer, err = call_openai(api_key, system_prompt, user_prompt)

                if err:
                    st.error(err)
                else:
                    st.markdown("### AI Answer")
                    st.write(answer)
