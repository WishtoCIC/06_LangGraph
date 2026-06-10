import streamlit as st
import time
from pathlib import Path
from dotenv import dotenv_values

from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

# .env 파일에서 직접 읽기 (절대 경로 사용)
_env = dotenv_values("/Users/user/00_AI_WORKS/021_랭체인랭그래프/practice/.env")
OPENAI_API_KEY = _env.get("OPENAI_API_KEY")
OLLAMA_MODEL = "gemma4:e4b"

st.set_page_config(page_title="GPT vs Gemma4 비교", layout="wide")
st.title("🤖 GPT vs Gemma4 모델 비교")
st.caption("같은 질문을 두 모델에 동시에 던져 응답 내용과 속도를 비교합니다.")

# ── 사이드바 설정 ─────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ 설정")
    gpt_model = st.selectbox("GPT 모델", ["gpt-4o-mini", "gpt-4o"])
    temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.1,
                            help="높을수록 창의적, 낮을수록 일관된 답변")
    st.divider()
    st.info(f"🖥️ 로컬 모델: `{OLLAMA_MODEL}`\nOllama 실행 중이어야 합니다.")

# ── 질문 입력 ─────────────────────────────────────────────────
question = st.text_area(
    "질문 입력",
    placeholder="예: 양자컴퓨터를 초등학생도 이해할 수 있게 설명해줘",
    height=120,
)

if st.button("▶ 비교 실행", type="primary", use_container_width=True):
    if not question.strip():
        st.warning("질문을 입력해주세요.")
        st.stop()

    llm_gpt = ChatOpenAI(model=gpt_model, temperature=temperature,
                         streaming=True, api_key=OPENAI_API_KEY)
    llm_ollama = ChatOllama(model=OLLAMA_MODEL, temperature=temperature)

    col1, col2 = st.columns(2)
    elapsed_gpt = elapsed_ollama = 0.0

    with col1:
        st.subheader(f"🟢 {gpt_model} (OpenAI)")
        start = time.time()
        try:
            gpt_text = st.write_stream(llm_gpt.stream(question))
            elapsed_gpt = time.time() - start
            st.caption(f"⏱ 응답 시간: **{elapsed_gpt:.1f}초**")
        except Exception as e:
            st.error(f"GPT 오류: {e}")

    with col2:
        st.subheader(f"🔵 {OLLAMA_MODEL} (로컬)")
        start = time.time()
        try:
            ollama_text = st.write_stream(llm_ollama.stream(question))
            elapsed_ollama = time.time() - start
            st.caption(f"⏱ 응답 시간: **{elapsed_ollama:.1f}초**")
        except Exception as e:
            st.error(f"Gemma4 오류: {e}")

    # ── 비교 요약 ─────────────────────────────────────────────
    if elapsed_gpt > 0 and elapsed_ollama > 0:
        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("GPT 응답 시간", f"{elapsed_gpt:.1f}초")
        m2.metric("Gemma4 응답 시간", f"{elapsed_ollama:.1f}초")
        faster = gpt_model if elapsed_gpt < elapsed_ollama else "Gemma4"
        diff = abs(elapsed_gpt - elapsed_ollama)
        m3.metric("속도 차이", f"{diff:.1f}초", f"{faster}가 빠름")
