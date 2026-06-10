# 6-1) 사전 준비
# 교재는 Gemini API 사용 → 로컬 Gemma4 (Ollama)로 대체

# ── 패키지 확인 ───────────────────────────────────────────────
# pip install langchain-ollama  (이미 설치됨)

from langchain_ollama import ChatOllama

# ── 모델 초기화 ───────────────────────────────────────────────
# 교재의 genai.Client() + "gemini-2.5-flash" 역할을 ChatOllama가 대신함
llm = ChatOllama(
    model="gemma4:e4b",
    temperature=0.1,
)

# ── API 호출로 동작 확인 ───────────────────────────────────────
# 교재 4) API 호출로 동작 확인 섹션과 동일한 목적
response = llm.invoke("랭체인과 랭그래프의 관계를 설명해줘")
print("=== gemma4:e4b 응답 ===")
print(response.content)

# ── 모델명만 바꿔도 동일하게 동작 ───────────────────────────────
# 교재 포인트: model 파라미터 하나만 바꾸면 다른 모델 사용 가능
# llm2 = ChatOllama(model="llama3.2:latest", temperature=0.1)
