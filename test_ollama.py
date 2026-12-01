from langchain_ollama import ChatOllama

#create Python to our local Ollama model
llm= ChatOllama(
    model="qwen2.5:3b",
    temperature=0.2
)

response = llm.invoke(
    "What is a multi-agent research assistant? "
    "Explain its five main agents briefly."
)

#display
print("\n===== QWEN AI RESPONSE =====\n")
print(response.content)