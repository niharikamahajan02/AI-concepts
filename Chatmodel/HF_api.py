from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
   
    max_new_tokens=256,
    temperature=0.1
)


model=ChatHuggingFace(llm=llm)

res=model.invoke("what is capital of india")

print(res.content)