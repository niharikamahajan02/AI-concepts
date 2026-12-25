
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.tools import tool
load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0
)

@tool
def multiply(a:int,b:int)->int:
    """return product of 2 numbers"""
    return a*b

print(multiply.invoke({'a':3,'b':4}))

llm_with_tools=llm.bind_tools([multiply])

#not all lmms work with tool binidng 

a1=llm_with_tools.invoke('how are you')
a2=llm_with_tools.invoke('whats 3 multiplied by 10 ')
#LLM WOULD NOT ACTUALLY RUN TOOL , IT WPULD RETURN NAME, ARGS OF TOOL ON;Y

#print(a1)
#print(a2)
ar=a2.tool_calls[0]['args']
ans=multiply.invoke(ar)
print(ans)              