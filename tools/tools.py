from langchain_community.tools import ShellTool
search_tool=ShellTool()
from langchain_core.tools import tool
res=search_tool.invoke('whoami')

print(res)

@tool
def multiply(a:int,b:int)->int:
    """Multiply 2 noumbers"""
    return a*b

res=multiply.invoke({"a":1,"b":4})

print(res)
print(multiply.description)
 