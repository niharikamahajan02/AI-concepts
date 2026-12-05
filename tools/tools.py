from langchain_community.tools import ShellTool
from langchain.tools import StructuredTool
from pydantic import BaseModel, Field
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

class MultiplyInput(BaseModel):
    a: int = Field(required=True, description="The first number to add")
    b: int = Field(required=True, description="The second number to add")


def multiply_func(a: int, b: int) -> int:
    return a * b

multiply_tool = StructuredTool.from_function(
    func=multiply_func,
    name="multiply",
    description="Multiply two numbers",
    args_schema=MultiplyInput
)
result = multiply_tool.invoke({'a':3, 'b':3})

print(result)
print(multiply_tool.name)
print(multiply_tool.description)
print(multiply_tool.args)
