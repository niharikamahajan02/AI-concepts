
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

from langchain_core.tools import InjectedToolArg
from langchain_core.messages import HumanMessage, ToolMessage
from typing import Annotated
import os
from langchain_core.tools import tool
load_dotenv()
import json
YOUR_API_KEY = os.getenv("EXCHANGE_API_KEY")
import requests

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0
)

#exchnage rate api 
@tool
def get_conv_factor(base_currency:str,tar_curr:str)->float:
    """Fetches conversion factor between base and target currencies."""
    url=f"https://v6.exchangerate-api.com/v6/{YOUR_API_KEY}/pair/{base_currency}/{tar_curr}"
    res=requests.get(url)
    return res.json()

@tool
def convert(base_curr:int,conversion_factor:Annotated[float,InjectedToolArg])->float:
    """Calculates converted currency using the conversion factor."""
    return base_curr*conversion_factor



#ans=get_conv_factor.invoke({'base_currency':'USD', 'tar_curr':'INR'})
#conv_rate=ans["conversion_rate"]


llm_tool=llm.bind_tools([get_conv_factor,convert])

#val=convertion.invoke({'base_curr':34,'conversion_factor':conv_rate})
#print(a1)

msg = [
    HumanMessage(
        'what is the conversion factor between USD and INR '
        'and based on it can u convert 10 USD to INR'
    )
]

aimsg = llm_tool.invoke(msg)
msg.append(aimsg)

used_tools = aimsg.tool_calls

print(used_tools)

conversion_rate = None

while True:
    aimsg = llm_tool.invoke(msg)
    msg.append(aimsg)

    if not aimsg.tool_calls:      # no more tools needed, so this is the final answer
        break

    for tool_call in aimsg.tool_calls:
        print("Calling:", tool_call["name"], tool_call["args"])

        if tool_call["name"] == "get_conv_factor":
            result = get_conv_factor.invoke(tool_call["args"])
            conversion_rate = result["conversion_rate"]

        elif tool_call["name"] == "convert":
            args = {**tool_call["args"], "conversion_factor": conversion_rate}
            result = convert.invoke(args)

        msg.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))

print(aimsg.text)