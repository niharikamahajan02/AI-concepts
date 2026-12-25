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
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_classic import hub
from langchain_classic.agents import create_react_agent, AgentExecutor

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0
)

#CALL TOOL
search_tool=DuckDuckGoSearchRun()
res=search_tool.invoke("top news in india today")

print(res)

#STEP2: PULL REACT PROMPT FROMLANGCHIAN  HUB
from langsmith import Client

client = Client()
prompt = client.pull_prompt(
    "hwchase17/react",
    dangerously_pull_public_prompt=True,
)

#STEP3: CREATE AGENT AND EXECUTOR
agent = create_react_agent(llm=llm, tools=[search_tool], prompt=prompt)
agent_executor = AgentExecutor( #its a runnable
    agent=agent,
    tools=[search_tool],
    verbose=True, #whatever gaent is thinking will be shown in console
    handle_parsing_errors=True,
)

#step 5 : invoke
res=agent_executor.invoke({"input":"3 ways to reavh goa from delhi"})
print(res)