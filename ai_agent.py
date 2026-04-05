import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.agents import create_agent
from langchain_core.messages.ai import AIMessage
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()




def get_response_from_ai_agent(llm_id, query, allow_search, system_prompt, provider):
    if provider=="Groq":
        llm = ChatGroq(model=llm_id)
    else:
        llm = ChatOpenAI(model=llm_id)

    tools = TavilySearchResults(max_results=2) if allow_search else []
    agent = create_agent(
    model=llm,
    tools=[tools],
    system_prompt=SystemMessage(content=system_prompt)
    )
    state={"messages": query}
    response = agent.invoke(state)
    messages=response.get("messages")
    ai_messages = [message.content for message in messages if isinstance(message,AIMessage)]
    return ai_messages[-1]

