import os

import os, requests
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain.agents import create_agent

from langchain.tools import tool
from langchain_classic.agents import create_react_agent, AgentExecutor,create_tool_calling_agent
from langchain_community.tools.tavily_search import TavilySearchResults
from langsmith import Client
from langchain_core.prompts import ChatPromptTemplate


from langsmith import Client



load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
OPENROUTER_API_KEY=os.getenv("OPENROUTER_API_KEY")
GROQ_API_KEY=os.getenv("GROQ_API_KEY")
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY")
MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", 'groq')

search_tool = TavilySearchResults(max_results=2)

def get_llm():
    if MODEL_PROVIDER == "groq":
        return ChatGroq(model="openai/gpt-oss-20b", temperature=0)
    elif MODEL_PROVIDER == "open_router":
        return ChatOpenAI(model="nvidia/nemotron-3.5-lightning:free", api_key=OPENROUTER_API_KEY, base_url="https://openrouter.ai/api/v1/", temperature=0)

@tool
def get_weather_info(city: str):
    """Fetch current weather information for a city."""  # It is a docstring
    try:
        url = f'https://api.openweathermap.org/data/2.5/weather?q={city}&appid={WEATHER_API_KEY}&units=metric'
        res = requests.get(url)

        data = res.json()

        return f"City: {city}\nWeather: {data['main']['temp']}\nFeels Like: {data['main']['feels_like']}\nHumidity: {data['main']['humidity']}"

    except Exception as e:
        print(e)

llm = get_llm()
tools = [search_tool,get_weather_info]

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Use the available tools when needed."),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

agent = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)

agent_executer = AgentExecutor(agent=agent, tools=tools, verbose=True)

user_input = input("Whats on you mind? Ask a question and I will answer it....\n")


      
response = agent_executer.invoke({"input": (user_input)})
print(response)



