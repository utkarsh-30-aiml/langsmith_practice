import os
import requests
from dotenv import load_dotenv

from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent

# Load environment variables
load_dotenv()

# LangSmith Project
os.environ["LANGSMITH_PROJECT"] = "react-agent-demo"

# Search Tool
search_tool = DuckDuckGoSearchRun()


@tool
def get_weather_data(city: str) -> str:
    """
    Get current weather data for a city.
    """

    url = (
        f"https://api.weatherstack.com/current"
        f"?access_key=YOUR_WEATHERSTACK_API_KEY"
        f"&query={city}"
    )

    response = requests.get(url)

    return str(response.json())


# Local Ollama Model
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

# Create ReAct Agent
agent = create_react_agent(
    model=llm,
    tools=[search_tool, get_weather_data]
)

# Run Agent
response = agent.invoke(
    {
        "messages": [
            (
                "human",
                "What is birth place of Kalpana Chawla and its current temperature?"
            )
        ]
    }
)

# Print full response
print(response)

# Print final AI message only
print("\nFinal Answer:")
print(response["messages"][-1].content)