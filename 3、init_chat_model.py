from httpx import stream
from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse
from langchain.agents.structured_output import ToolStrategy, ProviderStrategy
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langchain.agents import create_agent
from dotenv import load_dotenv
import os

from pydantic import BaseModel


class CityWeather(BaseModel):
    city: str
    weather: str


@tool
def get_weather(city:str):
    """通过城市获取天气"""
    return f"{city}的天气是晴天却在下雨"

load_dotenv()

basic_model = init_chat_model(
    model=os.getenv("OPENAI_MODEL"),
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    streaming=True
)

advanced_model = init_chat_model(
    model=os.getenv("DEEPSEEK_MODEL"),
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
    streaming=True
)

@wrap_model_call
def dynamic_model_selection(request:ModelRequest, handler)->ModelResponse:
    message_count=len(request.messages)
    if message_count<10:
        model=advanced_model
    else:
        model=basic_model
    return handler(request.override(model=model))

def main():

    agent=create_agent(
        model=basic_model,
        system_prompt="你是一个拥有十年经验的架构师程序员，用户提出的任何问题，你都可以用浅显易懂的语言来回答",
        tools=[get_weather],
        middleware=[dynamic_model_selection],
        response_format=CityWeather
    )

    response=agent.invoke({"messages":[{"role": "user", "content": "今天郑州的天气如何？"}]})
    print(response)

if __name__ == '__main__':
    main()
