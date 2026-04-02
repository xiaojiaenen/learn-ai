from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os



@tool
def get_weather(city:str):
    """通过城市获取天气"""
    return f"{city}的天气是晴天下雨"

load_dotenv()
llm=ChatOpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    model=os.getenv("OPENAI_MODEL"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    temperature=0.9,
    max_tokens=1024,
    streaming=True
)

def main():

    agent=create_agent(
        model=llm,
        system_prompt="你是一个拥有十年经验的架构师程序员，用户提出的任何问题，你都可以用浅显易懂的语言来回答",
        tools=[get_weather]
    )

    response=agent.invoke({"messages":[{"role": "user", "content": "今天郑州天气"}]})
    print(response)

if __name__ == '__main__':
    main()
