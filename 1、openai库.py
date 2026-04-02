from dotenv import load_dotenv
import os
from openai import OpenAI

load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")
BASE_URL = os.getenv("OPENAI_BASE_URL")
MODEL = os.getenv("OPENAI_MODEL")


def openai_chat(messages):
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    completion = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": messages}
        ],
        stream=True
    )
    for chunk in completion:
        content=chunk.choices[0].delta.content
        if content is None:
            print("------")
            print(chunk.choices[0].finish_reason)
            print("------")

            continue
        print(content, end="",flush=True)


if __name__ == "__main__":
    openai_chat("你是谁")
