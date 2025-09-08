# -*- coding: utf-8 -*-
# USAGE: python3 qwen_coder_vllm_client.py

from openai import OpenAI


openai_api_key = "token-kcgyrk"
openai_api_base = "http://localhost:8000/v1"


def chat_completion(prompt, model="Qwen/Qwen3-Coder-30B-A3B-Instruct"):
    client = OpenAI(
        api_key=openai_api_key,
        base_url=openai_api_base,
    )

    chat_response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": prompt},
        ]
    )

    return chat_response


if __name__ == "__main__":
    response = chat_completion(prompt="什么是大模型？")
    content = response.choices[0].message.content
    print(content)
