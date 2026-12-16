from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_classic.memory import ConversationTokenBufferMemory

from llm_client import get_llm
from utils.helpers import print_separator, print_title

def main():
    print_title("Conversation  Token Buffer Memory")
    llm = get_llm()
    memory =  ConversationTokenBufferMemory(
        llm= llm,
        max_token_limit=100,
        return_messages=True
    )

    conversations = [
        ("Hi!","Hello"),
        ("My name is Vikash.","Nice to meet you, Vikash"),
        ("I am learning Langchain","Great Choice"),
        ("Can Expalin Prompt Engineering?", "Prompt engineering is the practice of writing clear, structured instructions to guide generative AI models so they give you the exact output you want. Think of it like giving a coworker clear directions instead of a vague one-liner."),
        ("What is RAG","RAG combines retreival with generations."),
        ("What are AI agents?","AI Agents can plan, reason, and use tools.")
    ]

    for human,ai in conversations:
        memory.save_context(
            {
                "input": human
            },
            {
            "output": ai
            }
        )


    history = memory.load_memory_variables({})
    print("Conversation Stored in Memory:\n")
    
    for index,message in enumerate(history["history"], start=1):
        print(f"Message {index}")
        print(f"Type    :{message.type}")
        print(f"Content : {message.content}")
        print_separator()


if __name__=="__main__":
    main()