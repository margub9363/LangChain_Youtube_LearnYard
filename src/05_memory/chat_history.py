from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import AIMessage, HumanMessage

from utils.helpers import print_separator, print_title

def main():
    print_title("Chat Message History")

    chat_history = InMemoryChatMessageHistory()

    chat_history.add_message(
        HumanMessage(content = "What is LangChain?")
    )
    chat_history.add_message(
       AIMessage(content = "LangChain is an open-source framework (available in Python and JavaScript/TypeScript) that helps developers build applications powered by large language models (LLMs) and AI agents. Instead of wiring raw model APIs, external data, and custom logic together from scratch, LangChain gives you standardized building blocks to connect models to real-world tools and workflows.")
    )
    chat_history.add_message(
        HumanMessage(content = "What is Prompt Templates?")
    )
    chat_history.add_message(
       AIMessage(content = "A prompt template is a reusable, fill-in-the-blank structure for instructing an AI model, using placeholders (variables) that get swapped out with dynamic data before the prompt is sent. Think of it like an email template or merge fields: the rules, tone, and formatting stay fixed, while details like a topic, customer name, or document change every run.")
    )

    print("Conversation History:\n")
    
    for index,message in enumerate(chat_history.messages, start=1):
        print(f"Message {index}")
        print(f"Type    :{message.type}")
        print(f"Content : {message.content}")
        print_separator()


if __name__=="__main__":
    main()