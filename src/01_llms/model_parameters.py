from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm_client import get_llm
from utils.helpers import print_separator, print_title

# Parameter Demonstration
PARAMETER_DEMOS = [
    {
        "title": "Temperature",
        "description": (
            "Control Randomness. Lower values generate more deterministics responses, while higher values generate more creative responses."
        ),
        "params": {"temperature": 0.1},
        "prompt": "Suggest three AI startup ideas."
    },
    {
        "title": "Max Tokens",
        "description": (
            "Limits the maximum number of tokens the model can generate."
        ),
        "params": {"max_tokens": 50},
        "prompt": "Explain Langchain in beginner friendly way."
    },
    {
        "title": "Top-P",
        "description": (
            "Controls nucleuse sampling by selecting tokens from the most probable candidates."
        ),
        "params": {"top_p": 0.5},
        "prompt": "Suggest three AI startup ideas."
    },
    {
        "title": "Frequency Penalty",
        "description": (
            "Reduces repetition by discouraging the model from using the same words repeatedly."
        ),
        "params": {"frequency_penalty":1.2},
        "prompt": "Write a short paragraph about AI"
    },
    {
        "title": "Presence Penalty",
        "description": (
            "Encourages the model to introduce the new ideas and vocabs."
        ),
        "params": {"presence_penalty":1.2},
        "prompt": "Suggest future technologies for smart citites."
    },
    {
        "title": "Stop Sequence",
        "description": (
            "Stops text generation when a specified sequence is encountered."
        ),
        "params": {"stop":["4."]},
        "prompt": "Lsit five programming languages as numbered list."
    }
]

def main() -> None:
    """
    Demonstrate commonly used LLM parameters.
    """

    llm = get_llm()

    print_title("Common LLM parameters")

    for demo in PARAMETER_DEMOS:
        
        print(f"\n{demo["title"]}")
        print("-" * len(demo["title"]))
        print(demo["description"])

        response = llm.bind(**demo["params"]).invoke(demo["prompt"])

        print("\nResponse: \n")
        print(response.content)

        print_separator()


if __name__ == "__main__":
    main()