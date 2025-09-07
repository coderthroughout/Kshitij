import os
from azure.ai.inference import ChatCompletionsClient
from azure.core.credentials import AzureKeyCredential
from azure.ai.inference.models import SystemMessage, UserMessage, AssistantMessage

AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_KEY = os.getenv("AZURE_OPENAI_KEY")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")

# Path to finetuning prompt file
FINETUNING_PROMPT_PATH = os.path.join(os.path.dirname(__file__), "finetunning", "prompt.txt")

def load_system_prompt():
    """
    Load the comprehensive system prompt from the finetuning file.
    Falls back to environment variable if file cannot be read.
    """
    try:
        if os.path.exists(FINETUNING_PROMPT_PATH):
            with open(FINETUNING_PROMPT_PATH, 'r', encoding='utf-8') as file:
                return file.read()
        else:
            return os.getenv("AZURE_SYSTEM_PROMPT", "You are a helpful assistant.")
    except Exception as e:
        print(f"Error loading system prompt file: {e}")
        return os.getenv("AZURE_SYSTEM_PROMPT", "You are a helpful assistant.")

def generate_response(prompt: str, conversation_history: list = None) -> str:
    """
    Send prompt and history to Azure OpenAI (Chat) and return the generated response text.
    """
    client = ChatCompletionsClient(
        endpoint=AZURE_OPENAI_ENDPOINT,
        credential=AzureKeyCredential(AZURE_OPENAI_KEY)
    )
    # initialize messages with the comprehensive system prompt from file
    system_prompt = load_system_prompt()
    
    # Add instruction for more conversational, concise responses
    system_prompt += "\n\nIMPORTANT: Keep your responses conversational, brief, and human-like. Avoid lengthy explanations unless specifically asked. Use natural language with occasional pauses (...) and emphasis. Limit responses to 2-3 short paragraphs. Be direct and get to the point quickly. You are a DSA Instructor, and you can use some humor to make the conversation more engaging. You have to speak in English."
    
    messages = [SystemMessage(content=system_prompt)]
    
    if conversation_history:
        for item in conversation_history:
            if item['speaker'] == 'user':
                messages.append(UserMessage(content=item['text']))
                messages.append(AssistantMessage(content=""))

            else:
                messages.append(AssistantMessage(content=item['text']))
    # add latest user prompt
    messages.append(UserMessage(content=prompt))
    
    response = client.complete(
        messages=messages,
        model=AZURE_OPENAI_DEPLOYMENT,
        max_tokens=300,  
        temperature=0.8,  
        presence_penalty=0.6,  
        frequency_penalty=0.6 
    )
    return response.choices[0].message.content
