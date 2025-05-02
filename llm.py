import os
from azure.ai.inference import ChatCompletionsClient
from azure.core.credentials import AzureKeyCredential
from azure.ai.inference.models import SystemMessage, UserMessage, AssistantMessage

AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_KEY = os.getenv("AZURE_OPENAI_KEY")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")

def generate_response(prompt: str, conversation_history: list = None) -> str:
    """
    Send prompt and history to Azure OpenAI (Chat) and return the generated response text.
    """
    client = ChatCompletionsClient(
        endpoint=AZURE_OPENAI_ENDPOINT,
        credential=AzureKeyCredential(AZURE_OPENAI_KEY)
    )
    # initialize messages with a system prompt
    system_prompt = os.getenv("AZURE_SYSTEM_PROMPT", "You are a helpful assistant.")
    messages = [SystemMessage(content=system_prompt)]
    if conversation_history:
        for item in conversation_history:
            if item['speaker'] == 'user':
                messages.append(UserMessage(content=item['text']))
            else:
                messages.append(AssistantMessage(content=item['text']))
    # add latest user prompt
    messages.append(UserMessage(content=prompt))
    response = client.complete(
        messages=messages,
        model=AZURE_OPENAI_DEPLOYMENT,
        max_tokens=512,
        temperature=0.7
    )
    return response.choices[0].message.content
