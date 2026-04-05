from pydantic import BaseModel
from typing import List
from fastapi import FastAPI
from ai_agent import get_response_from_ai_agent


class RequestState(BaseModel):
    model_name: str
    model_provider:str
    system_prompt:str
    messages:List[str]
    allow_search:bool


ALLOWED_MODELS=["gpt-4o-mini","llama-3.3-70b-versatile","whisper-large-v3"]
app=FastAPI(title="Chat bot Agent")


@app.post("/chat")
def chat_endpoint(request: RequestState):
    if request.model_name not in ALLOWED_MODELS:
        return {"error":"Invalid model name"}
    
    llm_id = request.model_name
    query = request.messages
    allow_search = request.allow_search
    system_prompt = request.system_prompt
    provider = request.model_provider
    
    response = get_response_from_ai_agent(llm_id, query, allow_search, system_prompt, provider)
    return response


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)