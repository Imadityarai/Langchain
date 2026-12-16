from langgraph.graph import StateGraph,START,END
from typing import TypedDict
from langchain_google_genai import ChatGoogleGenerativeAI
import os 
from dotenv import load_dotenv
load_dotenv()
google_api_key=os.getenv('GOOGLE_API_KEY')
model=ChatGoogleGenerativeAI(model="gemini-2.5-flash",google_api_key=google_api_key)
class state(TypedDict):
    question:str
    answer:str
graph=StateGraph(state)
cur_state=state()
def call(cur_state:state):
 prompt=f"answer the question which is {cur_state['question']}"
 return {"answer":model.invoke(prompt).content}
graph.add_node("ask",call)
graph.add_edge(START,"ask")
graph.add_edge("ask",END)
workflow=graph.compile()

intial_state=state()
intial_state={"question":"tell me the distance of earth from the moon"}
final_state=workflow.invoke(intial_state)
print(final_state)