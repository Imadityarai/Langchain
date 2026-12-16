from langgraph.graph import StateGraph,START,END
from typing import TypedDict,Annotated
from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv
from pydantic import BaseModel,Field
import operator

load_dotenv()
google_api_key=os.getenv('GOOGLE_API_KEY')
model=ChatGoogleGenerativeAI(model="gemini-2.5-flash",google_api_key=google_api_key)

class EvaluationSchema(BaseModel):
    feedback:str=Field(description='Detailed Feedback for the score')
    score:int=Field(description="Score out of 10",ge=0,le=10)
structured_model=model.with_structured_output(EvaluationSchema)
essay=""" The Impact of Social Media on Society

Social media has revolutionized the way we communicate, interact, and share information. Platforms like Facebook, Twitter, Instagram, and LinkedIn have become an integral part of our daily lives. While social media has numerous benefits, it also has significant impacts on society, both positive and negative.

On the positive side, social media has made it easier for people to connect with each other, regardless of geographical distance. It has enabled businesses to reach a wider audience, facilitated online learning, and provided a platform for people to express themselves. Social media has also played a crucial role in social movements, allowing people to raise awareness about important issues and mobilize support.

However, excessive social media use can lead to negative effects on mental health, such as anxiety, depression, and loneliness. Cyberbullying, online harassment, and the spread of misinformation are also significant concerns. Moreover, social media addiction can lead to decreased productivity, increased stress, and a decline in face-to-face communication skills.

To maximize the benefits of social media while minimizing its negative impacts, it's essential to use these platforms responsibly. This includes setting boundaries, being mindful of online content, and engaging in offline activities. By being aware of the potential risks and taking steps to mitigate them, we can harness the power of social media to build stronger, more connected communities.

In conclusion, social media is a double-edged sword that can have both positive and negative impacts on society. While it offers numerous benefits, it also poses significant challenges. By using social media responsibly and being aware of its potential risks, we can create a more connected, informed, and compassionate world. """

prompt=f"evaluate the language quality of the following essay and provide a feedback and assign a score out of 10.the essay is {essay}"
class UPSCstate(TypedDict):
    essay:str
    language_feedback:str
    analysis_feedback:str
    clarity_feedback:str
    overall_feedback:str
    individual_score:Annotated[list[int],operator.add]
    average_score:float
graph=StateGraph(UPSCstate)
def evaluate_language(state:UPSCstate):
    promptl=f"evaluate the language quality of the following essay and provide a feedback and assign a score out of 10.the essay is {state['essay']}"
    response=structured_model.invoke(promptl)
    return {"language_feedback":response.feedback,"individual_score":[response.score]}
def evaluate_analysis(state:UPSCstate):
    prompta=f"evaluate the depth of analysis of the following essay and provide a feedback and assign a score out of 10.the essay is {state['essay']}"
    response=structured_model.invoke(prompta)
    return {"analysis_feedback":response.feedback,"individual_score":[response.score]}
def evaluate_thought(state:UPSCstate):
    promptt=f"evaluate the depth of thought of the following essay and provide a feedback and assign a score out of 10.the essay is {state['essay']}"
    response=structured_model.invoke(promptt)
    return {"clarity_feedback":response.feedback,"individual_score":[response.score]}
graph.add_node('evaluate_language',evaluate_language)
graph.add_node('evaluate_analysis',evaluate_analysis)
graph.add_node('evaluate_thought',evaluate_thought)

graph.add_edge(START,'evaluate_language')
graph.add_edge(START,'evaluate_analysis')
graph.add_edge(START,'evaluate_thought')

def evaluate_final(state:UPSCstate):
    promptf=f"for the {essay} the language feedback is this {state['language_feedback']},the analysis feedback is {state['analysis_feedback']} and the clarity feedback is {state['clarity_feedback']} so now provide me a overall feedback considering them"
    response=structured_model.invoke(promptf)
    score = sum(state['individual_score']) / len(state['individual_score'])
    return {"overall_feedback":response.feedback,"average_score":score}


graph.add_node("final_summary",evaluate_final)
graph.add_edge('evaluate_language',"final_summary")
graph.add_edge('evaluate_analysis',"final_summary")
graph.add_edge('evaluate_thought',"final_summary")


graph.add_edge("final_summary",END)
workflow=graph.compile()

inital_state=UPSCstate()
inital_state['essay']=essay
final_state=workflow.invoke(inital_state)
print(final_state)