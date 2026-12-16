#a simple agent to calculate BMI of a person
from langgraph.graph import StateGraph,START,END
from typing import TypedDict
#define state
class BMIstate(TypedDict):
    weight_kg:float
    height_m:float
    bmi:float
    category:str
def cal_bmi(state:BMIstate):
 return {'bmi': state['weight_kg']/(state['height_m']*state['height_m'])}
#define your graph
graph=StateGraph(BMIstate)
#add nodes to your graph
graph.add_node('calculate_bmi',cal_bmi)
#add edges
graph.add_edge(START,'calculate_bmi')
#adding another node for telling the label
def label_it(state:BMIstate):
   category=""
   if(state['bmi']<18):
     category="underweight"
   elif(state['bmi']<25):
      category="normal"
   else:
      category="overweight"
   return {"category":category}
graph.add_node("label",label_it)
graph.add_edge("calculate_bmi","label")
graph.add_edge('label',END)
#compile the graph
workflow=graph.compile()

#calcualte the graph
intial_state={'weight_kg':62,'height_m':1.77}
final_state=workflow.invoke(intial_state)
print(final_state)
