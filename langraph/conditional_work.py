from langgraph.graph import StateGraph,START,END
from typing import TypedDict,Literal
class state(TypedDict):
    a:float
    b:float
    c:float
    d:float
    x:float
    y:float
graph=StateGraph(state)
def showeqn(curstate:state):
    print(f"{curstate['a']}x^2+{curstate['b']}x+{curstate['c']}")
graph.add_node("show_eqn",showeqn)
graph.add_edge(START,"show_eqn")
def calculate_discriminant(curstate:state):
    d=curstate['b']*curstate['b']-4*curstate['a']*curstate['c']
    return {'d':d}
graph.add_node("calculate_discriminant",calculate_discriminant)
graph.add_edge("show_eqn","calculate_discriminant")

def no_roots(curstate:state):
    print("no roots exist")
def repeated_roots(curstate:state):
    x=-curstate['b']/(2*curstate['a'])
    return{'x':x,'y':x}
def real_roots(curstate:state):
  x=-(curstate['b']+curstate['d'])/(2*curstate['a'])
  y=-(curstate['b']-curstate['d'])/(2*curstate['a'])
  return{'x':x,'y':y}
graph.add_node("no_roots",no_roots)
graph.add_node("repeated_roots",repeated_roots)
graph.add_node("real_roots",real_roots)

def give_path(curstate:state)->Literal['no_roots','repeated_roots','real_roots']:
    if curstate['d']==0:
        return 'repeated_roots'
    elif curstate['d']>0:
        return 'real_roots'
    else:
        return 'no_roots'
graph.add_conditional_edges("calculate_discriminant",give_path)
graph.add_edge("no_roots",END)
graph.add_edge("repeated_roots",END)
graph.add_edge("real_roots",END)

inital_state=state()
inital_state['a']=1
inital_state['b']=2
inital_state['c']=1
workflow=graph.compile()
final_state=workflow.invoke(inital_state)
print(final_state)