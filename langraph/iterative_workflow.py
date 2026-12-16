from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Literal
from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

# --- Essay input ---
essay = """The Impact of Social Media on Society

Social media has revolutionized the way we communicate, interact, and share information. Platforms like Facebook, Twitter, Instagram, and LinkedIn have become an integral part of our daily lives. While social media has numerous benefits, it also has significant impacts on society, both positive and negative.

On the positive side, social media has made it easier for people to connect with each other, regardless of geographical distance. It has enabled businesses to reach a wider audience, facilitated online learning, and provided a platform for people to express themselves. Social media has also played a crucial role in social movements, allowing people to raise awareness about important issues and mobilize support.

However, excessive social media use can lead to negative effects on mental health, such as anxiety, depression, and loneliness. Cyberbullying, online harassment, and the spread of misinformation are also significant concerns. Moreover, social media addiction can lead to decreased productivity, increased stress, and a decline in face-to-face communication skills.

To maximize the benefits of social media while minimizing its negative impacts, it's essential to use these platforms responsibly. This includes setting boundaries, being mindful of online content, and engaging in offline activities. By being aware of the potential risks and taking steps to mitigate them, we can harness the power of social media to build stronger, more connected communities.

In conclusion, social media is a double-edged sword that can have both positive and negative impacts on society. While it offers numerous benefits, it also poses significant challenges. By using social media responsibly and being aware of its potential risks, we can create a more connected, informed, and compassionate world.
"""

# --- Load environment ---
load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")
model=ChatGoogleGenerativeAI(model="gemini-2.5-flash",google_api_key=google_api_key)

# --- Evaluation Model Schema ---
class EvaluateParams(BaseModel):
    language_quality: int = Field(description="score out of 10", ge=0, le=10)
    analysis_quality: int = Field(description="score out of 10", ge=0, le=10)
    thought_quality: int = Field(description="score out of 10", ge=0, le=10)

evaluate_model = model.with_structured_output(EvaluateParams)

# --- Define State ---
class State(TypedDict):
    essay: str
    language_quality: int
    analysis_quality: int
    thought_quality: int
    iteration: int

graph = StateGraph(State)

# --- Evaluation Node ---
def evaluate(curstate: State):
    """Evaluate the essay and update scores."""
    eval_prompt = (
        f"Evaluate the following essay and rate it (0–10) on:\n"
        f"1. Language Quality\n2. Analysis Quality\n3. Thought Quality.\n\n"
        f"Essay:\n{curstate['essay']}"
    )
    result = evaluate_model.invoke(eval_prompt)

    print(f"\n📊 Evaluation: L={result.language_quality}, A={result.analysis_quality}, T={result.thought_quality}")

    # Update state with scores
    return {
        "language_quality": result.language_quality,
        "analysis_quality": result.analysis_quality,
        "thought_quality": result.thought_quality,
    }

# --- Improvement Node ---
class Essay(BaseModel):
    essay: str = Field(description="improved essay")

improved_model = model.with_structured_output(Essay)

def needs_improvement(curstate: State):
    """Improve the essay based on feedback."""
    prompt = (
        f"You are an essay improvement model. The current essay scores are:\n"
        f"- Language: {curstate['language_quality']}/10\n"
        f"- Analysis: {curstate['analysis_quality']}/10\n"
        f"- Thought: {curstate['thought_quality']}/10\n\n"
        f"Improve the essay to raise overall quality while keeping the same meaning:\n\n"
        f"{curstate['essay']}"
    )
    improved = improved_model.invoke(prompt)
    print("\n📝 Essay improved.\n")
    return {"essay": improved.essay, "iteration": curstate["iteration"] + 1}

# --- Approved Node ---
def approved(curstate: State):
    """Final approval node."""
    print("\n✅ Essay approved successfully!")
    return curstate

# --- Add Nodes ---
graph.add_node("evaluate", evaluate)
graph.add_node("needs_improvement", needs_improvement)
graph.add_node("approved", approved)

# --- Conditional routing logic ---
def decide_next(curstate: State) -> Literal["approved", "needs_improvement"]:
    total = curstate["language_quality"] + curstate["analysis_quality"] + curstate["thought_quality"]
    if total >= 24 or curstate["iteration"] >= 2:
        return "approved"
    else:
        return "needs_improvement"

# --- Add conditional edges ---
graph.add_conditional_edges("evaluate", decide_next)

# --- Add standard edges ---
graph.add_edge("needs_improvement", "evaluate")
graph.add_edge("approved", END)
graph.add_edge(START, "evaluate")

# --- Compile ---
workflow = graph.compile()

# --- Initial State ---
initial_state: State = {
    "essay": essay,
    "language_quality": 0,
    "analysis_quality": 0,
    "thought_quality": 0,
    "iteration": 0
}

# --- Run ---
final_state = workflow.invoke(initial_state)
print("\n🏁 Final State:\n", final_state)
