# services/agent/graph.py
from langgraph.graph import StateGraph, END
from services.agent.state import AnalystState
from services.agent.nodes import retrieve_context_node, risk_analysis_node, reporting_alert_node, archive_node
from core.logger import log

def should_alert(state: AnalystState) -> str:
    """Evaluates the risk score to determine the next node."""
    if state.get("risk_score", 0) > 75:
        return "alert"
    return "archive"

def build_analyst_graph():
    log.info("Compiling LangGraph Cognitive Workflow...")
    workflow = StateGraph(AnalystState)
    
    # 1. Register all 4 structural nodes
    workflow.add_node("contextualize", retrieve_context_node)
    workflow.add_node("analyze_risk", risk_analysis_node)
    workflow.add_node("alert", reporting_alert_node)
    workflow.add_node("archive", archive_node)
    
    # 2. Set entry flow rules
    workflow.set_entry_point("contextualize")
    workflow.add_edge("contextualize", "analyze_risk")
    
    # 3. Define the conditional branch point
    workflow.add_conditional_edges(
        "analyze_risk",
        should_alert,
        {
            "alert": "alert",
            "archive": "archive"
        }
    )
    
    # 4. CRUCIAL JUMP: Connect alert directly to archive so data is always saved
    workflow.add_edge("alert", "archive")
    workflow.add_edge("archive", END)
    
    return workflow.compile()

agent_app = build_analyst_graph()