"""Section 12.3: the "visiting card" that an A2A agent publishes at /.well-known/agent-card.json.   pip install a2a-sdk"""
from a2a.types import AgentCard, AgentSkill
from google.protobuf.json_format import MessageToJson, ParseDict
CARD = {"name": "Marina billing agent", "description": "Answers questions about invoices issued by Marina Rubber Works, and issues corrected invoices.", "version": "1.2.0",
        "supportedInterfaces": [{"url": "https://agents.example.com/billing", "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}],
        "capabilities": {"streaming": False}, "defaultInputModes": ["application/json"], "defaultOutputModes": ["application/json"],
        "skills": [{"id": "correct-invoice", "name": "Correct an invoice", "description": "Reissues an invoice after a quantity or price query.", "tags": ["billing"], "examples": ["MRW-118 bills 1,500 seals, but 1,450 were received."]}]}
card = ParseDict(CARD, AgentCard()); print(MessageToJson(card)); print("valid card with", len(card.skills), "skill")
