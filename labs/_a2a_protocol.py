"""
Lightweight A2A (Agent-to-Agent) protocol implementation for labs.

Implements core A2A concepts:
  - Agent Cards: JSON describing agent capabilities (like /.well-known/agent.json)
  - Tasks: Units of work with lifecycle (submitted → working → completed/failed)
  - Artifacts: Results produced by agents
  - Agent Registry: Discovery of available agents by capability
  - A2AClient: HTTP client for remote A2A agent server

Local in-process classes (AgentRegistry, A2AAgent) are kept for backward
compatibility with barebone scripts.  Main lab scripts use A2AClient to
talk to the dockerized A2A server.
"""

import os
import uuid
import time
import requests as _requests
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable


# ── Agent Cards ──────────────────────────────────────────────────────────

@dataclass
class AgentCard:
    """A2A Agent Card — describes what an agent can do (like /.well-known/agent.json)."""
    name: str
    description: str
    capabilities: list[str]
    input_schema: dict = field(default_factory=dict)
    output_schema: dict = field(default_factory=dict)
    version: str = "1.0"
    agent_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])

    def to_dict(self) -> dict:
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "description": self.description,
            "capabilities": self.capabilities,
            "input_schema": self.input_schema,
            "output_schema": self.output_schema,
            "version": self.version,
        }

    def matches_capability(self, required: str) -> bool:
        """Check if this agent has a required capability (fuzzy match)."""
        required_lower = required.lower()
        return any(
            required_lower in cap.lower() or cap.lower() in required_lower
            for cap in self.capabilities
        )


# ── Task Lifecycle ───────────────────────────────────────────────────────

class TaskState(Enum):
    SUBMITTED = "submitted"
    WORKING = "working"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Artifact:
    """Result produced by an agent."""
    content: str
    artifact_type: str = "text"
    metadata: dict = field(default_factory=dict)


@dataclass
class Task:
    """A2A Task — unit of work with lifecycle tracking."""
    task_id: str
    input_text: str
    sender: str
    receiver: str
    state: TaskState = TaskState.SUBMITTED
    artifacts: list[Artifact] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    completed_at: float | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "input": self.input_text,
            "sender": self.sender,
            "receiver": self.receiver,
            "state": self.state.value,
            "artifacts": [{"content": a.content[:200], "type": a.artifact_type} for a in self.artifacts],
            "error": self.error,
            "elapsed_s": round(self.completed_at - self.created_at, 2) if self.completed_at else None,
        }


# ── A2A Agent Base ───────────────────────────────────────────────────────

class A2AAgent:
    """Base class for an A2A-protocol agent."""

    def __init__(self, card: AgentCard, handler: Callable[[Task], Artifact]):
        self.card = card
        self._handler = handler

    def process_task(self, task: Task) -> Task:
        """Execute a task through the A2A lifecycle."""
        task.state = TaskState.WORKING
        try:
            artifact = self._handler(task)
            task.artifacts.append(artifact)
            task.state = TaskState.COMPLETED
        except Exception as e:
            task.state = TaskState.FAILED
            task.error = str(e)
        task.completed_at = time.time()
        return task


# ── Agent Registry ───────────────────────────────────────────────────────

class AgentRegistry:
    """Discovery service for A2A agents — find agents by capability."""

    def __init__(self):
        self._agents: dict[str, A2AAgent] = {}

    def register(self, agent: A2AAgent):
        self._agents[agent.card.agent_id] = agent

    def discover(self, capability: str) -> list[A2AAgent]:
        """Find agents matching a required capability."""
        return [a for a in self._agents.values() if a.card.matches_capability(capability)]

    def discover_all(self) -> list[A2AAgent]:
        return list(self._agents.values())

    def get(self, agent_id: str) -> A2AAgent | None:
        return self._agents.get(agent_id)

    def list_cards(self) -> list[dict]:
        return [a.card.to_dict() for a in self._agents.values()]


# ── Task Router ──────────────────────────────────────────────────────────

def create_task(input_text: str, sender: str, receiver: str, **metadata) -> Task:
    """Create a new A2A task."""
    return Task(
        task_id=str(uuid.uuid4())[:8],
        input_text=input_text,
        sender=sender,
        receiver=receiver,
        metadata=metadata,
    )


def route_task(registry: AgentRegistry, task: Task) -> Task:
    """Route a task to its intended receiver agent."""
    agent = registry.get(task.receiver)
    if agent is None:
        task.state = TaskState.FAILED
        task.error = f"Agent '{task.receiver}' not found in registry"
        task.completed_at = time.time()
        return task
    return agent.process_task(task)


# ── A2A HTTP Client ─────────────────────────────────────────────────────

class A2AClient:
    """HTTP client for a remote A2A agent server.

    Replaces the in-process AgentRegistry + route_task pattern with HTTP
    calls to a dockerized A2A server that owns the LLM inference.

    Usage::

        client = A2AClient("http://localhost:8003")
        client.clear_agents()
        client.register_agent("researcher", "Searches knowledge bases", ["research"], prompt)
        cards = client.list_agents()
        result = client.send_task("researcher", "Explain asyncio", sender="coordinator")
        # result is a dict matching Task.to_dict() format
    """

    def __init__(self, base_url: str | None = None, timeout: float | None = None):
        self.base_url = (base_url or os.getenv("A2A_SERVER_URL", "http://localhost:8003")).rstrip("/")
        self.timeout = timeout if timeout is not None else float(os.getenv("A2A_TIMEOUT", os.getenv("LLM_TIMEOUT", "300")))

    # -- Agent management ---------------------------------------------------

    def register_agent(
        self,
        name: str,
        description: str,
        capabilities: list[str],
        system_prompt: str,
    ) -> dict:
        """Register an agent with the remote server. Returns the agent card."""
        resp = _requests.post(
            f"{self.base_url}/agents",
            json={
                "name": name,
                "description": description,
                "capabilities": capabilities,
                "system_prompt": system_prompt,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def list_agents(self) -> list[dict]:
        """List all registered agent cards (A2A discovery)."""
        resp = _requests.get(f"{self.base_url}/agents", timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def clear_agents(self):
        """Remove all registered agents from the server."""
        resp = _requests.delete(f"{self.base_url}/agents", timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    # -- Task execution -----------------------------------------------------

    def send_task(
        self,
        agent_name: str,
        input_text: str,
        sender: str = "coordinator",
    ) -> dict:
        """Send a task to a named agent and wait for the result.

        Returns a dict with keys: task_id, input, sender, receiver, state,
        artifacts, error, elapsed_s — matching Task.to_dict() format.
        """
        resp = _requests.post(
            f"{self.base_url}/tasks/send",
            json={
                "agent_name": agent_name,
                "input_text": input_text,
                "sender": sender,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()
