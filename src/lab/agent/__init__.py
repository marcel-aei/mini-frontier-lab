"""The agent: the customer's workflows as tasks with a verifier, and the loop that does them.

>>> from lab.agent import make_tasks, run_agent
>>> from lab.customer import make_customer
>>> customer = make_customer(0)
>>> task = make_tasks(customer)[0]
>>> task.prompt, task.expected
"""

from lab.agent.backend import NOW, Account, Backend, BackendError, Slot, Write, make_backend
from lab.agent.loop import VARIANTS, AgentRun, run_agent, system_prompt
from lab.agent.metrics import always, by_task, curve, pass_at_k, pass_hat_k, runs
from lab.agent.tasks import KINDS, Task, Verdict, make_tasks, solve, verify
from lab.agent.tools import raw_api_tool, skill_tool, skills, support_tools

__all__ = [
    "KINDS",
    "NOW",
    "VARIANTS",
    "Account",
    "AgentRun",
    "Backend",
    "BackendError",
    "Slot",
    "Task",
    "Verdict",
    "Write",
    "always",
    "by_task",
    "curve",
    "make_backend",
    "make_tasks",
    "pass_at_k",
    "pass_hat_k",
    "raw_api_tool",
    "run_agent",
    "runs",
    "skill_tool",
    "skills",
    "solve",
    "support_tools",
    "system_prompt",
    "verify",
]
