"""Post-training an open-weight model as the customer's agent: the GPU track of chapter 10.

The same pipeline as on the cards, on chapter 05's environment with tools and several turns:

* **SFT on frontier traces.** Every recorded teacher episode that the verifier passed
  (rejection sampling; chapter 05's agents on requests of other customers,
  ``lab.posttrain.teachers``) becomes training data: each assistant turn is one example, the prompt is
  the conversation before it rendered with the open model's chat template, the completion is the
  turn as that template writes it. The loss covers only the completion.
* **GRPO on the environment.** A group of episodes per task, sampled from the model itself
  through ``HFClient``; the reward is the environment's (``Env.reward``), the advantage is
  group-relative, and the loss covers every token the model generated in the episode.
* **Evaluation.** ``rollout`` on the 64 tasks of chapter 05, the frontier agents' tasks, with the
  same verifier: success rate with interval, against the frontier models' recorded runs.

Training tasks come from other customers (``TRAIN_SEEDS``), whose workflows have other numbers;
the measurement is on the course's customer. ``teachers.check_train`` refuses every training
request of the course's customer or worded like a request of the test set.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from lab.customer import make_customer
from lab.evals.env import Env, EnvRun, EnvTask, make_task
from lab.posttrain.hf import hf_messages, hf_tools
from lab.posttrain.teachers import TRAIN_SEEDS, check_train, trainable
from lab.posttrain.teachers import customer as customer_of

__all__ = ["TRAIN_SEEDS"]


@dataclass(frozen=True)
class Example:
    prompt: list[int]
    completion: list[int]


def render(tokenizer, messages, system, tools, generation: bool) -> list[int]:
    raise NotImplementedError


def sft_examples(tokenizer, run: EnvRun, customer) -> list[Example]:
    """One example per assistant turn of a recorded episode. A turn whose rendering does not
    extend the rendered prefix (a template that rewrites history) is skipped."""
    raise NotImplementedError


def frontier_examples(tokenizer, providers: Sequence[str] = ("anthropic", "openai")):
    """The SFT data: the turns of the passed teacher episodes (requests of other customers),
    each with the level of its task."""
    raise NotImplementedError


def train_tasks(n: int, seed: int = 0, levels: Sequence[int] = (1, 2)) -> list[tuple[EnvTask, int]]:
    """``n`` tasks of other customers, cycling through ``levels``: (task, customer seed)."""
    raise NotImplementedError


def turn_examples(turns) -> list[Example]:
    """Every turn the model generated in an episode, as (prompt, completion): GRPO gives all of
    them the episode's advantage."""
    raise NotImplementedError


QWEN_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")  # fmt: skip
