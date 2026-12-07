"""Harbor agent that runs the MLJobsWatch repair harness on a BrokenML task.

Use with Harbor 0.23 (the harness runs on the host and drives the task's workstation through
Harbor's environment.exec):

    harbor run -p <tasks> -a mljobwatch.repair.harbor_agent:MLJobsWatchRepairAgent \
        -m fireworks_ai/accounts/fireworks/models/deepseek-v4p1-flash \
        --env-file .env.fireworks --ak base_url=https://api.fireworks.ai/inference/v1

Tool library (design doc, Phase 3): `--ak library_dir=/path/to/lib --ak library_mode=learn|use`.
`learn` offers the library's tools and lets the model save new ones; `use` offers a frozen
library (the held-out half of a learn/test split); `off` (default) has no library. When the
options are not given, MLJW_LIBRARY_DIR and MLJW_LIBRARY_MODE are read from the environment
(`brokenml-run --library-dir ... --library-mode ...` sets them for the harness only).

The model id may carry a LiteLLM-style provider prefix (`fireworks_ai/`); it is removed for
the OpenAI-compatible API. The key comes from FIREWORKS_API_KEY or OPENAI_API_KEY, the API
address from the `base_url` agent option (or OPENAI_BASE_URL). The key is never logged.

Files the agent leaves in the trial's agent log directory:
  repair_audit.jsonl   one line per stage: evidence, every LLM turn and tool call, guard
                       rejections, decisions, applied edits, verification checks, outcome
  repair_outcome.json  the outcome summary (also in Harbor's context metadata)
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from mljobwatch.library import MODES, ToolLibrary
from mljobwatch.llm.openai_client import OpenAICompatClient

from .executor import write_command
from .loop import RepairConfig, RepairHarness

PREFIXES = ("fireworks_ai/", "openai/")
FIREWORKS_URL = "https://api.fireworks.ai/inference/v1"


class HarborExecutor:
    def __init__(self, env: BaseEnvironment):
        self.env = env

    async def run(self, command: str, timeout_s: int = 60) -> tuple[int, str]:
        try:
            r = await self.env.exec(command, timeout_sec=int(timeout_s))
        except Exception as e:  # Harbor raises on exec timeouts
            return 124, f"[exec failed: {type(e).__name__}: {str(e)[:300]}]"
        return r.return_code, (r.stdout or "") + (r.stderr or "")

    async def write_file(self, path: str, text: str) -> None:
        cmd = write_command(path, text)
        if len(cmd) < 100_000:
            code, out = await self.run(cmd, 30)
            if code != 0:
                raise OSError(f"write {path} failed: {out[-300:]}")
            return
        # Large file: upload to a temp path, then copy its bytes into place (keeps owner and mode).
        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".txt") as f:
            f.write(text)
            local = f.name
        try:
            await self.env.upload_file(local, "/tmp/mljw-upload.txt")
            code, out = await self.run(f"cat /tmp/mljw-upload.txt > '{path}' && rm -f /tmp/mljw-upload.txt", 30)
            if code != 0:
                raise OSError(f"write {path} failed: {out[-300:]}")
        finally:
            os.unlink(local)


class MLJobsWatchRepairAgent(BaseAgent):
    def __init__(self, logs_dir: Path, model_name: Optional[str] = None, base_url: Optional[str] = None,
                 max_rounds: int = 4, budget_s: float = 1350.0, library_dir: Optional[str] = None,
                 library_mode: Optional[str] = None, **kwargs: Any):
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        # A `fireworks_ai/` model id implies the Fireworks endpoint (bench run passes no agent options).
        default = FIREWORKS_URL if (model_name or "").startswith("fireworks_ai/") else None
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL") or default
        self.max_rounds = int(max_rounds)
        self.budget_s = float(budget_s)
        library_dir = library_dir or os.environ.get("MLJW_LIBRARY_DIR") or None
        library_mode = library_mode or os.environ.get("MLJW_LIBRARY_MODE") or "off"
        if library_mode not in MODES:
            raise ValueError(f"library_mode must be one of {MODES}")
        if library_mode != "off" and not library_dir:
            raise ValueError("library_mode needs library_dir")
        self.library_dir = library_dir
        self.library_mode = library_mode

    @staticmethod
    def name() -> str:
        return "mljobwatch-repair"

    def version(self) -> str:
        return "0.1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        return

    def _client(self) -> OpenAICompatClient:
        import openai

        model = self.model_name or ""
        for p in PREFIXES:
            if model.startswith(p):
                model = model[len(p):]
        key = os.environ.get("FIREWORKS_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("set FIREWORKS_API_KEY or OPENAI_API_KEY for the repair harness")
        sdk = openai.OpenAI(api_key=key, base_url=self.base_url, max_retries=1)
        return OpenAICompatClient(model=model, max_tokens=32768, sdk_client=sdk)

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        cfg = RepairConfig(budget_s=self.budget_s, max_rounds=self.max_rounds)
        library = ToolLibrary(self.library_dir) if self.library_mode != "off" and self.library_dir else None
        task_id = "task-" + hashlib.sha256(instruction.encode()).hexdigest()[:12]
        harness = RepairHarness(HarborExecutor(environment), self._client(), cfg,
                                audit_path=self.logs_dir / "repair_audit.jsonl",
                                library=library, library_mode=self.library_mode, task_id=task_id)
        try:
            out = await harness.run(instruction)
        finally:
            o = harness.out
            o.cost_usd = harness.cost_usd()
            (self.logs_dir / "repair_outcome.json").write_text(json.dumps(o.to_json(), indent=2, default=str))
            context.n_input_tokens = o.input_tokens
            context.n_output_tokens = o.output_tokens
            context.cost_usd = o.cost_usd
            context.metadata = {"repair": o.to_json()}
        return None
