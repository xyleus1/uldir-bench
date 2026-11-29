"""Run the project-pinned Prime Agent with Verifiers' ACP session and its traced model endpoint."""

import json

from verifiers.v1.acp import ACPHarness
from verifiers.v1.harnesses.prime_agent.harness import KEY_VAR, PrimeAgentHarness


class UldirPrimeAgentHarness(PrimeAgentHarness):
    model_limits = {}
    compaction = None

    # The public runtime image stages the exact beta used by the foundation smoke.
    def _bin(self):
        return "/opt/uldir/prime/prime-agent"

    def _kernel_venv(self):
        return "/opt/uldir/kernel"

    async def setup(self, runtime):
        result = await runtime.run([self._bin(), "--version"], {})
        if result.exit_code or result.stdout.strip() != "0.10.6-beta.55":
            raise RuntimeError("the seat runtime must contain Prime Agent 0.10.6-beta.55")
        await ACPHarness.setup(self, runtime)

    async def prepare_acp(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data):
        config = await super().prepare_acp(ctx, trace, runtime, endpoint, secret, mcp_urls, data)
        # HF uses slashes for model namespaces. The parent splits at that slash
        # as if it were a provider name. Keep the entire served LoRA alias.
        model = {"id": ctx.model, "input": ["text"], "reasoning": True, **self.model_limits}
        provider = {"api": "openai-completions", "baseUrl": endpoint.rstrip("/"),
                    "apiKey": KEY_VAR, "models": [model]}
        await runtime.write(f"{self._root(trace)}/agent/models.json",
                            json.dumps({"providers": {"uldir": provider}}).encode())
        if self.compaction:
            await runtime.write(f"{self._root(trace)}/agent/settings.json",
                                json.dumps({"compaction": self.compaction}).encode())
        for flag, value in (("--provider", "uldir"), ("--model", ctx.model)):
            config.command[config.command.index(flag) + 1] = value
        return config
