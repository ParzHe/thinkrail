import { expect, spyOn, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createFauxCore, fauxAssistantMessage } from "@earendil-works/pi-ai/providers/faux";
import { ModelRegistry, ModelRuntime } from "@earendil-works/pi-coding-agent";
import {
	activatePiRuntimeGeneration,
	configurePiRuntime,
	configurePiRuntimeGenerationInitializer,
	preparePiRuntimeGeneration,
} from "./piRuntime";

const hidden = "google-ai-ultra";
const allowed = "runtime-policy-faux";
const definition = {
	id: "policy-model",
	name: "Policy model",
	reasoning: false,
	input: ["text"] as ("text" | "image")[],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 100_000,
	maxTokens: 4096,
};
const faux = createFauxCore({
	provider: allowed,
	api: allowed,
	models: [definition],
	tokensPerSecond: 100_000,
});

test("every host generation guards routed models and MCP provider tokens before original auth or dispatch", async () => {
	const agentDir = mkdtempSync(join(tmpdir(), "trpi-runtime-policy-"));
	const priorAgentDir = process.env.PI_CODING_AGENT_DIR;
	const priorOffline = process.env.PI_OFFLINE;
	process.env.PI_CODING_AGENT_DIR = agentDir;
	process.env.PI_OFFLINE = "1";
	configurePiRuntime(null);
	const originalAuth = spyOn(ModelRuntime.prototype, "getAuth");
	const dispatch = spyOn(faux, "streamSimple");
	let initializers = 0;
	configurePiRuntimeGenerationInitializer(async (runtime) => {
		initializers++;
		await expect(runtime.getAuth(hidden)).rejects.toThrow("unavailable");
		for (const provider of [hidden, allowed]) {
			runtime.registerProvider(provider, {
				api: faux.api,
				baseUrl: "http://runtime-policy.test",
				apiKey: "fixture-key",
				streamSimple: dispatch,
				models: [{ ...definition, api: faux.api }],
			});
		}
		for (const provider of [hidden, allowed]) {
			runtime.registerVirtualModel({
				provider: "runtime-policy-router",
				id: provider,
				name: provider,
				route: () => {
					const model = runtime.getModel(provider, definition.id);
					if (!model) throw new Error("Fixture model missing");
					return { model, thinkingLevel: "off" };
				},
			});
		}
	});
	try {
		const first = await preparePiRuntimeGeneration([]);
		const second = await preparePiRuntimeGeneration([]);
		expect(first.outcome).toBe("prepared");
		expect(second.outcome).toBe("prepared");
		if (first.outcome !== "prepared" || second.outcome !== "prepared") return;
		activatePiRuntimeGeneration(second.generation);
		for (const generation of [first.generation, second.generation]) {
			const runtime = generation.runtime;
			const physical = runtime.getModel(hidden, definition.id);
			const router = runtime.getModel("runtime-policy-router", hidden);
			const allowedRouter = runtime.getModel("runtime-policy-router", allowed);
			if (!physical || !router || !allowedRouter) throw new Error("Fixture model missing");
			const registry = new ModelRegistry(runtime);
			originalAuth.mockClear();
			dispatch.mockClear();
			await expect(runtime.getAuth(hidden)).rejects.toThrow("unavailable");
			await expect(runtime.getAuth(physical, { apiKey: "override" })).rejects.toThrow(
				"unavailable",
			);
			expect(await registry.getApiKeyForProvider(hidden)).toBeUndefined();
			await expect(
				runtime.resolveModel(router, [], { reason: "user", thinkingLevel: "off" }),
			).rejects.toThrow("unavailable");
			expect(originalAuth).not.toHaveBeenCalled();
			const context = { messages: [{ role: "user" as const, content: "hello", timestamp: 0 }] };
			const direct = await runtime.streamSimple(physical, context, { apiKey: "override" }).result();
			const routed = await runtime.streamSimple(router, context).result();
			expect(direct.stopReason).toBe("error");
			expect(routed.stopReason).toBe("error");
			expect(originalAuth).not.toHaveBeenCalled();
			expect(dispatch).not.toHaveBeenCalled();
			expect(await registry.getApiKeyForProvider(allowed)).toBe("fixture-key");
			const route = await runtime.resolveModel(allowedRouter, [], {
				reason: "direct",
				thinkingLevel: "off",
			});
			expect(route.model.provider).toBe(allowed);
			expect(
				(await runtime.getAuth(route.model, { apiKey: "allowed-override" }))?.auth.apiKey,
			).toBe("allowed-override");
			faux.setResponses([fauxAssistantMessage("ALLOWED")]);
			const response = await runtime.streamSimple(allowedRouter, context).result();
			expect(response.stopReason).not.toBe("error");
			expect(dispatch).toHaveBeenCalledTimes(1);
			expect(
				originalAuth.mock.calls.every(
					([target]) => (typeof target === "string" ? target : target.provider) !== hidden,
				),
			).toBe(true);
		}
		expect(initializers).toBe(2);
	} finally {
		originalAuth.mockRestore();
		dispatch.mockRestore();
		configurePiRuntime(null);
		configurePiRuntimeGenerationInitializer();
		if (priorAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
		else process.env.PI_CODING_AGENT_DIR = priorAgentDir;
		if (priorOffline === undefined) delete process.env.PI_OFFLINE;
		else process.env.PI_OFFLINE = priorOffline;
		rmSync(agentDir, { recursive: true, force: true });
	}
});
