import { afterAll, beforeAll, expect, spyOn, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { InMemoryCredentialStore } from "@earendil-works/pi-ai";
import { createFauxCore, fauxAssistantMessage } from "@earendil-works/pi-ai/providers/faux";
import { ModelRegistry, ModelRuntime, SettingsManager } from "@earendil-works/pi-coding-agent";
import { createDelegationService, type ResourceDelegation } from "../index";
import { withProviderPolicy } from "./runtime-policy";

const root = mkdtempSync(join(tmpdir(), "delegation-policy-"));
let priorAgentDir: string | undefined;
let priorOffline: string | undefined;
beforeAll(() => {
	priorAgentDir = process.env.PI_CODING_AGENT_DIR;
	priorOffline = process.env.PI_OFFLINE;
	process.env.PI_CODING_AGENT_DIR = join(root, "agent");
	process.env.PI_OFFLINE = "1";
});
afterAll(() => {
	if (priorAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
	else process.env.PI_CODING_AGENT_DIR = priorAgentDir;
	if (priorOffline === undefined) delete process.env.PI_OFFLINE;
	else process.env.PI_OFFLINE = priorOffline;
	rmSync(root, { recursive: true, force: true });
});

async function setup() {
	const faux = createFauxCore({
		provider: "policy-physical",
		api: "policy-faux",
		tokensPerSecond: 100_000,
		models: [
			{
				id: "worker",
				name: "Worker",
				reasoning: false,
				input: ["text"],
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
				contextWindow: 100_000,
				maxTokens: 4096,
			},
		],
	});
	const runtime = await ModelRuntime.create({
		credentials: new InMemoryCredentialStore(),
		modelsPath: null,
		refreshOnCreate: false,
	});
	let streams = 0;
	runtime.registerProvider(faux.provider, {
		api: faux.api,
		apiKey: "synthetic",
		baseUrl: "http://faux.local",
		models: faux.models,
		streamSimple: (...args) => {
			streams++;
			return faux.streamSimple(...args);
		},
	});
	await runtime.refresh({ allowNetwork: false });
	const model = runtime.getModel(faux.provider, "worker");
	if (!model) throw new Error("missing model");
	return { runtime, faux, model, streams: () => streams };
}

for (const path of ["borrowed", "fallback", "resource-runtime", "resource-registry"] as const) {
	test(`runtime policy guards physical virtual routes and credentials: ${path}`, async () => {
		const { runtime, faux, model, streams } = await setup();
		let allowed = true;
		let routes = 0;
		const registry = new ModelRegistry(runtime);
		const create = spyOn(ModelRuntime, "create");
		const core = createDelegationService({
			delegationRoot: root,
			scope: path,
			isProviderAllowed: (provider) => provider !== model.provider || allowed,
			resolveParent: () => ({
				cwd: root,
				model,
				thinkingLevel: "off",
				...(path === "borrowed" ? { modelRuntime: runtime } : { modelRegistry: registry }),
			}),
			buildChildSettings: () =>
				SettingsManager.inMemory({ cacheWarming: "off", retry: { enabled: false } }),
			childBaseExtensionFactories: [
				(pi) => {
					pi.registerVirtualModel({
						provider: "policy-virtual",
						id: "router",
						name: "Router",
						route: () => {
							routes++;
							return { model, thinkingLevel: "off" };
						},
					});
					pi.on("session_start", async (_event, ctx) => {
						const virtual = ctx.modelRegistry.find("policy-virtual", "router");
						if (!virtual) throw new Error("missing virtual model");
						await pi.setModel(virtual);
					});
				},
			],
		});
		let owner: ResourceDelegation | undefined;
		try {
			if (path.startsWith("resource"))
				owner = await core.registerResource(
					"owner",
					path === "resource-runtime"
						? { kind: "runtime", modelRuntime: runtime, cwd: root, model }
						: { kind: "registry", modelRegistry: registry, cwd: root, model },
				);
			const spec = {
				visibility: "hidden" as const,
				info: { createdBy: "policy-test" },
				session: { tools: [], model },
			};
			const child = owner
				? await owner.createChild(spec)
				: await core.createChild({ ...spec, parent: "parent" });
			faux.setResponses([fauxAssistantMessage("ALLOWED")]);
			expect((await child.runQueued("first")).finalText).toBe("ALLOWED");
			expect(routes).toBe(1);
			expect(streams()).toBe(1);
			allowed = false;
			const prepared = create.mock.results.at(-1);
			const childRuntime = prepared ? await prepared.value : runtime;
			if (!(childRuntime instanceof ModelRuntime)) throw new Error("missing child runtime");
			const auth = spyOn(childRuntime, "getAuth");
			try {
				faux.setResponses([fauxAssistantMessage("MUST_NOT_RUN")]);
				await child.runQueued("denied");
				expect(routes).toBe(2);
				expect(auth).not.toHaveBeenCalled();
				expect(streams()).toBe(1);
				allowed = true;
				faux.setResponses([fauxAssistantMessage("RESTORED")]);
				expect((await child.runQueued("restored")).finalText).toBe("RESTORED");
				expect(routes).toBe(3);
			} finally {
				auth.mockRestore();
			}
		} finally {
			create.mockRestore();
			await owner?.release();
			await core.disposeChildrenOf("parent");
		}
	});
}

test("runtime views guard both credential overloads without contaminating a shared runtime", async () => {
	const { runtime, model, faux, streams } = await setup();
	let allowed = true;
	const originalAuth = runtime.getAuth;
	const first = withProviderPolicy(runtime, () => allowed);
	const second = withProviderPolicy(runtime, () => true);
	expect(withProviderPolicy(runtime, undefined)).toBe(runtime);
	expect(runtime.getAuth).toBe(originalAuth);
	expect(await first.getAuth(model.provider)).toBeDefined();
	expect(await first.getAuth(model)).toBeDefined();
	allowed = false;
	const auth = spyOn(runtime, "getAuth");
	try {
		await expect(first.getAuth(model.provider)).rejects.toHaveProperty("code", "model-unavailable");
		await expect(first.getAuth(model)).rejects.toHaveProperty("code", "model-unavailable");
		expect(auth).not.toHaveBeenCalled();
		faux.setResponses([fauxAssistantMessage("SECOND"), fauxAssistantMessage("STANDALONE")]);
		expect((await first.completeSimple(model, { messages: [] })).stopReason).toBe("error");
		expect(auth).not.toHaveBeenCalled();
		expect((await second.completeSimple(model, { messages: [] })).stopReason).toBe("stop");
		expect((await runtime.completeSimple(model, { messages: [] })).stopReason).toBe("stop");
		expect(streams()).toBe(2);
	} finally {
		auth.mockRestore();
	}
});

test("direct virtual streaming retains the guarded receiver and resolves once", async () => {
	const { runtime, model, faux, streams } = await setup();
	let allowed = true;
	let routes = 0;
	runtime.registerVirtualModel({
		provider: "direct-virtual",
		id: "router",
		name: "Router",
		route: () => {
			routes++;
			return { model, thinkingLevel: "off" };
		},
	});
	const virtual = runtime.getModel("direct-virtual", "router");
	if (!virtual) throw new Error("missing virtual model");
	const view = withProviderPolicy(runtime, (provider) => provider !== model.provider || allowed);
	const auth = spyOn(runtime, "getAuth");
	try {
		allowed = false;
		expect((await view.completeSimple(virtual, { messages: [] })).stopReason).toBe("error");
		expect(routes).toBe(1);
		expect(auth).not.toHaveBeenCalled();
		expect(streams()).toBe(0);
		const denied = withProviderPolicy(runtime, () => false);
		await expect(
			denied.resolveModel(virtual, [], { reason: "direct", thinkingLevel: "off" }),
		).rejects.toHaveProperty("code", "model-unavailable");
		expect(routes).toBe(1);
		allowed = true;
		faux.setResponses([fauxAssistantMessage("ALLOWED")]);
		expect((await view.completeSimple(virtual, { messages: [] })).stopReason).toBe("stop");
		expect(routes).toBe(2);
		expect(streams()).toBe(1);
	} finally {
		auth.mockRestore();
	}
});

test("concurrent services sharing a borrowed runtime keep live policy independent", async () => {
	const { runtime, model, faux, streams } = await setup();
	let allowed = true;
	const make = (scope: string, policy: () => boolean) =>
		createDelegationService({
			delegationRoot: root,
			scope,
			isProviderAllowed: policy,
			resolveParent: () => ({ cwd: root, model, thinkingLevel: "off", modelRuntime: runtime }),
			buildChildSettings: () =>
				SettingsManager.inMemory({ cacheWarming: "off", retry: { enabled: false } }),
		});
	const first = make("shared-first", () => allowed);
	const second = make("shared-second", () => true);
	const originalAuth = runtime.getAuth;
	const spec = {
		parent: "parent",
		visibility: "hidden" as const,
		info: { createdBy: "policy-test" },
		session: { tools: [], model },
	};
	try {
		const [one, two] = await Promise.all([first.createChild(spec), second.createChild(spec)]);
		expect(runtime.getAuth).toBe(originalAuth);
		allowed = false;
		faux.setResponses([fauxAssistantMessage("SECOND")]);
		const [, outcome] = await Promise.all([one.runQueued("denied"), two.runQueued("allowed")]);
		expect(outcome.finalText).toBe("SECOND");
		expect(streams()).toBe(1);
		faux.setResponses([fauxAssistantMessage("STANDALONE")]);
		expect((await runtime.completeSimple(model, { messages: [] })).stopReason).toBe("stop");
		expect(streams()).toBe(2);
		allowed = true;
		faux.setResponses([fauxAssistantMessage("RESTORED")]);
		expect((await one.runQueued("allowed again")).finalText).toBe("RESTORED");
	} finally {
		await Promise.all([first.disposeChildrenOf("parent"), second.disposeChildrenOf("parent")]);
	}
});
