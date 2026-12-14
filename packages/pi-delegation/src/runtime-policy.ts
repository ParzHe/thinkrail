import type { ModelRuntime } from "@earendil-works/pi-coding-agent";
import { DelegationError } from "./types";

export function withProviderPolicy(
	runtime: ModelRuntime,
	isProviderAllowed: ((providerId: string) => boolean) | undefined,
): ModelRuntime {
	if (!isProviderAllowed) return runtime;
	const assertAllowed = (provider: string): void => {
		if (!isProviderAllowed(provider))
			throw new DelegationError("model-unavailable", `Provider ${provider} is unavailable`);
	};
	return new Proxy(runtime, {
		get(target, property, receiver) {
			if (property === "getAuth") {
				return async (providerOrModel: string | { provider: string }, ...args: unknown[]) => {
					assertAllowed(
						typeof providerOrModel === "string" ? providerOrModel : providerOrModel.provider,
					);
					return Reflect.apply(target.getAuth, receiver, [providerOrModel, ...args]);
				};
			}
			if (property === "resolveModel") {
				return async (...args: Parameters<ModelRuntime["resolveModel"]>) => {
					assertAllowed(args[0].provider);
					const route = await target.resolveModel.apply(receiver, args);
					assertAllowed(route.model.provider);
					return route;
				};
			}
			return Reflect.get(target, property, receiver);
		},
	});
}
