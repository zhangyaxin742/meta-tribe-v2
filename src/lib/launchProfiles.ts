import path from "node:path";

import { ROOT_DIR } from "./localStore.ts";

if (typeof window !== "undefined") {
  throw new Error("launchProfiles is server-only.");
}

export type LaunchProfileName = "synthetic" | "test_hold" | "test_fail";

const TEST_PROFILES: LaunchProfileName[] = ["test_hold", "test_fail"];

/**
 * Builds the argv for a run.
 *
 * Every element is either a literal or a path derived from ROOT_DIR and a
 * validated run id. Nothing from a request body reaches argv, and the caller
 * spawns with shell:false.
 */
export function launchArgv(profile: LaunchProfileName, configPath: string, runDir: string) {
  switch (profile) {
    case "synthetic":
      return ["-m", "brainencoder.cli", "train", "--config", configPath];
    case "test_hold":
      return [path.join(ROOT_DIR, "tests", "fixtures", "launcher", "hold_run.py"), runDir];
    case "test_fail":
      return [path.join(ROOT_DIR, "tests", "fixtures", "launcher", "fail_run.py"), runDir];
  }
}

/**
 * Resolves the active profile.
 *
 * The value comes only from the environment - never a request field or header -
 * so no client can select a profile. Test profiles are refused outright in a
 * production build, and an unrecognised value throws instead of falling back.
 */
export function resolveLaunchProfile(): LaunchProfileName {
  const requested = process.env.BRAINENCODER_LAUNCH_PROFILE;
  if (!requested) return "synthetic";
  if (requested === "synthetic") return "synthetic";

  if (!TEST_PROFILES.includes(requested as LaunchProfileName)) {
    throw new Error(`Unknown launch profile: ${requested}`);
  }
  if (process.env.NODE_ENV === "production") {
    throw new Error("Test launch profiles are not available in a production build.");
  }
  return requested as LaunchProfileName;
}

/**
 * Delay before the child is spawned, used to widen the pending window so a
 * browser test can observe it. Dev-only and bounded.
 */
export function resolveSpawnDelayMs(profile: LaunchProfileName): number {
  if (profile === "synthetic" || process.env.NODE_ENV === "production") return 0;
  const raw = Number(process.env.BRAINENCODER_SPAWN_DELAY_MS);
  if (!Number.isInteger(raw) || raw <= 0) return 0;
  return Math.min(raw, 10_000);
}
