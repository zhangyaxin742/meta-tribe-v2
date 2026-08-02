import assert from "node:assert/strict";
import test from "node:test";

import {
  launchArgv,
  resolveLaunchProfile,
  resolveSpawnDelayMs
} from "../../src/lib/launchProfiles.ts";

function withEnv(values: Record<string, string | undefined>, run: () => void) {
  const previous: Record<string, string | undefined> = {};
  for (const [key, value] of Object.entries(values)) {
    previous[key] = process.env[key];
    if (value === undefined) delete process.env[key];
    else process.env[key] = value;
  }
  try {
    run();
  } finally {
    for (const [key, value] of Object.entries(previous)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  }
}

test("the default profile is synthetic", () => {
  withEnv({ BRAINENCODER_LAUNCH_PROFILE: undefined }, () => {
    assert.equal(resolveLaunchProfile(), "synthetic");
  });
});

test("test profiles are available outside a production build", () => {
  for (const profile of ["test_hold", "test_fail"]) {
    withEnv({ BRAINENCODER_LAUNCH_PROFILE: profile, NODE_ENV: "development" }, () => {
      assert.equal(resolveLaunchProfile(), profile);
    });
  }
});

test("test profiles are refused in a production build", () => {
  withEnv({ BRAINENCODER_LAUNCH_PROFILE: "test_fail", NODE_ENV: "production" }, () => {
    assert.throws(() => resolveLaunchProfile(), /production/);
  });
});

test("an unknown profile throws instead of falling back to synthetic", () => {
  withEnv({ BRAINENCODER_LAUNCH_PROFILE: "rm -rf /", NODE_ENV: "development" }, () => {
    assert.throws(() => resolveLaunchProfile(), /Unknown launch profile/);
  });
});

test("argv is literals and derived paths only, never request input", () => {
  const configPath = "C:\\runs\\run_x\\launch-config.json";
  const runDir = "C:\\runs\\run_x";

  const synthetic = launchArgv("synthetic", configPath, runDir);
  assert.deepEqual(synthetic, ["-m", "brainencoder.cli", "train", "--config", configPath]);

  for (const profile of ["test_hold", "test_fail"] as const) {
    const argv = launchArgv(profile, configPath, runDir);
    assert.equal(argv.length, 2);
    assert.ok(argv[0].endsWith(`${profile === "test_hold" ? "hold_run" : "fail_run"}.py`));
    assert.equal(argv[1], runDir);
  }
});

test("no argv element carries a shell metacharacter", () => {
  for (const profile of ["synthetic", "test_hold", "test_fail"] as const) {
    for (const arg of launchArgv(profile, "config.json", "runs/run_x")) {
      assert.doesNotMatch(arg, /[;&|`$><]/, `${profile} argv contains a metacharacter`);
    }
  }
});

test("the spawn delay is ignored for synthetic and in production", () => {
  withEnv({ BRAINENCODER_SPAWN_DELAY_MS: "2000", NODE_ENV: "development" }, () => {
    assert.equal(resolveSpawnDelayMs("synthetic"), 0);
    assert.equal(resolveSpawnDelayMs("test_hold"), 2000);
  });
  withEnv({ BRAINENCODER_SPAWN_DELAY_MS: "2000", NODE_ENV: "production" }, () => {
    assert.equal(resolveSpawnDelayMs("test_hold"), 0);
  });
});

test("the spawn delay is clamped and rejects junk", () => {
  withEnv({ NODE_ENV: "development" }, () => {
    for (const [raw, expected] of [
      ["99999999", 10_000],
      ["-5", 0],
      ["abc", 0],
      ["1.5", 0],
      ["", 0]
    ] as const) {
      withEnv({ BRAINENCODER_SPAWN_DELAY_MS: raw }, () => {
        assert.equal(resolveSpawnDelayMs("test_hold"), expected, `raw=${raw}`);
      });
    }
  });
});
