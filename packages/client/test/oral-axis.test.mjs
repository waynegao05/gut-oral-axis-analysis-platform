import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createRequire } from "node:module";
import test from "node:test";

import { GutOralAxisApiError, GutOralAxisClient } from "../dist/index.js";

const schema = {
  available: true,
  message: "Ready",
  model_release: "phase15-oral-research",
  folds: 25,
  max_request_bytes: 16777216,
  boundary: "Research only.",
};

// Short vectors exercise the transport, not the release's feature dimensions.
const stat = { genus: [0.6, 0.4], fine: [1, 0] };
const native = { strict140: [[1, 0]], native: [[0, 1]], available: [[false, true]] };
const paired = {
  ...stat, site: "Y", local: [2, 3], stool_genus: [0.3, 0.7],
  stool_local: [1, 4], same_subject: true,
};
const examples = [
  { id: "stat_low", label: "Low", payload: stat },
  { id: "stat_high", label: "High", payload: { ...stat, site: "X", local: [2, 3] } },
  { id: "native", label: "Native", payload: native },
  { id: "paired", label: "Paired", payload: paired },
].map(({ id, label, payload }) => ({
  id, label, payload: { ...payload, sample_id: `demo-${id}`, synthetic: true, example_id: id },
}));

function result(mode) {
  const vote = { positive_votes: 16, mean_margin_sd: 0.32, positive: true };
  return {
    model_release: schema.model_release,
    folds: 25,
    mode,
    synthetic: true,
    boundary: schema.boundary,
    samples: [{
      sample_id: "example-1",
      models: {
        A1: vote, O: vote, Oeq: vote, Oraw: vote, S: vote,
        ...(mode === "paired" ? { M: vote, Moff: vote } : {}),
      },
      coverage: { strict_detected: 1, strict_total: 140, measured: 2, detected: 1 },
      top_genera: [{ genus: "Example", abundance: 0.6 }],
    }],
  };
}

for (const [server, options, path, envelope, mode] of [
  ["Flask", {}, "/research/oral-axis", { ok: true }, "stat"],
  [
    "FastAPI",
    {
      baseUrl: "http://127.0.0.1:8765/api/v1/",
      headers: { "X-GOA-Engine-Token": "test-only" },
      credentials: "omit",
    },
    "http://127.0.0.1:8765/api/v1/oral-axis",
    { status: "success", request_id: "test-request" },
    "paired",
  ],
]) {
  test(`oral axis: ${server} routes, auth and example round trip`, async () => {
    const calls = [];
    const responses = [
      { ...envelope, ...schema },
      { ...envelope, examples },
      { ...envelope, oral_axis_result: result(mode) },
    ];
    const client = new GutOralAxisClient({
      ...options,
      fetch: async (input, init) => {
        calls.push({ input, ...init });
        return Response.json(responses[calls.length - 1]);
      },
    });

    assert.deepEqual(await client.getOralAxisSchema(), responses[0]);
    const catalog = await client.getOralAxisExamples();
    assert.deepEqual(catalog, responses[1]);
    const id = mode === "paired" ? "paired" : "stat_low";
    const { payload } = catalog.examples.find((item) => item.id === id);
    const response = await client.analyzeOralAxis(payload, { headers: { "X-Test": "one" } });
    assert.deepEqual(response, responses[2]);
    assert.deepEqual(calls.map(({ method, input }) => [method, input]), [
      ["GET", `${path}/schema`],
      ["GET", `${path}/examples`],
      ["POST", `${path}/analyze`],
    ]);
    for (const call of calls) {
      assert.equal(call.headers.get("accept"), "application/json");
      assert.equal(call.headers.get("X-GOA-Engine-Token"), server === "FastAPI" ? "test-only" : null);
      assert.equal(call.credentials, options.credentials ?? "same-origin");
    }
    for (const get of calls.slice(0, 2)) {
      assert.equal(get.body, undefined);
      assert.equal(get.headers.has("content-type"), false);
      assert.equal(get.headers.has("X-Test"), false);
    }
    assert.equal(calls[2].headers.get("content-type"), "application/json");
    assert.equal(calls[2].headers.get("X-Test"), "one");
    assert.deepEqual(JSON.parse(calls[2].body), payload);
  });
}

test("oral axis: same-origin browser fetch keeps its global receiver", async (t) => {
  const fetch = t.mock.method(globalThis, "fetch", async () => Response.json(schema));
  await new GutOralAxisClient().getOralAxisSchema();
  assert.equal(fetch.mock.calls[0].this, globalThis);
  assert.equal(fetch.mock.calls[0].arguments[0], "/research/oral-axis/schema");
});

test("oral axis: missing package is a successful availability check, not a prediction", async () => {
  const unavailable = { ...schema, available: false, message: "Package unavailable" };
  for (const envelope of [{}, { ok: true }, { status: "success" }]) {
    const body = { ...envelope, ...unavailable };
    const client = new GutOralAxisClient({ fetch: async () => Response.json(body) });
    assert.deepEqual(await client.getOralAxisSchema(), body);
  }
});

test("oral axis: native matrices, text and files pass through as JSON without an envelope", async () => {
  const requests = [
    { ...native, sample_ids: ["sample-1"], units: { native: "abundance" } },
    { format: "csv", content: "a,b\r\n1,0" },
    { format: "tsv", content: "a\tb\n1\t0" },
    { format: "json", content: JSON.stringify(native) },
    {
      units: "count",
      synthetic: true,
      files: [
        { name: "strict140.csv", content: "sample_id,a,b\r\n\u6837\u672c1,1,0" },
        { name: "native.tsv", content: "sample_id\tZ:a\tW:b\n\u6837\u672c1\t0\t1" },
        { name: "available.tsv", content: "sample_id\tZ:a\tW:b\n\u6837\u672c1\tfalse\ttrue" },
      ],
    },
  ];
  const sent = [];
  const client = new GutOralAxisClient({
    fetch: async (url, init) => {
      if (url.endsWith("/examples")) return Response.json({ examples });
      sent.push(JSON.parse(init.body));
      return Response.json({ oral_axis_result: result("native") });
    },
  });
  assert.deepEqual(await client.getOralAxisExamples(), { examples });
  for (const request of requests) {
    assert.deepEqual(await client.analyzeOralAxis(request), { oral_axis_result: result("native") });
  }
  assert.deepEqual(sent, requests);
});

test("oral axis: error status, message and payload survive both API wrappers", async () => {
  for (const [status, body, message] of [
    [401, { status: "error", error_code: "AUTHENTICATION_FAILED", message: "Denied" }, "Denied"],
    [413, { ok: false, errors: ["Too large"] }, "Too large"],
    [503, { status: "error", message: "Package unavailable" }, "Package unavailable"],
    [200, { ok: false, errors: ["Invalid"], oral_axis_result: {} }, "Invalid"],
    [200, { status: "error", message: "Invalid", oral_axis_result: {} }, "Invalid"],
  ]) {
    const client = new GutOralAxisClient({ fetch: async () => Response.json(body, { status }) });
    await assert.rejects(() => client.analyzeOralAxis(stat), {
      name: "GutOralAxisApiError", status, message, payload: body,
    });
  }
});

test("oral axis: wrong result roots fail and legacy methods still require ok: true", async () => {
  const client = new GutOralAxisClient({
    fetch: async () => Response.json({ ok: true, oral_adenoma_result: {} }),
  });
  await assert.rejects(() => client.analyzeOralAxis(stat), GutOralAxisApiError);
  const legacy = new GutOralAxisClient({ fetch: async () => Response.json({ status: "success" }) });
  await assert.rejects(() => legacy.getOralAdenomaSchema(), GutOralAxisApiError);
});

test("oral axis: public TypeScript declarations enforce the input contracts", () => {
  const tsc = createRequire(import.meta.url).resolve("typescript/bin/tsc");
  execFileSync(process.execPath, [
    tsc, "--noEmit", "--strict", "--exactOptionalPropertyTypes", "--noUncheckedIndexedAccess",
    "--target", "ES2020", "--module", "NodeNext", "test/oral-axis.types.ts",
  ], { cwd: new URL("../", import.meta.url), stdio: "inherit", windowsHide: true });
});
