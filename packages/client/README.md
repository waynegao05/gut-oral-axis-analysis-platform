# @waynegao05/gut-oral-axis-client

Typed TypeScript client for the HTTP API exposed by the Gut-Oral Axis Analysis Platform.

The package contains API types and request helpers only. It does not contain datasets,
trained weights, generated outputs, or model inference code.

## Install

Configure the GitHub Packages registry for the package scope:

```ini
@waynegao05:registry=https://npm.pkg.github.com
```

Then install the package:

```bash
npm install @waynegao05/gut-oral-axis-client
```

GitHub Packages may require an npm-compatible GitHub token with `read:packages`
for installation. Do not commit that token to the repository.

## Use

```ts
import { GutOralAxisClient } from "@waynegao05/gut-oral-axis-client";

const client = new GutOralAxisClient({
  baseUrl: "http://127.0.0.1:8765",
});

const result = await client.analyze({
  microbes: {
    Fusobacterium: 0.18,
    Porphyromonas: 0.14,
  },
  clinical: {
    age: 57,
    sex: "Female",
  },
  metabolites: {},
});

console.log(result.risk_result);
```

The client also exposes:

- `standardize(payload)` for `/standardize`
- `analyze(payload)` for `/analyze`
- `getOralAdenomaSchema()` for `/internal/oral-adenoma/schema`
- `analyzeOralAdenoma(payload)` for `/internal/oral-adenoma/analyze`

The oral adenoma endpoint is an internal research endpoint and is not a clinical
diagnostic service. It must be explicitly enabled by the platform operator.

## Oral-axis research (Phase 16)

These methods use the `phase15-oral-research` release. They do **not** take the
main analysis form, the internal adenoma panel (`sample_type` / `oral_abundances`),
or the paired GNN request. Results are for research, not screening or diagnosis.

| Method | Flask (default) | Local FastAPI |
| --- | --- | --- |
| `getOralAxisSchema()` | GET `/research/oral-axis/schema` | GET `/api/v1/oral-axis/schema` |
| `getOralAxisExamples()` | GET `/research/oral-axis/examples` | GET `/api/v1/oral-axis/examples` |
| `analyzeOralAxis(payload)` | POST `/research/oral-axis/analyze` | POST `/api/v1/oral-axis/analyze` |

### Try a server example

Start with the availability check. A missing model package returns
`available: false`; show the server message and skip examples and analysis.
The example payload already has the correct feature order and dimensions.

```ts
import { GutOralAxisClient } from "@waynegao05/gut-oral-axis-client";

async function runExample(api: GutOralAxisClient) {
  const schema = await api.getOralAxisSchema();
  if (!schema.available) {
    console.warn(schema.message);
    return;
  }

  const { examples } = await api.getOralAxisExamples();
  const example = examples.find(({ id }) => id === "stat_low");
  if (!example) throw new Error("The stat_low example is missing.");

  const { oral_axis_result: result } = await api.analyzeOralAxis(example.payload);
  console.log(result.mode, result.synthetic, result.boundary);
  for (const { sample_id, models, coverage } of result.samples) {
    console.log(sample_id, models.A1.positive_votes, result.folds, coverage.strict_detected);
  }
}

await runExample(new GutOralAxisClient()); // Same-origin Flask in a browser
```

Other example IDs are `stat_high`, `native` and `paired`. Pass the entire example
payload through so `sample_id`, `synthetic` and `example_id` are preserved. Each sample includes
`A1`, `O`, `Oeq`, `Oraw` and `S`; check for `M` and `Moff` before using them.
Each model reports `positive_votes` out of 25 folds, `mean_margin_sd` and
`positive`. Votes are not calibrated probabilities.

### Local engine

In a trusted local process, replace the browser call above with the following
helper. Pass the engine's loopback origin (including its port) and per-launch
token. Never embed the token in browser code or a URL.

```ts
function runLocalExample(origin: string, token: string) {
  return runExample(new GutOralAxisClient({
    baseUrl: origin + "/api/v1",
    headers: { "X-GOA-Engine-Token": token },
    credentials: "omit",
  }));
}
```

An ending `/api/v1` in `baseUrl` selects FastAPI for these three methods only.
Trailing slashes are ignored. The SDK returns the original response, including
Flask's `ok` or FastAPI's `status` and `request_id` when present. HTTP failures
such as 401, 413 and 503 throw `GutOralAxisApiError` with `status` and `payload`.
All three methods accept the usual final `{ headers, signal, timeoutMs }` options.

### Send your own panels

`OralAxisRequest` accepts a standard `OralAxisPayload` or a text/file wrapper.
Use a 1D array per panel for one sample, or 2D arrays with up to 32 samples in
the same row order across all panels. Use complete panels in the release's
feature order. For a single sample a complete feature-ID map also works.

| Mode | Standard JSON fields and widths per sample |
| --- | --- |
| `stat` | `genus` (1777), `fine` (3827). Supply `site` and `local` together or omit both. Local widths: C 8413, U 13751, X 10987, Y 25128. |
| `native` | `strict140` (140), `native` (4287) and `available` (4287). Do not include STAT or local panels. |
| `paired` | STAT with `site: "Y"` and `local`, plus `stool_genus` (1777), `stool_local` (25128) and `same_subject: true`. |

For native data, `available` is a measurement mask, not a detection flag.
Mark the complete Z block (first 2181) **or** W block (last 2106) with
`true` or `1`, including measured zeros. Use `false` or `0` for unmeasured
slots and set their corresponding `native` entries to zero.

JSON defaults to fractional abundance (positive sum at most 1), not percent.
For raw integer counts set `units: "count"` or specify units per submitted
panel. `local` and `stool_local` always contain counts. Common genera are
a subset: `strict140` counts require the corresponding complete `native`
or `genus` counts for the denominator. Do not rescale those 140 genera to 100%.
For example, given
complete count matrices in release order:

```ts
function analyzeStatBatch(
  api: GutOralAxisClient, ids: string[], genus: number[][], fine: number[][],
) {
  return api.analyzeOralAxis({ sample_ids: ids, genus, fine, units: "count" });
}
```

Use either `sample_id` or `sample_ids` for unique, nonempty identifiers.
Only set `same_subject` for confirmed same-person pairs. Optional
`stool_sample_ids` must match the oral IDs in order.

### Text and file uploads

Send text, not a filesystem path or multipart form. Use one JSON document
or aligned CSV/TSV tables, with matching sample IDs and order. Use
`sample_id` as the first column for samples in rows, or `feature_id` for
features in rows. Name separate tables after their panels:

```ts
function analyzeTables(api: GutOralAxisClient, genusCsv: string, fineTsv: string) {
  return api.analyzeOralAxis({
    files: [
      { name: "genus.csv", content: genusCsv },
      { name: "fine.tsv", content: fineTsv },
    ],
  });
}

function analyzeText(api: GutOralAxisClient, format: "csv" | "tsv" | "json", content: string) {
  return api.analyzeOralAxis({ format, content });
}
```

For CSV/TSV, specify `site` and `same_subject` on the wrapper where required;
tables default to automatic unit detection. For JSON text put metadata inside
the document. The 16 MiB limit (`schema.max_request_bytes`) applies to the
complete UTF-8 JSON request body, including escaping and file names.

## Runtime

Node.js 20 or a modern browser with the Fetch API is required. A custom Fetch
implementation can be supplied through the client constructor.

## License

MIT
