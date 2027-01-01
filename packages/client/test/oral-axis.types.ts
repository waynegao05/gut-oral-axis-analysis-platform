import type {
  GutOralAxisClient,
  OralAdenomaRequest,
  OralAxisAnalysisResponse,
  OralAxisExamplesResponse,
  OralAxisModelResult,
  OralAxisRequest,
  OralAxisSchemaResponse,
} from "@waynegao05/gut-oral-axis-client";

// Compile against the public declarations without making requests.
export async function checkOralAxis(client: GutOralAxisClient, adenoma: OralAdenomaRequest) {
  const schema: OralAxisSchemaResponse = await client.getOralAxisSchema();
  if (!schema.available) return;
  const catalog: OralAxisExamplesResponse = await client.getOralAxisExamples();
  for (const example of catalog.examples) {
    const response: OralAxisAnalysisResponse = await client.analyzeOralAxis(example.payload);
    for (const sample of response.oral_axis_result.samples) {
      sample.models.Oeq satisfies OralAxisModelResult;
      sample.models.Moff satisfies OralAxisModelResult | undefined;
      sample.coverage.strict_total satisfies 140;
      // @ts-expect-error A paired-only model may not be present.
      sample.models.M.positive_votes;
    }
  }

  const stat = { genus: [1, 0], fine: [0, 1] } as const;
  const pair = { ...stat, local: [1, 2], stool_genus: [1, 0], stool_local: [1, 3] };
  const requests: OralAxisRequest[] = [
    stat,
    { ...stat, sample_id: "demo-stat_low", synthetic: true, example_id: "stat_low" },
    { ...stat, site: "U", local: [1, 2], units: { genus: "abundance", local: "count" } },
    { ...pair, site: "Y", same_subject: true, sample_ids: ["a"], stool_sample_ids: ["a"] },
    { strict140: [[1, 0]], native: [[1, 0]], available: [[true, false]] },
    { strict140: [0, 1], native: [0, 1], available: [0, 1] },
    { format: "csv", content: "a,b\n1,0", synthetic: true },
    { format: "tsv", content: "a\tb\n1\t0", site: "Y", same_subject: true, units: "count" },
    { files: [{ name: "sample.json", content: JSON.stringify(stat) }] },
  ];
  for (const request of requests) await client.analyzeOralAxis(request);

  // @ts-expect-error A paired input needs explicit same-subject confirmation.
  client.analyzeOralAxis({ ...pair, site: "Y" });
  // @ts-expect-error Only site Y supports paired input.
  client.analyzeOralAxis({ ...pair, site: "C", same_subject: true });
  // @ts-expect-error Local counts and their source site belong together.
  client.analyzeOralAxis({ ...stat, local: [1, 2] });
  // @ts-expect-error A single ID and a list of IDs are mutually exclusive.
  client.analyzeOralAxis({ ...stat, sample_id: "a", sample_ids: ["a"] });
  // @ts-expect-error Native input needs a measurement mask.
  client.analyzeOralAxis({ strict140: [1, 0], native: [1, 0] });
  // @ts-expect-error Mask values are boolean or binary, not abundances.
  client.analyzeOralAxis({ strict140: [1, 0], native: [1, 0], available: [0.5, 0] });
  // @ts-expect-error STAT and native panels cannot be combined.
  client.analyzeOralAxis({ ...stat, strict140: [1, 0], native: [1, 0], available: [1, 0] });
  // @ts-expect-error Table uploads cannot include raw arrays.
  client.analyzeOralAxis({ ...stat, format: "csv", content: "a,b" });
  // @ts-expect-error A CSV/TSV upload takes one unit, not a per-panel object.
  client.analyzeOralAxis({ format: "tsv", content: "a\tb", units: { genus: "count" } });
  // @ts-expect-error The internal adenoma contract is not an oral-axis request.
  client.analyzeOralAxis(adenoma);
  // @ts-expect-error The two APIs are not interchangeable in either direction.
  client.analyzeOralAdenoma(stat);
}
