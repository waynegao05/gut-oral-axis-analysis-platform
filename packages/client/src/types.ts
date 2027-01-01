export type NumericMap = Record<string, number>;

export interface CanonicalPayload {
  microbes: NumericMap;
  clinical: Record<string, number | string>;
  metabolites: NumericMap;
  metadata?: Record<string, unknown>;
}

export type AnalysisInput = CanonicalPayload | Record<string, unknown>;

export interface SuccessEnvelope {
  ok: true;
}

export interface FailureEnvelope {
  ok: false;
  errors: string[];
}

export interface StandardizeResponse extends SuccessEnvelope {
  source_format: string;
  standardized_payload: CanonicalPayload;
}

export interface MainAnalysisResponse extends SuccessEnvelope {
  source_format: string;
  standardized_payload: CanonicalPayload;
  report: Record<string, unknown>;
  risk_result: Record<string, unknown>;
  general_risk_result: Record<string, unknown>;
  recommendations: Array<Record<string, unknown>>;
  pharmacy_assessment: Record<string, unknown>;
  top_microbes: Array<[string, number]>;
  saved_to: string;
}

export interface OralAdenomaSchemaResponse extends SuccessEnvelope {
  model_release: string;
  research_only: true;
  input_unit: "percent";
  required_sum_range_percent: [number, number];
  feature_count: number;
  feature_ids: string[];
  taxonomies: string[];
  accepted_sample_types: string[];
  validated_specimen?: "bilateral_buccal_swab";
  sample_type_note?: string;
  claim_boundary: string;
}

export type OralSampleType =
  // Legacy aliases denote bilateral buccal swabs, never saliva or other oral sites.
  | "oral"
  | "oral_swab"
  | "buccal_swab";

export interface OralAdenomaRequest {
  sample_type: OralSampleType;
  oral_abundances: NumericMap;
}

export interface RateMetric {
  value: number;
  numerator: number;
  denominator: number;
  ci95_wilson?: [number, number];
}

export interface AucMetric {
  value: number;
  ci95_stratified_bootstrap?: [number, number];
  positive_n: number;
  negative_n: number;
}

export interface OralAdenomaResult {
  prediction_available: true;
  endpoint: "oral_microbiome_adenoma_screening_research";
  model_release: string;
  sample_type: string;
  adenoma_probability: number;
  operating_threshold: number;
  screen_positive: boolean;
  result_label: string;
  formal_internal_metrics: {
    adenoma_sensitivity: RateMetric;
    false_positive_rate: RateMetric;
    specificity: RateMetric;
    roc_auc: AucMetric;
  };
  selected_taxonomies: string[];
  research_only: true;
  not_diagnostic: true;
  verified_diminutive_adenoma_le_5mm: false;
  claim_boundary: string;
}

export interface OralAdenomaAnalysisResponse extends SuccessEnvelope {
  oral_adenoma_result: OralAdenomaResult;
}

export interface OralAxisEnvelope {
  ok?: true;
  status?: "success" | "ok";
  request_id?: string;
}

export type OralAxisSite = "C" | "U" | "X" | "Y";
export type OralAxisFormat = "csv" | "tsv" | "json";
export type OralAxisUnit = "abundance" | "count" | "auto";
export type OralAxisExampleId = "stat_low" | "stat_high" | "native" | "paired";

export interface OralAxisSchemaResponse extends OralAxisEnvelope {
  available: boolean;
  message: string;
  model_release: "phase15-oral-research";
  folds: 25;
  max_request_bytes: 16777216;
  boundary: string;
  // The bridge can supply extra metadata not included in the fallback or FastAPI schema.
  majority?: 13;
  max_samples?: number;
  formats?: OralAxisFormat[];
  modes?: {
    stat: { genus: number; fine: number; optional_local: Record<OralAxisSite, number> };
    native: { strict140: 140; native: number; available: number; Z: number; W: number };
    paired: {
      site: "Y";
      genus: number;
      fine: number;
      local: number;
      stool_genus: number;
      stool_local: number;
      same_subject: true;
    };
  };
}

export type OralAxisArray<T = number> = readonly T[] | readonly (readonly T[])[];
export type OralAxisPanel<T = number> = OralAxisArray<T> | Readonly<Record<string, T>>;

type PanelName = "genus" | "fine" | "strict140" | "native" | "local" | "stool_genus" | "stool_local";

// A plain TypeScript union would accept mixed panels and incomplete pairs.
type InputKeys<T> = T extends unknown ? keyof T : never;
type ExclusiveInput<T, Keys extends PropertyKey = InputKeys<T>> = T extends unknown
  ? T & Partial<Record<Exclude<Keys, keyof T>, never>>
  : never;

interface MeasurementSettings {
  synthetic?: boolean;
  units?: OralAxisUnit | Partial<Record<PanelName, OralAxisUnit>>;
}

type MeasurementMetadata = MeasurementSettings & {
  example_id?: OralAxisExampleId;
} & ExclusiveInput<{ sample_id?: string } | { sample_ids: readonly string[] }>;

interface StatPanels {
  genus: OralAxisPanel;
  fine: OralAxisPanel;
  strict140?: OralAxisPanel;
}

export type OralAxisStatPayload = MeasurementMetadata & StatPanels & (
  | { site?: never; local?: never }
  | { site: OralAxisSite; local: OralAxisPanel }
);

export type OralAxisNativePayload = MeasurementMetadata & {
  strict140: OralAxisPanel;
  native: OralAxisPanel;
  available: OralAxisPanel<boolean | 0 | 1>;
};

export type OralAxisPairedPayload = MeasurementMetadata & StatPanels & {
  site: "Y";
  local: OralAxisPanel;
  stool_genus: OralAxisPanel;
  stool_local: OralAxisPanel;
  stool_sample_ids?: readonly string[];
  same_subject: true;
};

export type OralAxisPayload = ExclusiveInput<
  OralAxisStatPayload | OralAxisNativePayload | OralAxisPairedPayload
>;

type UploadSettings = MeasurementSettings & {
  units?: OralAxisUnit;
} & ({ site?: OralAxisSite; same_subject?: never } | { site: "Y"; same_subject: true });

export type OralAxisRequest = MeasurementSettings & ExclusiveInput<
  | OralAxisPayload
  | (UploadSettings & { format: OralAxisFormat; content: string })
  | (UploadSettings & { files: readonly { name: string; content: string }[] })
>;

export type OralAxisExample = { label: string } & (
  | { id: "stat_low" | "stat_high"; payload: OralAxisStatPayload }
  | { id: "native"; payload: OralAxisNativePayload }
  | { id: "paired"; payload: OralAxisPairedPayload }
);

export interface OralAxisExamplesResponse extends OralAxisEnvelope {
  examples: OralAxisExample[];
  feature_ids?: Record<"genus" | "fine" | "strict140" | "native" | "local", (number | string)[]>;
  model_release?: "phase15-oral-research";
  boundary?: string;
}

export interface OralAxisModelResult {
  positive_votes: number;
  mean_margin_sd: number;
  positive: boolean;
}

export interface OralAxisSample {
  sample_id: string;
  models: {
    A1: OralAxisModelResult;
    O: OralAxisModelResult;
    Oeq: OralAxisModelResult;
    Oraw: OralAxisModelResult;
    S: OralAxisModelResult;
    M?: OralAxisModelResult;
    Moff?: OralAxisModelResult;
  };
  coverage: {
    strict_detected: number;
    strict_total: 140;
    measured: number;
    detected: number;
    total?: number;
    panels?: Partial<Record<PanelName, { measured: number; detected: number; total: number }>>;
  };
  top_genera: Array<{ genus: string; abundance: number }>;
}

export interface OralAxisResult {
  model_release: string;
  manifest_sha256?: string;
  folds: 25;
  majority?: 13;
  mode: "stat" | "native" | "paired";
  site?: OralAxisSite | null;
  synthetic: boolean;
  boundary: string;
  samples: OralAxisSample[];
}

export interface OralAxisAnalysisResponse extends OralAxisEnvelope {
  oral_axis_result: OralAxisResult;
}
