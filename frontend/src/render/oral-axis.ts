import { requiredElement, requiredSelect, setText } from "../dom";

type Arm = "A1" | "O" | "Oeq" | "Oraw" | "S" | "M" | "Moff";

interface Score {
  positive_votes: number;
  mean_margin_sd: number;
  positive: boolean;
}

interface Coverage {
  measured: number;
  total: number;
  detected: number;
}

interface Sample {
  sample_id: string;
  models: Record<"O" | "Oeq" | "Oraw" | "A1" | "S", Score> & Partial<Record<"M" | "Moff", Score>>;
  coverage: Coverage & {
    strict_detected: number;
    strict_total: number;
    panels: Record<string, Coverage>;
  };
  top_genera: { genus: string; abundance: number }[];
}

export interface OralAxisResult {
  model_release: string;
  folds: number;
  mode: "stat" | "native" | "paired";
  site: string | null;
  boundary: string;
  synthetic: boolean;
  samples: Sample[];
}

const ARMS: [Arm, string][] = [
  ["A1", "口腔基线"], ["O", "主线"], ["Oeq", "等预算"], ["Oraw", "原预算"],
  ["S", "单口腔迁移"], ["M", "加入粪便"], ["Moff", "关闭跨侧消息"],
];

const MODES = { stat: "STAT 单口腔", native: "原生拭子 OTU", paired: "口腔 + 粪便" };

const signed = (value: number, digits = 3): string =>
  (value > 0 ? "+" : "") + value.toFixed(digits);

function item<K extends keyof HTMLElementTagNameMap>(tag: K, text: string): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  el.textContent = text;
  return el;
}

function drawVotes(score: Score, pairedScore?: Score): void {
  const votes = requiredElement("axis-vote-marks");
  votes.replaceChildren();
  const pairedVotes = pairedScore ? pairedScore.positive_votes : score.positive_votes;
  for (let i = 0; i < 25; i += 1) {
    const tick = document.createElement("i");
    if (i < score.positive_votes) {
      tick.className = "is-vote";
    } else if (pairedScore && i < pairedVotes) {
      tick.className = "is-paired-vote";
    }
    votes.append(tick);
  }
  setText("axis-vote-count", String(score.positive_votes));
  setText("axis-decision", score.positive ? "提示风险偏离 · 建议复核" : "未达研究风险切点");
  requiredElement("axis-result").classList.toggle("is-positive", score.positive);

  const legend = document.getElementById("axis-fold-legend");
  if (legend) {
    legend.replaceChildren(
      item("span", "单口腔 O: " + score.positive_votes + "/25"),
      item("span", pairedScore ? "双输入 M: " + pairedScore.positive_votes + "/25" : "判阳基准: ≥ 13/25"),
    );
  }

  const margin = score.mean_margin_sd;
  const limit = Math.max(1.5, Math.ceil(Math.abs(margin) * 2) / 2);
  const x = Math.max(8, Math.min(392, 200 + (margin * 190) / limit)).toFixed(2);
  const marginNode = requiredElement("axis-margin");
  marginNode.textContent = signed(margin) + " σ";
  if (pairedScore) {
    const sub = item("small", " (双输入 M: " + signed(pairedScore.mean_margin_sd) + " σ)");
    sub.className = "margin-paired-note";
    marginNode.append(sub);
  }
  setText("axis-min", "−" + limit.toFixed(2) + " σ (低风险侧)");
  setText("axis-max", "+" + limit.toFixed(2) + " σ (高风险侧)");
  document.getElementById("axis-point")?.setAttribute("x", String(Number(x) - 4));
  document.getElementById("axis-distance-segment")?.setAttribute("d", "M200 14H" + x);
}

function drawComparison(sample: Sample, site: string | null): void {
  const table = requiredElement("axis-models");
  table.replaceChildren();
  for (const [name, meaning] of ARMS) {
    const score = sample.models[name];
    if (!score) continue;
    const row = document.createElement("tr");
    const label = item("th", "");
    label.scope = "row";
    label.append(item("b", name), item("span", meaning));
    if (name === "O") row.className = "is-main";
    row.append(label, item("td", score.positive_votes + "/25"),
      item("td", signed(score.mean_margin_sd)), item("td", score.positive ? "阳性" : "未达线"));
    table.append(row);
  }
  const { O, M, Moff } = sample.models;
  const comparison = requiredElement("axis-pair-delta");
  comparison.hidden = !M || !Moff;
  comparison.textContent = "";
  if (M && Moff) {
    comparison.textContent = "加入粪便后（M − O）" + signed(M.positive_votes - O.positive_votes, 0)
      + " 票，距离变化 " + signed(M.mean_margin_sd - O.mean_margin_sd)
      + " σ。Moff 仍保留粪便主效应，仅关闭跨侧消息；M − Moff 为 "
      + signed(M.mean_margin_sd - Moff.mean_margin_sd) + " σ。";
  }
  setText("axis-transfer", site === "Y"
    ? "S 仅在有配对支持的折上启用迁移，其余折沿用 O。"
    : "本次没有 Y 局部测量，S 沿用 O 的结果。");
}

function drawCoverage({ coverage, top_genera }: Sample): void {
  const { measured, total, detected, strict_detected, strict_total, panels } = coverage;
  setText("axis-coverage", "有效测量 " + measured.toLocaleString() + " / " + total.toLocaleString()
    + " 列，非零 " + detected.toLocaleString() + " 列 · 公共属检出 " + strict_detected + " / " + strict_total);
  const list = requiredElement("axis-panels");
  list.replaceChildren();
  for (const [key, counts] of Object.entries(panels)) {
    const entry = item("div", "");
    entry.append(item("code", key), item("span", counts.measured + " / " + counts.total
      + " 列 · 检出 " + counts.detected));
    list.append(entry);
  }

  const top = requiredElement("axis-top");
  top.replaceChildren();
  const peak = top_genera[0]?.abundance ?? 1;
  for (const { genus, abundance } of top_genera) {
    const row = item("li", "");
    const bar = document.createElement("progress");
    bar.max = peak;
    bar.value = abundance;
    bar.setAttribute("aria-hidden", "true");
    row.append(item("i", genus), bar, item("span", abundance < .0001 ? "<0.01%" : (100 * abundance).toFixed(2) + "%"));
    top.append(row);
  }
}

export function showOralAxisResult(result: OralAxisResult): void {
  const select = requiredSelect("axis-sample");
  select.replaceChildren(...result.samples.map((sample, i) => new Option(sample.sample_id, String(i))));
  select.disabled = result.samples.length === 1;
  const draw = () => {
    const sample = result.samples[select.selectedIndex];
    if (!sample) return;
    drawVotes(sample.models.O, sample.models.M);
    drawComparison(sample, result.site);
    drawCoverage(sample);
  };
  select.onchange = draw;
  draw();
  setText("axis-mode", MODES[result.mode] + (result.site ? " · " + result.site : ""));
  requiredElement("axis-synthetic").hidden = !result.synthetic;
  requiredElement("axis-empty").hidden = true;
  requiredElement("axis-result").hidden = false;
}
