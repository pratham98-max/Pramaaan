import type { VerifyResponse } from "../types/api";

// Demo data only: every publisher, fact-check and link below is fictional.

export const MOCK_MISLEADING_RESPONSE: VerifyResponse = {
  verification_id: "mock-mr-flood-01",
  detected_lang: "mr",
  score: 24,
  band: "likely_false",
  insufficient_evidence: false,
  branches: {
    text: { score: 0.28, status: "ok", summary: "High misinformation phrasing" },
    image: { score: 0.35, status: "ok", summary: "Archival reuse suspected (demo)" },
    consistency: { score: 0.22, status: "ok", summary: "Low caption-image match (demo)" },
    metadata: { score: 0.3, status: "ok", summary: "Date mismatch flagged" },
    retrieval: { score: 0.18, status: "ok", summary: "Contradicted by 2 sources" },
  },
  reasons: [
    {
      id: "stale_image",
      icon: "clock",
      text: "Attached photo appeared online in Nov 2021 (>30 days earlier).",
      detail: "Reverse-image check links this flood image to an older Chennai report.",
    },
    {
      id: "contradicting_sources",
      icon: "mismatch",
      text: "Claim conflicts with two sample fact-checks (demo).",
      detail: "Demo data: two fictional fact-checks flag similar captions.",
    },
    {
      id: "text_risk",
      icon: "source",
      text: "Urgent forwarding cues elevate misinformation likelihood.",
      detail: null,
    },
  ],
  evidence: [
    {
      title: "DEMO: 2021 flood photo falsely linked to Pune rains",
      url: "https://example.org/demo/fact-check-a",
      publisher: "Sample Checker A (demo)",
      date: "2024-07-18",
      stance: "contradicts",
      similarity: 0.89,
    },
    {
      title: "DEMO: Clarification on viral monsoon forward",
      url: "https://example.org/demo/fact-check-b",
      publisher: "Sample Checker B (demo)",
      date: "2024-07-19",
      stance: "contradicts",
      similarity: 0.81,
    },
  ],
  explanations: {
    token_highlights: [
      { token: "पुणे", weight: 0.35, start: 0, end: 4 },
      { token: "flood", weight: -0.78, start: 19, end: 24 },
      { token: "viral", weight: -0.64, start: 33, end: 38 },
    ],
    gradcam_alt: "Visual attention is concentrated in the middle-center region of the image.",
    stale_image_flag: true,
    image_compare: {
      earlier_url: "https://example.org/demo/earlier-image",
      source: "Sample archive (demo)",
      first_seen_date: "2021-11-12",
    },
  },
  model_versions: {
    pipeline: "0.1.0-demo",
    text: "xlm-roberta-base",
    image: "google/vit-base-patch16-224",
  },
  latency_ms: 42,
  is_stub: true,
};

export const MOCK_CREDIBLE_RESPONSE: VerifyResponse = {
  verification_id: "mock-credible-02",
  detected_lang: "en",
  score: 86,
  band: "credible",
  insufficient_evidence: false,
  branches: {
    text: { score: 0.88, status: "ok", summary: "Credible factual phrasing" },
    image: { score: 0.85, status: "ok", summary: "No manipulation artifacts detected" },
    consistency: { score: 0.82, status: "ok", summary: "Caption aligns with visual context" },
    metadata: { score: 0.85, status: "ok", summary: "Published on allowlisted credible domain" },
    retrieval: { score: 0.89, status: "ok", summary: "Supported by 2 allowlisted sources" },
  },
  reasons: [
    {
      id: "supporting_sources",
      icon: "match",
      text: "Claim aligns with reporting from allowlisted credible sources.",
      detail: "Demo data: corroborated by a fictional report.",
    },
    {
      id: "text_credible",
      icon: "match",
      text: "Language patterns match neutral, factual reporting.",
      detail: null,
    },
  ],
  evidence: [
    {
      title: "DEMO: Metro authority confirms Sunday timetable",
      url: "https://example.org/demo/news",
      publisher: "Sample News (demo)",
      date: "2026-11-28",
      stance: "supports",
      similarity: 0.91,
    },
  ],
  explanations: {
    token_highlights: [
      { token: "Official", weight: 0.82, start: 0, end: 8 },
      { token: "confirmed", weight: 0.74, start: 26, end: 35 },
    ],
    stale_image_flag: false,
  },
  model_versions: {
    pipeline: "0.1.0-demo",
    text: "xlm-roberta-base",
  },
  latency_ms: 28,
  is_stub: true,
};

export const MOCK_UNCERTAIN_RESPONSE: VerifyResponse = {
  verification_id: "mock-uncertain-03",
  detected_lang: "en",
  score: 50,
  band: "uncertain",
  insufficient_evidence: true,
  branches: {
    text: { score: 0.52, status: "ok", summary: "Mixed or uncertain text cues" },
    image: { score: 0.0, status: "skipped", summary: "No image attached" },
    consistency: { score: 0.0, status: "skipped", summary: "Requires image" },
    metadata: { score: 0.55, status: "ok", summary: "Standard post metadata" },
    retrieval: { score: 0.15, status: "ok", summary: "No matching allowlisted evidence found" },
  },
  reasons: [
    {
      id: "no_supporting_sources",
      icon: "source",
      text: "We could not find reliable allowlisted sources on this claim yet.",
      detail: "Add a credible article link or image to run full cross-referencing.",
    },
  ],
  evidence: [],
  explanations: {
    token_highlights: [],
    stale_image_flag: false,
  },
  model_versions: {
    pipeline: "0.1.0-demo",
    text: "xlm-roberta-base",
  },
  latency_ms: 19,
  is_stub: true,
};

export interface DemoPreset {
  id: "misleading" | "credible" | "uncertain";
  labelKey: string;
  sampleText: string;
  response: VerifyResponse;
}

export const DEMO_PRESETS: DemoPreset[] = [
  {
    id: "misleading",
    labelKey: "demo.misleading",
    sampleText: "पुणे येथे आज मोठा flood आला आहे viral video",
    response: MOCK_MISLEADING_RESPONSE,
  },
  {
    id: "credible",
    labelKey: "demo.credible",
    sampleText: "Official metro authority confirmed Sunday commuter timetable.",
    response: MOCK_CREDIBLE_RESPONSE,
  },
  {
    id: "uncertain",
    labelKey: "demo.uncertain",
    sampleText: "Unverified local rumour forwarded without source link.",
    response: MOCK_UNCERTAIN_RESPONSE,
  },
];
