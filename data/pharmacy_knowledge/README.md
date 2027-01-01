# Pharmacy knowledge data

This directory contains versioned, source-traceable medication knowledge used by
the research pharmacy assistance module.

## 2026-12-17: independent product index and version audit

The retained v2 files are byte-for-byte unchanged. At runtime an additional
80 named products have a short review prompt, alias and exact product link,
including 10 oral-care entries. These are **not** additional openFDA excerpts
or RxNorm identifiers. The combined lookup has 208 identities (128 offline
excerpts plus 80 index entries). The entire module is still a limited subset.

- [dailymed_index_v3.json](dailymed_index_v3.json) pins individual DailyMed
  SET IDs, effective dates, SPL version, retrieval timestamp, XML digest and
  routes. For example, the [miconazole buccal product](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=dc2427ff-e566-4b48-b289-9e51c011250a)
  is distinct from topical miconazole. Application routes may narrow an SPL
  route to a particular local oral dosage form. The 39 new pairs each have a
  short, machine-checked evidence anchor and reviewed section. Category and
  queue priority are distinct. Total: 82 rule records, 81 enabled. Named
  rules supersede overlapping historical group alerts for that same pair.
  A product match is not a pair check. Missing routes require confirmation.
- [dailymed_base_audit_v3.json](dailymed_base_audit_v3.json) pins the 128
  legacy product identifiers and three additional rule-specific identifiers.
  Of the 128, 98 matched the saved version/date, 27 differed and three
  returned HTTP 404 (capecitabine, itraconazole, prednisone). These were
  retained as historical data with explicit flags. This audit does not refresh
  the original retrieval dates or certify a local label as clinically current.
- Local verification uses the official [DailyMed SPL service](https://dailymed.nlm.nih.gov/dailymed/webservices-help/v2/spls_setid_api.cfm).
  Use a **new** audit folder for a fresh review. Existing entries resume that
  run, not a new retrieval. No patient information is sent. No XML, product
  logos, proprietary database or automated prescription is bundled.

```powershell
python -m research.verify_pharmacy_index_v3 --audit-dir outputs/review_next/new
python -m research.verify_pharmacy_index_v3 --check-base --audit-dir outputs/review_next/base --base-summary outputs/review_next/candidate.json
python -m pytest tests/test_pharmacy_index_v3.py tests/test_pharmacy_knowledge_v2.py
```

Review any changes before promoting them. The approved normalized file hashes
are pinned in `src/pharmacy_extension.py`. Neither check updates a live product
or rule. A missing or corrupt index causes visible degradation; it does not
block the retained v2 database or permit a negative safety conclusion.

## Files

- `medication_seed_v2.json`: 128 unique ingredient/combination identities with
  Chinese aliases, explicit collection routes, and local navigation categories.
- `openfda_label_evidence_v2.json`: the default label snapshot, containing all
  46 unmodified v1 records plus 82 newly collected records. All 128 requested
  identities were collected; this is not comprehensive medication coverage.
- `high_priority_ddi_v2.json`: the default interaction snapshot. The original
  15 rules are preserved, with 28 additional individually label-backed rules:
  43 total, 42 enabled. The historical external-list-dependent QT rule remains
  disabled. New rules comprise 12 avoid-combination, 10 monitoring, and 6
  context-dependent review rules, not 28 blanket contraindications.
- `reviewed_ddi_specs_v2.json`: the reviewed named-member scope, route limits,
  Chinese professional-review actions, exact evidence excerpts, and build-time
  verification patterns for the 28 added rules.
- `collection_checkpoint_v2.json`: 86 newly retrieved label records (82 added
  medicines and 4 refreshed legacy medicines used for DDI evidence), 86
  DailyMed XML identity/version checks, and the audited request/failure history.
- `source_manifest_v2.json`: physical file hashes, collection counts, unresolved
  failures, and source/license references. No unresolved collection failures
  remain. The ledger retains failed attempts; completion does not erase them.
- `medication_seed_v1.json`: reviewed collection scope and search terms.
- `high_priority_ddi_v1.json`: a normalized minimum high-priority interaction
  set derived from the 2012 ONC expert-panel publication.
- `openfda_label_evidence_v1.json`: preserved legacy RxNorm identifiers and
  selected openFDA Structured Product Label sections; v2 does not overwrite it.
- `probiotic_guidance_v1.json`: unchanged, separate probiotic guidance.

## Current delivery and rebuild

The label snapshot was generated at **2026-10-01T16:59:53+00:00**. See
[PHARMACY_COVERAGE_V2.md](../../docs/research/PHARMACY_COVERAGE_V2.md) for the
category counts, evidence limits, test results, and known source-version gap.

The standard-library-only collector uses serial throttled public requests;
it requires neither an installation nor a paid API. Existing proxy settings
may be supplied through `HTTPS_PROXY`/`HTTP_PROXY`; no proxy or credentials are
embedded in the source.

```bash
# Resume the existing checkpoint and rebuild v2 only.
python -m research.build_drug_knowledge_v2

# Verify/rebuild reviewed rules from the existing local evidence; no network.
python -m research.build_drug_knowledge_v2 --rules-only

# Explicitly recollect v2 evidence; original v1 records remain unchanged.
python -m research.build_drug_knowledge_v2 --refresh
```

These commands are documentation, not a scheduled refresh. A nonzero collector
exit indicates unresolved requested-label or reviewed-rule failures. Inspect
the manifest for independent DailyMed verification failures as well. The
checkpoint reuses original retrieval dates rather than claiming reused data
was freshly collected. Hashes establish integrity, not clinical validity.

## Runtime behavior and freshness

- The loader explicitly requests v2 by default and validates its content hashes.
  Missing, malformed, or invalid v2 files fall back to the original v1 file with
  `load_provenance.fallback_used=true`, the reason, and degraded coverage status.
  It does not silently substitute an empty successful screen. Current delivery
  loads v2 for both databases with no fallback.
- File-signature-based caching allows a running process to recover when valid
  v2 files appear. Explicit `load_label_database("v1")` and
  `load_ddi_database("v1")` remain available for comparison.
- Reports distinguish recognized medicines, unrecognized/ambiguous inputs,
  medicines without DDI rules, and route-excluded matches. An unspecified route
  remains unconfirmed; a known mismatched route is not treated as applicable.
- The original 46 label records retain the **2026-07-18** retrieval timestamp.
  A v2 build does not refresh those sources. The 4 refreshed legacy labels in
  the checkpoint support new DDI rules, not replacement of the preserved label
  lookup records.
- A 35-day local review interval is exposed as expiry/source-age metadata. It
  is not a drug expiration date, a promise of current labeling, or an automatic
  endorsement of use. Record retrieval dates and label effective dates remain
  separate.
- **Known version gap:** osimertinib was absent from openFDA's harmonized name
  index but present under its reviewed SPL SET ID. Its ingredient and oral
  route were independently checked against DailyMed XML. The retained openFDA
  label is v36, effective **2024-09-25**; DailyMed returned v37, effective
  **2026-09-14**. Both identities/dates are recorded, and runtime freshness
  explicitly requests review of the current label. No new DDI rule uses this
  discrepant label as its evidence source.

## Source and license boundaries

- RxNorm normalized names and RXCUIs are provided by the U.S. National Library
  of Medicine. NLM does not endorse this project. See
  [RxNav terms](https://lhncbc.nlm.nih.gov/RxNav/TermsofService.html).
- openFDA label records are transformed FDA Structured Product Label data. Each
  generated record retains its SPL SET ID, effective date, API query, and a
  DailyMed link. See <https://open.fda.gov/apis/drug/label/> and
  <https://open.fda.gov/terms/>.
- openFDA states CC0/public-domain use unless otherwise noted, with possible
  third-party-rights exceptions. This snapshot does not claim to relicense
  every manufacturer work. Attribution and source links are retained. DailyMed
  XML is used for identity/version verification; XML files, images, and logos
  are not redistributed here. Only non-proprietary RxNorm name/identifier
  content is used; RxClass/SNOMED content is not imported.
- The high-priority DDI set records normalized facts from Phansalkar et al.
  (JAMIA 2012, doi:10.1136/amiajnl-2011-000612). It is a small historical
  consensus starter set, not a current or comprehensive interaction database.
- No DrugBank, Micromedex, First Databank, CredibleMeds, or other restricted
  commercial content is copied into this directory.

## Safety contract

The data supports evidence lookup and limited screening only. A negative result
does not establish that a drug, dose, duration, combination, or probiotic is
safe or appropriate. The application must not convert this data into an order,
prescription, start/stop instruction, or patient-specific dose without qualified
clinical review and the required patient information.

Raw official sections may contain general dosing information, but the runtime
does not select a patient-specific drug, dose, course, or start/stop action.
U.S. product labels are not a substitute for current local product labeling or
qualified clinical review. A covered drug is not evidence that all its
interactions, products, routes, brands, or combinations have been covered.
