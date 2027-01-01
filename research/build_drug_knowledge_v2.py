"""Collect a bounded, auditable public-label snapshot without modifying v1.

Only the Python standard library is required. Requests are serial and throttled;
successful per-drug checkpoints can be reused without pretending they are fresh.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

from research.build_drug_knowledge_v1 import (
    ROOT, USER_AGENT, _aliases, _read_json, _rxnorm_lookup,
    _select_openfda_label, _sha256, _write_database,
)

DATA = ROOT / "data" / "pharmacy_knowledge"
SNAPSHOT = DATA / "openfda_label_evidence_v2.json"
CHECKPOINT = DATA / "collection_checkpoint_v2.json"
SEED = DATA / "medication_seed_v2.json"
RULE_SPECS = DATA / "reviewed_ddi_specs_v2.json"

# One entry per ingredient or clinically distinct fixed combination, not per
# brand, salt, strength, package or route. Categories are local navigation tags.
ADDITIONS = [
    ("esomeprazole", "埃索美拉唑", "ESOMEPRAZOLE MAGNESIUM", "ORAL", "gastrointestinal"),
    ("lansoprazole", "兰索拉唑", "LANSOPRAZOLE", "ORAL", "gastrointestinal"),
    ("famotidine", "法莫替丁", "FAMOTIDINE", "ORAL", "gastrointestinal"),
    ("sucralfate", "硫糖铝", "SUCRALFATE", "ORAL", "gastrointestinal"),
    ("lactulose", "乳果糖", "LACTULOSE", "ORAL", "gastrointestinal"),
    ("linaclotide", "利那洛肽", "LINACLOTIDE", "ORAL", "gastrointestinal"),
    ("lubiprostone", "鲁比前列酮", "LUBIPROSTONE", "ORAL", "gastrointestinal"),
    ("prucalopride", "普芦卡必利", "PRUCALOPRIDE", "ORAL", "gastrointestinal"),
    ("ursodiol", "熊去氧胆酸", "URSODIOL", "ORAL", "gastrointestinal"),
    ("sulfasalazine", "柳氮磺吡啶", "SULFASALAZINE", "ORAL", "gastrointestinal"),
    ("fidaxomicin", "非达霉素", "FIDAXOMICIN", "ORAL", "antibiotic"),
    ("azithromycin", "阿奇霉素", "AZITHROMYCIN", "ORAL", "antibiotic"),
    ("levofloxacin", "左氧氟沙星", "LEVOFLOXACIN", "ORAL", "antibiotic"),
    ("doxycycline", "多西环素", "DOXYCYCLINE HYCLATE", "ORAL", "antibiotic"),
    ("clindamycin", "克林霉素", "CLINDAMYCIN HYDROCHLORIDE", "ORAL", "antibiotic"),
    ("cephalexin", "头孢氨苄", "CEPHALEXIN", "ORAL", "antibiotic"),
    ("ceftriaxone", "头孢曲松", "CEFTRIAXONE SODIUM", "INTRAVENOUS", "antibiotic"),
    ("cefepime", "头孢吡肟", "CEFEPIME", "INTRAVENOUS", "antibiotic"),
    ("meropenem", "美罗培南", "MEROPENEM", "INTRAVENOUS", "antibiotic"),
    ("nitrofurantoin", "呋喃妥因", "NITROFURANTOIN (MONOHYDRATE/MACROCRYSTALS)", "ORAL", "antibiotic"),
    ("voriconazole", "伏立康唑", "VORICONAZOLE", "ORAL", "antiinfective_other"),
    ("posaconazole", "泊沙康唑", "POSACONAZOLE", "ORAL", "antiinfective_other"),
    ("acyclovir", "阿昔洛韦", "ACYCLOVIR", "ORAL", "antiinfective_other"),
    ("valacyclovir", "伐昔洛韦", "VALACYCLOVIR HYDROCHLORIDE", "ORAL", "antiinfective_other"),
    ("entecavir", "恩替卡韦", "ENTECAVIR", "ORAL", "antiinfective_other"),
    ("ritonavir", "利托那韦", "RITONAVIR", "ORAL", "antiinfective_other"),
    ("capecitabine", "卡培他滨", "CAPECITABINE", "ORAL", "oncology"),
    ("fluorouracil", "氟尿嘧啶", "FLUOROURACIL", "INTRAVENOUS", "oncology"),
    ("oxaliplatin", "奥沙利铂", "OXALIPLATIN", "INTRAVENOUS", "oncology"),
    ("cisplatin", "顺铂", "CISPLATIN", "INTRAVENOUS", "oncology"),
    ("carboplatin", "卡铂", "CARBOPLATIN", "INTRAVENOUS", "oncology"),
    ("paclitaxel", "紫杉醇", "PACLITAXEL", "INTRAVENOUS", "oncology"),
    ("docetaxel", "多西他赛", "DOCETAXEL", "INTRAVENOUS", "oncology"),
    ("gemcitabine", "吉西他滨", "GEMCITABINE", "INTRAVENOUS", "oncology"),
    ("cyclophosphamide", "环磷酰胺", "CYCLOPHOSPHAMIDE", "ORAL", "oncology"),
    ("pemetrexed", "培美曲塞", "PEMETREXED", "INTRAVENOUS", "oncology"),
    ("imatinib", "伊马替尼", "IMATINIB MESYLATE", "ORAL", "oncology"),
    ("dasatinib", "达沙替尼", "DASATINIB", "ORAL", "oncology"),
    ("osimertinib", "奥希替尼", "OSIMERTINIB", "ORAL", "oncology"),
    ("olaparib", "奥拉帕利", "OLAPARIB", "ORAL", "oncology"),
    ("venetoclax", "维奈克拉", "VENETOCLAX", "ORAL", "oncology"),
    ("ibrutinib", "伊布替尼", "IBRUTINIB", "ORAL", "oncology"),
    ("palbociclib", "哌柏西利", "PALBOCICLIB", "ORAL", "oncology"),
    ("tamoxifen", "他莫昔芬", "TAMOXIFEN CITRATE", "ORAL", "oncology"),
    ("letrozole", "来曲唑", "LETROZOLE", "ORAL", "oncology"),
    ("anastrozole", "阿那曲唑", "ANASTROZOLE", "ORAL", "oncology"),
    ("pembrolizumab", "帕博利珠单抗", "PEMBROLIZUMAB", "INTRAVENOUS", "oncology"),
    ("nivolumab", "纳武利尤单抗", "NIVOLUMAB", "INTRAVENOUS", "oncology"),
    ("bevacizumab", "贝伐珠单抗", "BEVACIZUMAB", "INTRAVENOUS", "oncology"),
    ("ondansetron", "昂丹司琼", "ONDANSETRON", "ORAL", "supportive"),
    ("metoclopramide", "甲氧氯普胺", "METOCLOPRAMIDE", "ORAL", "supportive"),
    ("aprepitant", "阿瑞匹坦", "APREPITANT", "ORAL", "supportive"),
    ("dexamethasone", "地塞米松", "DEXAMETHASONE", "ORAL", "supportive"),
    ("olanzapine", "奥氮平", "OLANZAPINE", "ORAL", "supportive"),
    ("filgrastim", "非格司亭", "FILGRASTIM", "SUBCUTANEOUS", "supportive"),
    ("allopurinol", "别嘌醇", "ALLOPURINOL", "ORAL", "supportive"),
    ("losartan", "氯沙坦", "LOSARTAN POTASSIUM", "ORAL", "cardiometabolic"),
    ("valsartan", "缬沙坦", "VALSARTAN", "ORAL", "cardiometabolic"),
    ("amlodipine", "氨氯地平", "AMLODIPINE BESYLATE", "ORAL", "cardiometabolic"),
    ("metoprolol", "美托洛尔", "METOPROLOL TARTRATE", "ORAL", "cardiometabolic"),
    ("carvedilol", "卡维地洛", "CARVEDILOL", "ORAL", "cardiometabolic"),
    ("furosemide", "呋塞米", "FUROSEMIDE", "ORAL", "cardiometabolic"),
    ("hydrochlorothiazide", "氢氯噻嗪", "HYDROCHLOROTHIAZIDE", "ORAL", "cardiometabolic"),
    ("rosuvastatin", "瑞舒伐他汀", "ROSUVASTATIN CALCIUM", "ORAL", "cardiometabolic"),
    ("empagliflozin", "恩格列净", "EMPAGLIFLOZIN", "ORAL", "cardiometabolic"),
    ("dapagliflozin", "达格列净", "DAPAGLIFLOZIN", "ORAL", "cardiometabolic"),
    ("sitagliptin", "西格列汀", "SITAGLIPTIN PHOSPHATE", "ORAL", "cardiometabolic"),
    ("semaglutide", "司美格鲁肽", "SEMAGLUTIDE", "SUBCUTANEOUS", "cardiometabolic"),
    ("levothyroxine", "左甲状腺素", "LEVOTHYROXINE SODIUM", "ORAL", "cardiometabolic"),
    ("dabigatran", "达比加群", "DABIGATRAN ETEXILATE MESYLATE", "ORAL", "antithrombotic"),
    ("edoxaban", "艾多沙班", "EDOXABAN TOSYLATE", "ORAL", "antithrombotic"),
    ("enoxaparin", "依诺肝素", "ENOXAPARIN SODIUM", "SUBCUTANEOUS", "antithrombotic"),
    ("ticagrelor", "替格瑞洛", "TICAGRELOR", "ORAL", "antithrombotic"),
    ("ibuprofen", "布洛芬", "IBUPROFEN", "ORAL", "analgesic"),
    ("naproxen", "萘普生", "NAPROXEN", "ORAL", "analgesic"),
    ("celecoxib", "塞来昔布", "CELECOXIB", "ORAL", "analgesic"),
    ("morphine", "吗啡", "MORPHINE SULFATE", "ORAL", "analgesic"),
    ("oxycodone", "羟考酮", "OXYCODONE HYDROCHLORIDE", "ORAL", "analgesic"),
    ("gabapentin", "加巴喷丁", "GABAPENTIN", "ORAL", "analgesic"),
    ("pregabalin", "普瑞巴林", "PREGABALIN", "ORAL", "analgesic"),
    ("lorazepam", "劳拉西泮", "LORAZEPAM", "ORAL", "neuropsychiatric"),
    ("valproic_acid", "丙戊酸", "VALPROIC ACID", "ORAL", "neuropsychiatric"),
]

LEGACY_CATEGORIES = {
    "gastrointestinal": "omeprazole pantoprazole mesalamine budesonide",
    "oncology": "irinotecan methotrexate mercaptopurine",
    "antibiotic": "amoxicillin clarithromycin ciprofloxacin metronidazole rifampin trimethoprim_sulfamethoxazole linezolid rifaximin vancomycin",
    "antiinfective_other": "fluconazole itraconazole atazanavir",
    "antithrombotic": "aspirin warfarin apixaban rivaroxaban clopidogrel",
    "cardiometabolic": "metformin digoxin amiodarone simvastatin atorvastatin nitroglycerin spironolactone lisinopril potassium_chloride sildenafil",
    "neuropsychiatric": "carbamazepine phenytoin sertraline fluoxetine tizanidine ramelteon",
    "analgesic": "tramadol",
    "supportive": "prednisone febuxostat",
    "immunosuppressant": "tacrolimus cyclosporine azathioprine",
}
REFRESH_FOR_RULES = {"apixaban", "rivaroxaban", "clopidogrel", "spironolactone"}


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def make_seed() -> dict[str, Any]:
    legacy = _read_json(DATA / "medication_seed_v1.json")
    medications = deepcopy(legacy["medications"])
    for drug_id, zh, generic, route, category in ADDITIONS:
        medications.append({
            "drug_id": drug_id, "display_name": drug_id.replace("_", " ").title(),
            "rxnorm_query": drug_id.replace("_", " "),
            "openfda_generic_names": [generic], "route_preferences": [route],
            "aliases": [zh], "category": category,
        })
    category_by_id = {drug: category for category, drugs in LEGACY_CATEGORIES.items()
                      for drug in drugs.split()}
    for medication in medications:
        medication.setdefault("category", category_by_id[medication["drug_id"]]
                              if medication["drug_id"] in category_by_id else "other")
        if medication["drug_id"] == "osimertinib":
            medication["reviewed_spl_set_id"] = "5e81b4a7-b971-45e1-9c31-29cea8c87ce7"
            medication["identity_review_url"] = "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=5e81b4a7-b971-45e1-9c31-29cea8c87ce7"
    ids = [item["drug_id"] for item in medications]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate medication seed IDs")
    return {"schema_version": "2.0", "dataset_id": "goa_medication_label_seed_v2",
            "category_system": "local editorial navigation; not RxClass or ATC",
            "medications": medications}


class AuditedFetcher:
    def __init__(self, ledger: list[dict[str, Any]], timeout: float = 30,
                 delay: float = 0.3):
        self.ledger, self.timeout, self.delay = ledger, timeout, max(0.3, delay)

    def raw(self, url: str) -> bytes:
        last_error = None
        for attempt in range(1, 4):
            time.sleep(self.delay)
            event = {"url": url, "retrieved_at": now_iso(), "attempt": attempt}
            try:
                request = Request(url, headers={"User-Agent": USER_AGENT})
                with urlopen(request, timeout=self.timeout) as response:
                    raw = response.read()
                    event.update(status=response.status, byte_count=len(raw),
                                 response_sha256=hashlib.sha256(raw).hexdigest())
                self.ledger.append(event)
                return raw
            except (HTTPError, URLError, TimeoutError) as exc:
                last_error = exc
                event.update(status=getattr(exc, "code", None), error=str(exc))
                self.ledger.append(event)
                if isinstance(exc, HTTPError) and exc.code == 404:
                    return b"{}"
                if isinstance(exc, HTTPError) and exc.code not in {429, 500, 502, 503, 504}:
                    break
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Public-source retrieval failed: {url}: {last_error}")

    def __call__(self, url: str) -> dict[str, Any]:
        payload = json.loads(self.raw(url))
        if not isinstance(payload, dict):
            raise ValueError(f"Expected JSON object at {url}")
        return payload


def _pinned_label_without_harmonization(seed: dict[str, Any], fetcher: Any) -> tuple[dict, list[str]]:
    """Resolve only an explicitly reviewed SET ID, never an arbitrary text hit.

    openFDA occasionally has SPL text but no harmonized product identifiers.
    Cross-check the identity with structured DailyMed XML and preserve both
    versions/dates, which may differ. The label text still comes from openFDA.
    """
    set_id = seed["reviewed_spl_set_id"]
    url = "https://api.fda.gov/drug/label.json?" + urlencode({"search": f"set_id:{set_id}", "limit": 1})
    results = fetcher(url).get("results", [])
    if len(results) != 1 or results[0].get("set_id") != set_id:
        raise ValueError("Reviewed SET ID did not return exactly one matching SPL")
    record = deepcopy(results[0])
    xml_url = f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{set_id}.xml"
    raw = fetcher.raw(xml_url)
    root = ET.fromstring(raw)
    ns = {"h": "urn:hl7-org:v3"}
    identity = root.find("h:setId", ns)
    names = sorted({node.text.strip() for node in root.findall(".//h:genericMedicine/h:name", ns) if node.text})
    routes = sorted({node.get("displayName", "").upper() for node in root.findall(".//h:routeCode", ns)})
    query = seed["rxnorm_query"].casefold()
    elements = " ".join(record.get("spl_product_data_elements", [])).casefold()
    directions = " ".join(record.get("dosage_and_administration", [])).casefold()
    if (identity is None or identity.get("root") != set_id or
            query not in {name.casefold() for name in names} or query not in elements or
            seed["route_preferences"] != ["ORAL"] or "ORAL" not in routes or
            not re.search(r"\boral(?:ly)?\b", directions)):
        raise ValueError("Pinned SPL ingredient/route identity could not be verified")
    brands = sorted({node.text.strip() for node in root.findall(".//h:manufacturedProduct/h:name", ns)
                     if node.text and node.text.strip().casefold() in elements})
    doc_code = root.find("h:code", ns)
    if doc_code is None or doc_code.get("displayName") != "HUMAN PRESCRIPTION DRUG LABEL":
        raise ValueError("Pinned DailyMed product is not a human prescription label")
    record["openfda"] = {"generic_name": names, "brand_name": brands, "route": routes,
                         "product_type": ["HUMAN PRESCRIPTION DRUG"], "spl_set_id": [set_id]}
    label, _ = _select_openfda_label(seed, fetcher=lambda _: {"results": [record]}, api_key=None)
    metadata = label["metadata"]
    metadata.update(query_url=url, harmonized_fields_missing=True,
                    identity_metadata_source="DailyMed SPL XML verified against openFDA product text",
                    identity_metadata_url=xml_url,
                    identity_metadata_sha256=hashlib.sha256(raw).hexdigest(),
                    identity_metadata_effective_time=root.find("h:effectiveTime", ns).get("value"),
                    identity_metadata_version=root.find("h:versionNumber", ns).get("value"))
    metadata.pop("selected_metadata_sha256", None)
    metadata["selected_metadata_sha256"] = _sha256(metadata)
    return label, [url]


def collect_record(seed: dict[str, Any], fetcher: Any) -> dict[str, Any]:
    rxnorm = _rxnorm_lookup(seed, fetcher=fetcher)
    if rxnorm["tty"] not in {"IN", "PIN", "MIN"}:
        raise ValueError("RxNorm query did not resolve to an ingredient concept")
    lookup_failure = None
    try:
        label, queries = _select_openfda_label(seed, fetcher=fetcher, api_key=None)
    except ValueError as exc:
        if not seed.get("reviewed_spl_set_id"):
            raise
        lookup_failure = str(exc)
        label, queries = _pinned_label_without_harmonization(seed, fetcher)
    record = {
        "drug_id": seed["drug_id"], "display_name": seed["display_name"],
        "aliases": _aliases(seed, rxnorm, label), "rxnorm": rxnorm,
        "openfda": label["metadata"], "label_sections": label["sections"],
        "attempted_openfda_query_urls": queries, "retrieved_at": now_iso(),
        "category": seed["category"],
    }
    if lookup_failure:
        record["exact_generic_lookup_failure"] = lookup_failure
    record["record_sha256"] = _sha256(record)
    return record


def collect_dailymed(record: dict[str, Any], fetcher: AuditedFetcher) -> dict[str, Any]:
    set_id = record["openfda"]["set_id"]
    url = f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{set_id}.xml"
    raw = fetcher.raw(url)
    root = ET.fromstring(raw)
    namespace = {"h": "urn:hl7-org:v3"}
    identity = root.find("h:setId", namespace)
    version = root.find("h:versionNumber", namespace)
    effective = root.find("h:effectiveTime", namespace)
    if identity is None or identity.get("root", "").lower() != set_id.lower():
        raise ValueError("DailyMed SPL set ID does not match the selected label")
    return {"url": url, "set_id": set_id, "retrieved_at": now_iso(),
            "response_sha256": hashlib.sha256(raw).hexdigest(),
            "version": version.get("value") if version is not None else None,
            "effective_time": effective.get("value") if effective is not None else None,
            "matches_openfda_version": version is not None and
            version.get("value") == record["openfda"]["version"],
            "role": "Independent SPL identity/version verification; XML not redistributed"}


def assemble_snapshot(seed: dict[str, Any], legacy: dict[str, Any],
                      checkpoint: dict[str, Any]) -> dict[str, Any]:
    original = {r["drug_id"]: r for r in legacy["records"]}
    new = {k: v for k, v in checkpoint["records"].items() if k not in original}
    records = sorted([*deepcopy(list(original.values())), *new.values()],
                     key=lambda record: record["drug_id"])
    rxcuids = [r["rxnorm"]["rxcui"] for r in records]
    if len(rxcuids) != len(set(rxcuids)):
        raise ValueError("Repeated RxNorm ingredient concept; do not inflate coverage")
    requested = {item["drug_id"] for item in seed["medications"]}
    failures = [{"drug_id": drug, "error": checkpoint["failures"].get(drug, "not collected")}
                for drug in sorted(requested - original.keys() - new.keys())]
    inventory = {}
    for item in seed["medications"]:
        drug = item["drug_id"]
        if drug not in original and drug not in new:
            continue
        record = original.get(drug) or new[drug]
        inventory[drug] = {
            "category": item["category"], "reviewed_routes": item["route_preferences"],
            "retrieved_at": record.get("retrieved_at", legacy["generated_at"]),
            "origin": "preserved_v1" if drug in original else "collected_v2",
            "label_effective_time": record["openfda"]["effective_time"],
            "dailymed_verification": checkpoint["dailymed"].get(drug),
        }
    generated = now_iso()
    result = {**deepcopy(legacy), "schema_version": "2.0",
              "dataset_id": "goa_openfda_label_evidence_v2", "generated_at": generated,
              "seed_dataset_id": seed["dataset_id"],
              "scope_note": "Bounded U.S. product labels; not a prescribing or exhaustive DDI database.",
              "expires_at": (datetime.fromisoformat(generated) + timedelta(days=35)).isoformat(),
              "refresh_interval_days": 35,
              "records": records, "records_sha256": _sha256(records),
              "failures": failures, "drug_inventory": inventory,
              "drug_inventory_sha256": _sha256(inventory),
              "source_versions": {"legacy": legacy["source_versions"],
                                  "rxnorm_v2": checkpoint.get("rxnorm_version"),
                                  "collection_completed_at": generated},
              "legacy_preservation": {"record_count": len(original),
                                      "records_sha256": legacy["records_sha256"],
                                      "file_sha256": hashlib.sha256((DATA / "openfda_label_evidence_v1.json").read_bytes()).hexdigest()},
              "coverage": {"requested_medication_count": len(requested),
                           "label_record_count": len(records), "failure_count": len(failures),
                           "complete": not failures, "comprehensive_drug_coverage": False,
                           "preserved_v1_count": len(original), "new_v2_count": len(new),
                           "category_counts": dict(sorted(Counter(v["category"] for v in inventory.values()).items()))}}
    return result


def collect(*, timeout: float = 30, delay: float = 0.3, refresh: bool = False) -> dict[str, Any]:
    seed = make_seed()
    _write_database(SEED, seed)
    legacy = _read_json(DATA / "openfda_label_evidence_v1.json")
    if CHECKPOINT.exists() and not refresh:
        checkpoint = _read_json(CHECKPOINT)
    else:
        checkpoint = {"records": {}, "failures": {}, "requests": [], "dailymed": {},
                      "dailymed_failures": {}, "started_at": now_iso()}
    if "validation_failures" not in checkpoint:
        checkpoint["validation_failures"] = [
            {"drug_id": drug, "source": "dailymed", "error": error,
             "noted_at": now_iso(), "historical_failure": True}
            for drug, error in checkpoint["dailymed_failures"].items()
        ] + [{"drug_id": drug, "source": "rxnorm_or_openfda", "error": error,
              "noted_at": now_iso(), "historical_failure": True}
             for drug, error in checkpoint["failures"].items()]
    fetcher = AuditedFetcher(checkpoint["requests"], timeout, delay)
    if "rxnorm_version" not in checkpoint:
        try:
            checkpoint["rxnorm_version"] = fetcher("https://rxnav.nlm.nih.gov/REST/version.json")
        finally:
            _write_database(CHECKPOINT, checkpoint)
    original_ids = {r["drug_id"] for r in legacy["records"]}
    wanted = [item for item in seed["medications"]
              if item["drug_id"] not in original_ids or item["drug_id"] in REFRESH_FOR_RULES]
    for index, item in enumerate(wanted, 1):
        drug = item["drug_id"]
        print(f"[{index}/{len(wanted)}] {drug}", flush=True)
        try:
            if drug not in checkpoint["records"]:
                checkpoint["records"][drug] = collect_record(item, fetcher)
            checkpoint["failures"].pop(drug, None)
            if drug not in checkpoint["dailymed"]:
                try:
                    checkpoint["dailymed"][drug] = collect_dailymed(checkpoint["records"][drug], fetcher)
                    checkpoint["dailymed_failures"].pop(drug, None)
                except (RuntimeError, ValueError, ET.ParseError) as exc:
                    checkpoint["dailymed_failures"][drug] = str(exc)
                    checkpoint["validation_failures"].append({"drug_id": drug,
                        "source": "dailymed", "error": str(exc), "noted_at": now_iso()})
                    print(f"  DAILYMED UNVERIFIED: {exc}", flush=True)
        except (RuntimeError, ValueError) as exc:
            checkpoint["failures"][drug] = str(exc)
            checkpoint["validation_failures"].append({"drug_id": drug,
                "source": "rxnorm_or_openfda", "error": str(exc), "noted_at": now_iso()})
            print(f"  FAILED: {exc}", flush=True)
        _write_database(CHECKPOINT, checkpoint)
    snapshot = assemble_snapshot(seed, legacy, checkpoint)
    _write_database(SNAPSHOT, snapshot)
    return snapshot


def build_rules(specs: dict[str, Any], checkpoint: dict[str, Any],
                legacy: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(legacy)
    result.update(schema_version="2.0", dataset_id="goa_label_backed_ddi_v2",
                  generated_at=now_iso(), scope_note="Historical ONC subset plus individually verified SPL rules.")
    result["screening_contract"] = {
        "severity": "rule_specific_not_blanket_contraindication",
        "negative_result_excludes_other_interactions": False,
        "requires_current_label_and_clinician_review": True,
        "allows_automatic_medication_change": False,
    }
    result["additional_source"] = {"source_id": "LABEL_BACKED_DDI_V2",
                                   "url": "https://open.fda.gov/apis/drug/label/",
                                   "title": "Individually reviewed product-label interactions"}
    failures = []
    for spec in specs["rules"]:
        try:
            record = checkpoint["records"][spec["evidence_drug_id"]]
            if _sha256({key: value for key, value in record.items() if key != "record_sha256"}) != record["record_sha256"]:
                raise ValueError("Collected evidence record failed its hash check")
            section_text = "\n".join(record["label_sections"][spec["evidence_section"]])
            normalized = re.sub(r"\s+", " ", section_text).strip()
            excerpt = spec["verified_excerpt"]
            if excerpt not in normalized:
                raise ValueError("Reviewed evidence excerpt no longer matches the selected SPL")
            if not all(re.search(pattern, normalized, re.I) for pattern in spec["verification_patterns"]):
                raise ValueError("Required interaction evidence is missing")
            rule = {k: deepcopy(v) for k, v in spec.items()
                    if k not in {"evidence_drug_id", "evidence_section", "verification_patterns", "verified_excerpt",
                                 "left_members", "right_members"}}
            rule.update(screening_supported=True,
                        left_group_id=spec["rule_id"] + "_left",
                        right_group_id=spec["rule_id"] + "_right")
            for side in ("left", "right"):
                result["drug_groups"].append({"group_id": rule[side + "_group_id"],
                                             "members": spec[side + "_members"]})
            rule["evidence"] = {"source_id": "LABEL_BACKED_DDI_V2",
                                "drug_id": record["drug_id"], "section": spec["evidence_section"],
                                "excerpt": excerpt, "section_sha256": _sha256(section_text),
                                "record_sha256": record["record_sha256"],
                                "retrieved_at": record["retrieved_at"],
                                "set_id": record["openfda"]["set_id"],
                                "spl_version": record["openfda"]["version"],
                                "effective_time": record["openfda"]["effective_time"],
                                "url": record["openfda"]["dailymed_url"],
                                "query_url": record["openfda"]["query_url"]}
            result["rules"].append(rule)
        except (KeyError, ValueError) as exc:
            failures.append({"rule_id": spec["rule_id"], "error": str(exc)})
    result["rule_failures"] = failures
    result["coverage"] = {"preserved_v1_rule_count": len(legacy["rules"]),
                          "new_label_backed_rule_count": len(result["rules"]) - len(legacy["rules"]),
                          "failure_count": len(failures)}
    result["rules_sha256"] = _sha256(result["rules"])
    result["drug_groups_sha256"] = _sha256(result["drug_groups"])
    return result


def write_manifest() -> None:
    checkpoint = _read_json(CHECKPOINT)
    files = [SEED, SNAPSHOT, CHECKPOINT, DATA / "high_priority_ddi_v2.json", RULE_SPECS]
    manifest = {
        "schema_version": "2.0", "generated_at": now_iso(),
        "files": {path.name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                               "bytes": path.stat().st_size} for path in files if path.exists()},
        "network_request_count": len(checkpoint["requests"]),
        "request_failure_count": sum("error" in event for event in checkpoint["requests"]),
        "unresolved_label_failures": checkpoint["failures"],
        "unresolved_dailymed_failures": checkpoint["dailymed_failures"],
        "validation_failure_history": checkpoint.get("validation_failures", []),
        "licenses": [
            {"url": "https://open.fda.gov/terms/", "scope": "CC0 unless otherwise noted; third-party rights can apply"},
            {"url": "https://lhncbc.nlm.nih.gov/RxNav/TermsofService.html", "scope": "Non-proprietary RxNorm names and identifiers; no RxClass content"},
            {"url": "https://www.nlm.nih.gov/web_policies.html", "scope": "DailyMed identity verification only; no SPL images or logos copied"},
        ],
        "attribution": "Data provided by FDA/openFDA and NLM/RxNorm/DailyMed; neither endorses this product.",
    }
    _write_database(DATA / "source_manifest_v2.json", manifest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--rules-only", action="store_true")
    parser.add_argument("--refresh", action="store_true", help="Refetch v2 records; v1 stays immutable")
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--delay", type=float, default=0.3)
    args = parser.parse_args()
    snapshot = (_read_json(SNAPSHOT) if args.rules_only else
                collect(timeout=args.timeout, delay=args.delay, refresh=args.refresh))
    rule_failures = []
    if not args.collect_only:
        rules = build_rules(_read_json(RULE_SPECS), _read_json(CHECKPOINT),
                            _read_json(DATA / "high_priority_ddi_v1.json"))
        _write_database(DATA / "high_priority_ddi_v2.json", rules)
        rule_failures = rules["rule_failures"]
        print(json.dumps(rules["coverage"], indent=2), flush=True)
    write_manifest()
    print(json.dumps(snapshot["coverage"], indent=2), flush=True)
    return 1 if snapshot["failures"] or rule_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
