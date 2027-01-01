"""Verify reviewed SET IDs and short interaction anchors against DailyMed XML.

Only downloads public SPLs, never sends patient data. Writes a separate candidate
audit; a new label version must be reviewed rather than promoted automatically.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime
from hashlib import sha256
import json
from pathlib import Path
import re
from uuid import UUID
from xml.etree import ElementTree as ET

from research.build_drug_knowledge_v2 import AuditedFetcher
from src.drug_knowledge import load_label_database, load_ddi_database
from src.pharmacy_extension import INDEX_PATH


def normalized(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def check_xml(raw: bytes, product: dict, pairs: list[dict]) -> dict:
    if not raw or b"<!DOCTYPE" in raw.upper() or len(raw) > 32_000_000:
        raise ValueError("Unexpected SPL payload")
    root = ET.fromstring(raw)
    set_id = str(UUID(root.find("{*}setId").attrib["root"]))
    if set_id != product["set_id"]:
        raise ValueError("Different SPL SET ID")
    routes = sorted({n.attrib["displayName"].upper() for n in root.findall(".//{*}routeCode")
                     if n.get("displayName")})
    names = sorted({n.text.strip() for n in root.findall(".//{*}genericMedicine/{*}name")
                    if n.text})
    sections = {}
    for node in root.findall(".//{*}section"):
        code = node.find("{*}code")
        loinc = code.get("code") if code is not None else None
        heading = code.get("displayName") if code is not None else None
        if not heading or heading.upper() == "SPL UNCLASSIFIED SECTION":
            title = node.find("{*}title")
            heading = " ".join(" ".join(title.itertext()).split()) if title is not None else ""
            heading = heading or "SPL section " + (loinc or "without code")
        for tag in ("text", "excerpt"):
            body = node.find("{*}" + tag)
            if body is None:
                continue
            text = normalized(" ".join(body.itertext()))
            for pair in pairs:
                if normalized(pair["excerpt"]) in text:
                    sections.setdefault(pair["right"], {"code": loinc, "section": heading})
    return {
        "drug_id": product["drug_id"], "set_id": set_id,
        "xml_sha256": sha256(raw).hexdigest(),
        "version": int(root.find("{*}versionNumber").attrib["value"]),
        "effective_time": root.find("{*}effectiveTime").attrib["value"][:8],
        "routes": routes, "generic_names": names, "verified_anchors": sections,
        "missing_anchors": [p["right"] for p in pairs if p["right"] not in sections],
    }


def base_summary(entries: list[dict]) -> dict:
    labels = load_label_database()
    ddi = load_ddi_database()
    if labels.get("schema_version") != "2.0" or ddi.get("schema_version") != "2.0":
        raise ValueError("A base audit requires the original v2 label and rule snapshots")
    reviewed = {}
    for entry in entries:
        if entry.get("http_status") == 404:
            reviewed[entry["set_id"]] = {"retrieved_at": entry["retrieved_at"], "http_status": 404}
        else:
            reviewed[entry["set_id"]] = {
                key: entry[key] for key in ("version", "effective_time", "retrieved_at", "xml_sha256")
            }
    return {
        "version": 1, "records_sha256": labels["records_sha256"],
        "rules_sha256": ddi["rules_sha256"], "verified": reviewed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", required=True, type=Path)
    parser.add_argument("--check-base", action="store_true", help="Check retained v2 product and interaction sources.")
    parser.add_argument("--base-summary", type=Path, help="New file for a complete base audit only.")
    parser.add_argument("--only", nargs="+", help="Optional subset of drug IDs")
    args = parser.parse_args()
    if args.base_summary and (not args.check_base or args.only):
        parser.error("Summary requires --check-base without --only")
    index = json.loads(INDEX_PATH.read_bytes())
    if args.check_base:
        products = {}
        for record in load_label_database()["records"]:
            label = record["openfda"]
            products[record["drug_id"]] = {"drug_id": record["drug_id"], "set_id": label["set_id"]}
        for rule in load_ddi_database()["rules"]:
            evidence = rule.get("evidence")
            if evidence and evidence["set_id"] != products[evidence["drug_id"]]["set_id"]:
                drug = "ddi_" + evidence["drug_id"]
                products[drug] = {"drug_id": drug, "set_id": evidence["set_id"]}
        index = {"products": list(products.values()), "pairs": []}
    scope = [row for row in index["products"] if not args.only or row["drug_id"] in args.only]
    if args.only and set(args.only) != {row["drug_id"] for row in scope}:
        parser.error("Unknown drug ID")
    args.audit_dir.mkdir(parents=True, exist_ok=True)
    failed, entries = [], []
    ledger = []
    fetch = AuditedFetcher(ledger, timeout=25)
    for i, product in enumerate(scope, 1):
        name = product["drug_id"]
        if not re.fullmatch("[a-z][a-z0-9_]+", name):
            raise ValueError("Unexpected drug ID")
        pairs = [p for p in index["pairs"] if p["left"] == name]
        target = args.audit_dir / f"{name}.json"
        set_id = UUID(product["set_id"])
        url = f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{set_id}.xml"
        entry = sha256(json.dumps([product, pairs], sort_keys=True).encode()).hexdigest()
        try:
            if target.exists():
                item = json.loads(target.read_bytes())
                if item.get("scope_sha256") != entry:
                    raise ValueError("Review scope changed; use a new audit directory")
            else:
                raw = fetch.raw(url)
                if args.check_base and ledger[-1].get("status") == 404:
                    item = {"set_id": str(set_id), "drug_id": name, "http_status": 404}
                else:
                    item = check_xml(raw, product, pairs)
                item.update(url=url, retrieved_at=ledger[-1]["retrieved_at"], scope_sha256=entry)
                with target.open("x", encoding="utf-8") as stream:
                    json.dump(item, stream, ensure_ascii=False, sort_keys=True, indent=2)
            if item["set_id"] != product["set_id"]:
                raise ValueError("Changed item identity")
            entries.append(item)
            if args.check_base and item.get("http_status") == 404:
                print("SPL not retrievable; retaining unverified legacy entry:", name)
                continue
            effective = datetime.strptime(item["effective_time"], "%Y%m%d").date()
            if (item["missing_anchors"] or not item["routes"] or not item["generic_names"]
                    or ("updated" in product and effective > date.fromisoformat(product["updated"]))
                    or any(field in product and product[field] != item[field]
                           for field in ("version", "effective_time", "xml_sha256", "routes"))):
                failed.append(name)
                print(name, item["missing_anchors"], item["routes"], item["generic_names"], effective)
        except (ValueError, RuntimeError, KeyError, OSError, AttributeError, ET.ParseError) as error:
            failed.append(name)
            print(name, type(error).__name__, str(error)[:160])
        if i % 10 == 0:
            print(f"{i}/{len(scope)} reviewed", flush=True)
    print("Verification errors:", failed)
    if args.base_summary and not failed and len(entries) == len(scope):
        with args.base_summary.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(base_summary(entries), f, indent=2, sort_keys=True)
            f.write("\n")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
