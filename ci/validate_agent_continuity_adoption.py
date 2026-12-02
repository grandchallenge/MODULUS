"""Validate the exact local continuity adoption contract."""
import hashlib
import json
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "schemas/agent_continuity_adoption.schema.json"
BLOB = "b019881a54763a949613c8116260b729742867bd"

def validate(root=ROOT):
    payload = (root / SCHEMA).read_bytes()
    if hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest() != BLOB:
        raise ValueError("Pinned schema mismatch")
    schema = json.loads(payload)
    record = json.loads((root / ".gcl/agent-continuity.json").read_text())
    Draft202012Validator(schema).validate(record)
    expected = {
        "authority_commit": "7e6b61ddf77e2d73309657d089a98cae84cc735f",
        "schema_blob_sha": BLOB, "local_snapshot": SCHEMA,
        "local_snapshot_authoritative": False, "mutable_remote_fetch_allowed": False,
    }
    if (record["adoption_id"] != "MODULUS-GCL-AGENT-CONTINUITY-001"
        or record["repository"] != "grandchallenge/MODULUS"
        or record["local_validator"] != "ci/validate_agent_continuity_adoption.py"
        or record["specialization"] != "MODULUS-PROVIDER-CONTINUITY-001"
        or record["specialization_data"] != {"schema_binding": expected}
        or record["authority_preservation"] != {'authority_changed': False, 'benchmark_claim_authority_changed': False}):
        raise ValueError("Local adoption identity or authority mismatch")
    if "GCL-AGENT-CONTINUITY-001@1.0.0](https://github.com/grandchallenge/INTELLECT/blob/99b645f08888220e7d5f72186c79e94a99a983c9/governance/agent_execution/GCL-AGENT-CONTINUITY-001.md)" not in (root / "AGENTS.md").read_text():
        raise ValueError("Missing pinned instruction binding")

if __name__ == "__main__":
    validate()
    print("Continuity adoption PASS")
