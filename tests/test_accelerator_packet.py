import json
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_packet_has_every_manifest_file(tmp_path):
    out = tmp_path / "p.zip"
    subprocess.run([sys.executable, str(REPO / "scripts" / "build_accelerator_packet.py"), "--out", str(out)], check=True)
    z = zipfile.ZipFile(out)
    names = {n.split("/", 1)[1] for n in z.namelist()}
    manifest = json.loads(z.read("cost-architect-accelerator-packet/manifest.json"))
    for comp in manifest["components"]:
        assert comp["spec"].split(" ")[0] in names, comp["id"]
        assert comp["verify"] in names, comp["id"]
    for required in ("MASTER_PROMPT.md", "README.md", "tests/token_estimate_request.json", "skill/run_estimate.py"):
        assert required in names
    for line in z.read("cost-architect-accelerator-packet/tests/token_estimate_request.json").decode().splitlines():
        json.loads(line)
    json.loads(z.read("cost-architect-accelerator-packet/tests/skill_estimate.json"))
    assert any(n.startswith("data_products/archetypes/") for n in names)
