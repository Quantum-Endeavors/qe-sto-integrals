"""scan_image.py finds planted secrets. The fake ones are put together here, so this file has none itself."""

import hashlib
import io
import json
import random
import string
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from scan_image import scan  # noqa: E402

rng = random.Random(1)
TOKEN = "gh" + "p_" + "".join(rng.choices(string.ascii_letters + string.digits, k=36))
QE_TOKEN = "qe" + "u_" + "".join(rng.choices(string.ascii_letters + string.digits, k=43))
KEY = "-----BEGIN OPENSSH " + "PRIVATE KEY-----\n" + "b3BlbnNzaC1rZXktdjEA" * 8 + "\n-----END OPENSSH " + "PRIVATE KEY-----\n"
DB_URL = "postgresql+psycopg" + "://eri_app:" + "Zk4Tq9Lw2Xv7" + "@db.internal:5432/eri"


def layer(files: dict[str, str], mode: str) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode=mode) as tar:
        for name, text in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(text)
            tar.addfile(info, io.BytesIO(text.encode()))
    return out.getvalue()


def found(layers: list[dict[str, str]], env: str = "PATH=/usr/bin", mode: str = "w:gz") -> list[str]:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "blobs/sha256").mkdir(parents=True)

        def put(data: bytes) -> dict:
            digest = hashlib.sha256(data).hexdigest()
            (root / "blobs/sha256" / digest).write_bytes(data)
            return {"digest": f"sha256:{digest}"}

        manifest = {
            "config": put(json.dumps({"config": {"Env": [env]}}).encode()),
            "layers": [put(layer(files, mode)) for files in layers],
        }
        (root / "index.json").write_text(json.dumps({"manifests": [put(json.dumps(manifest).encode())]}))
        return scan(root)


class ScanImage(unittest.TestCase):
    def test_clean(self):
        self.assertEqual(found([{"app/main.py": "print('hello')\n", "app/.env.example": "TOKEN=\n"}]), [])

    def test_token_in_a_file(self):
        for mode in ("w", "w:gz"):
            hits = found([{"app/run.sh": f"export X={TOKEN}\n"}], mode=mode)
            self.assertEqual(len(hits), 1)
            self.assertIn("/app/run.sh", hits[0])
            self.assertNotIn(TOKEN, hits[0])

    def test_our_own_token_and_database_url(self):
        self.assertTrue(found([{"a.txt": QE_TOKEN + "\n"}])[0].startswith("qe-eri-token"))
        self.assertTrue(found([{"a.txt": DB_URL + "\n"}])[0].startswith("database-url-password"))

    def test_file_deleted_by_a_later_layer(self):
        self.assertTrue(found([{"root/x": TOKEN}, {"root/.wh.x": ""}]))

    def test_environment(self):
        self.assertIn("image configuration", found([{"a": "b"}], env=f"GH_TOKEN={TOKEN}")[0])

    def test_ssh_host_key(self):
        hits = found([{"etc/ssh/ssh_host_rsa_key": KEY, "etc/ssh/ssh_host_rsa_key.pub": "ssh-rsa AAAA"}])
        self.assertEqual([h.split(":")[0] for h in hits], ["credential file", "private-key"])

    def test_credential_file_without_a_known_pattern(self):
        self.assertTrue(found([{"home/u/.env": "PIN=1234\n"}])[0].startswith("credential file"))


if __name__ == "__main__":
    unittest.main()
