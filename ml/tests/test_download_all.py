"""Sequential dataset download queue: resume, skip, retry, space check."""

import http.server
import io
import json
import shutil
import tempfile
import threading
import unittest
import zipfile
from collections import namedtuple
from pathlib import Path
from unittest import mock

import yaml

from rakshak_ml.data import download_all


def _zip_bytes(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


class _Handler(http.server.BaseHTTPRequestHandler):
    files = {}
    log = []

    def log_message(self, *a):
        pass

    def _body(self):
        return self.files.get(self.path.split("?")[0])

    def do_HEAD(self):
        body = self._body()
        if body is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()

    def do_GET(self):
        body = self._body()
        if body is None:
            self.send_error(404)
            return
        rng = self.headers.get("Range")
        self.log.append(rng)
        if rng:
            start = int(rng.split("=")[1].split("-")[0])
            part = body[start:]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
            self.send_header("Content-Length", str(len(part)))
            self.end_headers()
            self.wfile.write(part)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class TestQueue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        cls.zip_a = _zip_bytes({"a.txt": "x" * 50000})
        cls.zip_rf = _zip_bytes({"data.yaml": "names: [person]\n", "train/images/.keep": ""})
        _Handler.files = {"/a.zip": cls.zip_a, "/rf.zip": cls.zip_rf, "/bad.zip": b"not a zip"}

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.drive = self.tmp / "drive"
        self.local = self.tmp / "local"
        self.sleep = mock.patch.object(download_all.time, "sleep", lambda s: None)
        self.sleep.start()

    def tearDown(self):
        self.sleep.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def q(self, *items):
        return [dict(about="test", **it) for it in items]

    def test_download_then_skip_on_rerun(self):
        queue = self.q(dict(name="a", kind="url", url=f"{self.base}/a.zip", dest="cache/a.zip"))
        r = download_all.run_queue(self.drive, queue=queue, tmp_dir=self.local, log=lambda *a: None)
        self.assertEqual(r[0]["status"], "downloaded")
        self.assertEqual((self.drive / "cache/a.zip").read_bytes(), self.zip_a)
        self.assertFalse((self.drive / "cache/a.zip.copying").exists())
        r = download_all.run_queue(self.drive, queue=queue, tmp_dir=self.local, log=lambda *a: None)
        self.assertEqual(r[0]["status"], "already in Drive")
        log = json.loads((self.drive / "cache" / "download_log.json").read_text())
        self.assertEqual(log["results"][0]["status"], "already in Drive")

    def test_resume_partial_download(self):
        self.local.mkdir(parents=True)
        (self.local / "a.zip.part").write_bytes(self.zip_a[:20000])
        _Handler.log.clear()
        queue = self.q(dict(name="a", kind="url", url=f"{self.base}/a.zip", dest="cache/a.zip"))
        r = download_all.run_queue(self.drive, queue=queue, tmp_dir=self.local, log=lambda *a: None)
        self.assertEqual(r[0]["status"], "downloaded")
        self.assertIn("bytes=20000-", _Handler.log)
        self.assertEqual((self.drive / "cache/a.zip").read_bytes(), self.zip_a)

    def test_failures_do_not_stop_the_queue(self):
        queue = self.q(dict(name="missing", kind="url", url=f"{self.base}/nope.zip", dest="cache/m.zip"),
                       dict(name="corrupt", kind="url", url=f"{self.base}/bad.zip", dest="cache/b.zip"),
                       dict(name="rf", kind="roboflow", dest="cache/roboflow/heridal.zip"),
                       dict(name="a", kind="url", url=f"{self.base}/a.zip", dest="cache/a.zip"))
        r = {x["name"]: x["status"] for x in download_all.run_queue(
            self.drive, queue=queue, tmp_dir=self.local, retries=2, log=lambda *a: None)}
        self.assertTrue(r["missing"].startswith("FAILED"))
        self.assertTrue(r["corrupt"].startswith("FAILED"))
        self.assertTrue(r["rf"].startswith("skipped: no ROBOFLOW_API_KEY"))
        self.assertEqual(r["a"], "downloaded")
        self.assertFalse((self.drive / "cache/b.zip").exists())

    def test_not_enough_drive_space(self):
        queue = self.q(dict(name="a", kind="url", url=f"{self.base}/a.zip", dest="cache/a.zip"))
        DU = namedtuple("DU", "total used free")
        with mock.patch.object(download_all.shutil, "disk_usage", lambda p: DU(10, 9, 1)):
            r = download_all.run_queue(self.drive, queue=queue, tmp_dir=self.local,
                                       log=lambda *a: None)
        self.assertIn("not enough Drive space", r[0]["status"])

    def test_roboflow_zip_then_training_uses_it_without_a_key(self):
        queue = self.q(dict(name="heridal", kind="roboflow", dest="cache/roboflow/heridal.zip"))
        r = download_all.run_queue(self.drive, queue=queue, tmp_dir=self.local, log=lambda *a: None,
                                   url_resolver=lambda item, key, log: f"{self.base}/rf.zip")
        self.assertEqual(r[0]["status"], "downloaded")
        from rakshak_ml.colab import build_config
        base = self.tmp / "base.yaml"
        base.write_text(yaml.safe_dump({"target": {}, "split": {}, "dataset_options": {}}))
        cfg = build_config(["heridal"], self.tmp / "work", cache=self.drive / "cache",
                           roboflow_key=None, base=base)
        (src,) = cfg["sources"]
        self.assertEqual((src["name"], src["format"]), ("heridal", "roboflow"))

    def test_queue_layout_matches_training_notebook(self):
        dests = {q["name"]: q["dest"] for q in download_all.QUEUE}
        self.assertEqual(dests["visdrone_train"], "cache/VisDrone2019-DET-train.zip")
        self.assertEqual(dests["kios_images"], "cache/kios/Images.zip")
        for n in ("heridal", "seadronessee", "uav_sar_human"):
            self.assertEqual(dests[n], f"cache/roboflow/{n}.zip")


if __name__ == "__main__":
    unittest.main()


class TestRoboflowVersionFallback(unittest.TestCase):
    """Roboflow refused HERIDAL v9 with HTTP 400 on 9 Dec: older versions are tried."""

    def test_falls_back_to_an_older_version(self):
        import io
        import urllib.error
        from unittest import mock
        from rakshak_ml.data import download_all as da, fetch

        def export(key, ws, proj, v, log=print):
            if v == 9:
                raise urllib.error.HTTPError("u", 400, "Bad Request", {},
                                             io.BytesIO(b'{"error": "too big for SECRETKEY"}'))
            return f"https://example/{proj}-v{v}.zip"

        logs = []
        with mock.patch.object(fetch, "roboflow_versions", return_value=[9, 8, 7]), \
                mock.patch.object(da, "roboflow_export_link", side_effect=export):
            url = da._source_url(dict(name="heridal", kind="roboflow"), "SECRETKEY", logs.append)
        self.assertEqual(url, "https://example/heridal-frmmn-v8.zip")
        self.assertTrue(any("version 9 refused" in l for l in logs))
        self.assertFalse(any("SECRETKEY" in l for l in logs))       # key never logged

    def test_every_version_refused_is_a_clear_error(self):
        import io
        import urllib.error
        from unittest import mock
        from rakshak_ml.data import download_all as da, fetch

        def export(key, ws, proj, v, log=print):
            raise urllib.error.HTTPError("u", 400, "Bad Request", {}, io.BytesIO(b"no"))

        with mock.patch.object(fetch, "roboflow_versions", return_value=[3, 2]), \
                mock.patch.object(da, "roboflow_export_link", side_effect=export):
            with self.assertRaises(RuntimeError) as cm:
                da._source_url(dict(name="heridal", kind="roboflow"), "k", lambda *_: None)
        self.assertIn("v3", str(cm.exception))
        self.assertIn("v2", str(cm.exception))
