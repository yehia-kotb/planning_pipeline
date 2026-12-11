"""Download and prepare every dataset automatically (made for Google Colab).

    python -m common.fetch all            # everything; skips what is already done
    python -m common.fetch ghent imopse   # only some datasets
    python -m common.fetch all --keep-raw # also keep the downloaded archives in data/downloads/

Each step is SKIPPED when its output already exists in the project folder
(on Colab: your Google Drive), so it runs once; later sessions start at once.

  jira   Public Jira Dataset v7 (Zenodo, 5.8 GB, MD5 checked) -> MongoDB on the
         local disk (or direct BSON reading) -> data/raw/jira_issues.jsonl.gz
  tawos  TAWOS (UCL figshare, 0.6 GB) -> MySQL on the local disk
         -> data/raw/tawos_issues.jsonl.gz
  ghent  Ghent DSLIB v3.4 (GitHub release, 0.14 GB) -> data/ghent/*.xlsx
         -> data/aleph/graphs.jsonl
  imopse iMOPSE d36 benchmark (36 .def files, GitHub) -> data/imopse/

Databases are installed on the machine's local disk (MongoDB from mongodb.org,
MySQL with apt) and are only needed for the one-time export.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

JIRA = {"url": "https://zenodo.org/records/15719919/files/2025-06-23%20ThePublicJiraDataset.zip?download=1",
        "md5": "02f85309d966092ea130ca0797aea795", "name": "ThePublicJiraDataset_v7.zip",
        "record": "https://zenodo.org/records/15719919 (v7, 2025-06-23)"}
TAWOS = {"url": "https://ndownloader.figshare.com/files/37806375", "size": 637550449, "name": "TAWOS.sql.zip",
         "record": "https://doi.org/10.5522/04/21308124"}
GHENT = {"url": "https://github.com/MarioVanhoucke/DSLIB-Dynamic-Scheduling-Empirical-Project-Library/"
                "releases/download/DSLIB_v3.4/DSLIB3.4.zip", "size": 137394368, "name": "DSLIB3.4.zip",
         "latest_api": "https://api.github.com/repos/MarioVanhoucke/DSLIB-Dynamic-Scheduling-Empirical-Project-Library/releases/latest"}
IMOPSE_BASE = "https://raw.githubusercontent.com/imopse/iMOPSE/HEAD/configurations/problems/MSRCPSP/d36/"
IMOPSE_D36 = """100_10_26_15 100_10_27_9_D2 100_10_47_9 100_10_48_15 100_10_64_9 100_10_65_15 100_20_22_15
100_20_23_9_D1 100_20_46_15 100_20_47_9 100_20_65_15 100_20_65_9 100_5_20_9_D3 100_5_22_15 100_5_46_15
100_5_48_9 100_5_64_15 100_5_64_9 200_10_128_15 200_10_135_9_D6 200_10_50_15 200_10_50_9 200_10_84_9
200_10_85_15 200_20_145_15 200_20_150_9_D5 200_20_54_15 200_20_55_9 200_20_97_15 200_20_97_9
200_40_130_9_D4 200_40_133_15 200_40_45_15 200_40_45_9 200_40_90_9 200_40_91_15""".split()

# MongoDB builds to try, newest Ubuntu first (the first that downloads is used).
MONGO_SERVER = [
    "https://fastdl.mongodb.org/linux/mongodb-linux-x86_64-ubuntu2404-8.0.4.tgz",
    "https://fastdl.mongodb.org/linux/mongodb-linux-x86_64-ubuntu2204-8.0.4.tgz",
    "https://fastdl.mongodb.org/linux/mongodb-linux-x86_64-ubuntu2204-7.0.14.tgz",
]
MONGO_TOOLS = [
    "https://fastdl.mongodb.org/tools/db/mongodb-database-tools-ubuntu2404-x86_64-100.10.0.tgz",
    "https://fastdl.mongodb.org/tools/db/mongodb-database-tools-ubuntu2204-x86_64-100.10.0.tgz",
]

LOCAL = Path(os.environ.get("FETCH_LOCAL", "/content/fetch_tmp" if Path("/content").exists() else "/tmp/fetch_tmp"))


# ---------------------------------------------------------------------------
def log(msg):
    print(f"[fetch {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sh(cmd, check=True, **kw):
    log("$ " + (cmd if isinstance(cmd, str) else " ".join(map(str, cmd))))
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=check, **kw)


def md5sum(p, chunk=1 << 22):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def download(url, dest: Path, md5=None, size=None):
    """Download with resume (wget -c); verify size / MD5. Skips if already complete."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and ((size and dest.stat().st_size == size) or (md5 and md5sum(dest) == md5)):
        log(f"already downloaded: {dest}")
        return dest
    if shutil.which("wget"):
        sh(["wget", "-c", "-q", "--show-progress", "--tries=5", "-O", str(dest), url])
    else:
        urllib.request.urlretrieve(url, dest)
    if size and dest.stat().st_size != size:
        raise RuntimeError(f"{dest.name}: size {dest.stat().st_size} != expected {size}; delete it and retry")
    if md5:
        got = md5sum(dest)
        if got != md5:
            raise RuntimeError(f"{dest.name}: MD5 {got} != expected {md5}; delete it and retry")
        log(f"MD5 ok: {dest.name}")
    return dest


def downloads_dir(project: Path, keep_raw: bool) -> Path:
    return (project / "data" / "downloads") if keep_raw else (LOCAL / "downloads")


def record(project: Path, key, info):
    p = project / "data" / "FETCH_LOG.json"
    d = json.loads(p.read_text()) if p.exists() else {}
    d[key] = {**info, "when": time.strftime("%Y-%m-%d %H:%M")}
    p.write_text(json.dumps(d, indent=2))


def py(module, *args):
    sh([sys.executable, "-m", module, *map(str, args)])


# ---------------------------------------------------------------------------
def fetch_imopse(project: Path, keep_raw: bool):
    out = project / "data" / "imopse"
    if len(list(out.glob("*.def"))) >= 36:
        log("iMOPSE: 36 instances already present, skipping")
        return
    out.mkdir(parents=True, exist_ok=True)
    for name in IMOPSE_D36:
        dest = out / f"{name}.def"
        if not dest.exists():
            urllib.request.urlretrieve(IMOPSE_BASE + name + ".def", dest.with_suffix(".partial"))
            dest.with_suffix(".partial").replace(dest)
    log(f"iMOPSE: {len(list(out.glob('*.def')))} instances in {out}")
    record(project, "imopse", {"source": IMOPSE_BASE, "n": 36})


def fetch_ghent(project: Path, keep_raw: bool):
    out = project / "data" / "ghent"
    graphs = project / "data" / "aleph" / "graphs.jsonl"
    if len(list(out.glob("*.xlsx"))) < 200:
        url, size, name = GHENT["url"], GHENT["size"], GHENT["name"]
        try:  # newest release if the API is reachable
            rel = json.loads(urllib.request.urlopen(GHENT["latest_api"], timeout=20).read())
            a = next(x for x in rel["assets"] if x["name"].endswith(".zip"))
            url, size, name = a["browser_download_url"], a["size"], a["name"]
            log(f"Ghent: latest release {rel['tag_name']}")
        except Exception:  # noqa: BLE001 - fall back to the pinned v3.4 asset
            log("Ghent: using pinned release DSLIB_v3.4")
        z = download(url, downloads_dir(project, keep_raw) / name, size=size)
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z) as zf:
            for m in zf.namelist():
                if "/Excel/" in m and m.endswith(".xlsx") and "__MACOSX" not in m and not Path(m).name.startswith("._"):
                    tmp = out / (Path(m).name + ".partial")
                    tmp.write_bytes(zf.read(m))
                    tmp.replace(out / Path(m).name)
        log(f"Ghent: {len(list(out.glob('*.xlsx')))} project workbooks in {out}")
        record(project, "ghent", {"source": url})
    else:
        log("Ghent: workbooks already present")
    if not graphs.exists():
        py("aleph.data.ghent", "--dir", out, "--out", graphs)
    else:
        log("Ghent: graphs.jsonl already built, skipping")


def fetch_tawos(project: Path, keep_raw: bool):
    out = project / "data" / "raw" / "tawos_issues.jsonl.gz"
    if out.exists():
        log("TAWOS: export already present, skipping")
        return
    z = download(TAWOS["url"], downloads_dir(project, keep_raw) / TAWOS["name"], size=TAWOS["size"])
    work = LOCAL / "tawos"
    work.mkdir(parents=True, exist_ok=True)
    sqls = list(work.rglob("*.sql"))
    if not sqls:
        with zipfile.ZipFile(z) as zf:
            zf.extractall(work)
        sqls = [p for p in work.rglob("*.sql") if "__MACOSX" not in str(p)]
    if not sqls:
        raise RuntimeError("TAWOS: no .sql file inside the archive")
    if not shutil.which("mysqld"):
        sh("apt-get -qq update && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y mysql-server > /dev/null")
    sh("service mysql start || (mkdir -p /var/run/mysqld && chown mysql:mysql /var/run/mysqld && service mysql start)")
    sh("""mysql -e "CREATE DATABASE IF NOT EXISTS tawos; CREATE USER IF NOT EXISTS 'tawos'@'localhost' IDENTIFIED BY 'tawos'; GRANT ALL ON tawos.* TO 'tawos'@'localhost'; FLUSH PRIVILEGES;" """)
    tables = subprocess.run("mysql -N -e 'SHOW TABLES' tawos", shell=True, capture_output=True, text=True).stdout
    if not tables.strip():
        log("TAWOS: loading the SQL dump (several minutes)")
        sh(f'mysql tawos < "{sqls[0]}"')
    cfg = project / "configs" / "data.yaml"
    py("common.tawos_adapter", "--describe", "--user", "tawos", "--password", "tawos", "--config", cfg)
    py("common.tawos_adapter", "--out", out, "--user", "tawos", "--password", "tawos", "--config", cfg)
    record(project, "tawos", {"source": TAWOS["record"]})


def _install_mongo():
    if shutil.which("mongod") and shutil.which("mongorestore"):
        return
    base = LOCAL / "mongo"
    base.mkdir(parents=True, exist_ok=True)
    for urls, pattern in ((MONGO_SERVER, "mongodb-linux-*"), (MONGO_TOOLS, "mongodb-database-tools-*")):
        if not glob.glob(str(base / pattern)):
            for u in urls:
                if subprocess.run(["wget", "-q", "-O", str(base / "pkg.tgz"), u]).returncode == 0:
                    sh(["tar", "xzf", str(base / "pkg.tgz"), "-C", str(base)])
                    break
            else:
                raise RuntimeError(f"could not download MongoDB from {urls}; see https://www.mongodb.com/try/download")
    for b in glob.glob(str(base / "*" / "bin")):
        os.environ["PATH"] = b + os.pathsep + os.environ["PATH"]


def fetch_jira(project: Path, keep_raw: bool):
    out = project / "data" / "raw" / "jira_issues.jsonl.gz"
    if out.exists():
        log("Jira: export already present, skipping")
        return
    free = shutil.disk_usage(LOCAL.parent if LOCAL.parent.exists() else "/").free / 1e9
    log(f"Jira: {free:.0f} GB free on the local disk (about 30 GB needed)")
    z = download(JIRA["url"], downloads_dir(project, keep_raw) / JIRA["name"], md5=JIRA["md5"])
    work = LOCAL / "jira"
    already_unzipped = work.exists() and any(work.rglob("*"))
    if not already_unzipped:
        work.mkdir(parents=True, exist_ok=True)
        log("Jira: unzipping")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(work)
    cfg = project / "configs" / "data.yaml"
    archives = [p for p in work.rglob("*.archive")]
    bson_dirs = sorted({p.parent for p in work.rglob("*.bson*") if "__MACOSX" not in str(p)})
    if bson_dirs and not archives:
        log(f"Jira: reading BSON files directly from {bson_dirs[0]} (no MongoDB needed)")
        src = ["--bson-dir", bson_dirs[0]]
    else:
        if not archives:
            raise RuntimeError(f"Jira: no .archive or .bson files found under {work}")
        _install_mongo()
        dbpath = LOCAL / "mongo-db"
        dbpath.mkdir(parents=True, exist_ok=True)
        if subprocess.run("pgrep mongod", shell=True, capture_output=True).returncode != 0:
            sh(["mongod", "--dbpath", str(dbpath), "--fork", "--logpath", str(LOCAL / "mongod.log"), "--wiredTigerCacheSizeGB", "2"])
        from pymongo import MongoClient
        if "JiraRepos" not in MongoClient().list_database_names():
            log(f"Jira: restoring {archives[0].name} (about 1 hour)")
            r = subprocess.run(["mongorestore", "--gzip", f"--archive={archives[0]}", "--numInsertionWorkersPerCollection=4"])
            if r.returncode != 0:
                sh(["mongorestore", f"--archive={archives[0]}", "--numInsertionWorkersPerCollection=4"])
        dbs = [d for d in MongoClient().list_database_names() if d not in ("admin", "config", "local")]
        src = ["--db", "JiraRepos" if "JiraRepos" in dbs else dbs[0]]
    py("common.jira_adapter", *src, "--list")
    py("common.jira_adapter", *src, "--auto-sp", "--config", cfg, "--out", out)
    record(project, "jira", {"source": JIRA["record"], "md5": JIRA["md5"]})


STEPS = {"imopse": fetch_imopse, "ghent": fetch_ghent, "tawos": fetch_tawos, "jira": fetch_jira}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+", choices=["all", *STEPS])
    ap.add_argument("--project", default=".")
    ap.add_argument("--keep-raw", action="store_true", help="keep downloaded archives in data/downloads/ (uses Drive space)")
    a = ap.parse_args()
    project = Path(a.project).resolve()
    os.chdir(project)
    os.environ["PYTHONPATH"] = str(project) + os.pathsep + os.environ.get("PYTHONPATH", "")
    todo = list(STEPS) if "all" in a.what else a.what
    log(f"project {project}; local work dir {LOCAL}; steps {todo}; {platform.platform()}")
    failed = []
    for s in todo:
        try:
            STEPS[s](project, a.keep_raw)
        except Exception as e:  # noqa: BLE001 - finish the other datasets, report at the end
            log(f"{s}: FAILED: {type(e).__name__}: {e}")
            failed.append(s)
    log("done" + (f"; FAILED: {failed} (re-run to retry; finished steps are skipped)" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
