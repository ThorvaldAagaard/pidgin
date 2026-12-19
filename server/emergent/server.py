"""The Pidgin bot server: the machine APIs (emergent/apis.py) on one Flask app.

    python3 -m emergent.server                  # http://127.0.0.1:8787/apis/brill/
    python3 -m emergent.server --port 8899

GET / answers what /apis/brill/ answers: the version, the served teams and their weights.
Production runs `create_app` under gunicorn, one worker (see deploy.sh and Dockerfile).
"""
import argparse
import os

import torch
from flask import Flask

from training.bridge import dds
from emergent import apis, bidbots, playbots, teams

app = Flask(__name__, static_folder=None)
apis.register(app)


def load() -> None:
    """Models load on first use (engine.Registry, teams.get). DDS runs one thread with its small
    table (DDS_MEMORY_MB): the droplet has one core, and every solve takes one lock."""
    torch.set_num_threads(1)
    dds.set_memory(int(os.environ.get("DDS_MEMORY_MB", "30")))
    bidbots.load_models()
    playbots.load_models()
    teams.load_manifest()


def create_app() -> Flask:
    """gunicorn entry point."""
    load()
    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    load()
    for m in teams.MANIFEST.values():
        print(f"  {m['id']:10s} team    {m.get('label', '')}  (loads on first use)")
    print(f"open http://{a.host}:{a.port}/apis/brill/")
    app.run(host=a.host, port=a.port, debug=False)


if __name__ == "__main__":
    main()
