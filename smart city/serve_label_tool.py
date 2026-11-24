#!/usr/bin/env python3
"""Serve the browser label tool from the repository root."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
handler = partial(SimpleHTTPRequestHandler, directory=str(REPO))
server = ThreadingHTTPServer(("0.0.0.0", 8765), handler)
print("Open http://127.0.0.1:8765/smart%20city/label_signs.html")
try:
    server.serve_forever()
except KeyboardInterrupt:
    pass
finally:
    server.server_close()
