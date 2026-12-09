"""
demo/a3h/screenshot.py -- capture demo screenshots with a locally installed Chromium browser (Edge or Chrome)
through the DevTools protocol (no Playwright download; uses the `websockets` package). Start the app first:

    streamlit run demo/a3h/app.py --server.headless true --server.port 8599 --theme.base light
    python demo/a3h/screenshot.py [--browser PATH]

Writes demo/a3h/screenshots/<name>.png for the overview and the curated cases.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

HERE = Path(__file__).resolve().parent
SHOTS = {"overview_curated_success": "83939_1059", "case_same_thread": "78710_1068",
         "case_vocab_gap": "77873_1071", "case_possible_missing_judgment": "79564_1066"}
DEFAULT_BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                    r"C:\Program Files\Google\Chrome\Application\chrome.exe", "/usr/bin/chromium", "/usr/bin/google-chrome"]


async def cdp(ws, msg_id, method, params=None):
    await ws.send(json.dumps({"id": msg_id, "method": method, "params": params or {}}))
    while True:
        m = json.loads(await ws.recv())
        if m.get("id") == msg_id:
            return m.get("result", {})


async def shoot(port, url, out, width=1500, wait_s=14):
    tab = json.loads(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/json/new?{url}", method="PUT")).read())
    ws = await websockets.connect(tab["webSocketDebuggerUrl"], max_size=200 * 2**20)
    await cdp(ws, 1, "Emulation.setDeviceMetricsOverride", {"width": width, "height": 1000, "deviceScaleFactor": 1, "mobile": False})
    await cdp(ws, 2, "Page.navigate", {"url": url})
    await asyncio.sleep(wait_s)   # Streamlit renders over a websocket after load
    h = await cdp(ws, 3, "Runtime.evaluate", {"expression": "document.querySelector('section.main, [data-testid=stMain]')?.scrollHeight || document.body.scrollHeight", "returnByValue": True})
    height = int(h.get("result", {}).get("value", 2200)) + 80
    await cdp(ws, 4, "Emulation.setDeviceMetricsOverride", {"width": width, "height": height, "deviceScaleFactor": 1, "mobile": False})
    await asyncio.sleep(6)   # the resize re-triggers the sidebar slide animation
    shot = await cdp(ws, 5, "Page.captureScreenshot", {"format": "png", "captureBeyondViewport": True})
    out.write_bytes(base64.b64decode(shot["data"]))
    await ws.close()
    print(f"{out.name}: {out.stat().st_size // 1024} KB, height {height}px")


async def main_async(browser, app_url):
    port = 9333
    prof = tempfile.mkdtemp(prefix="a3h_shot_")
    proc = subprocess.Popen([browser, "--headless=new", f"--remote-debugging-port={port}", f"--user-data-dir={prof}",
                             "--disable-gpu", "--hide-scrollbars", "--no-first-run", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=1)
                break
            except OSError:
                time.sleep(0.2)
        out = HERE / "screenshots"
        out.mkdir(exist_ok=True)
        await shoot(port, f"{app_url}/?snippets=0", out / "_warmup.png")   # first load animates the sidebar
        (out / "_warmup.png").unlink()
        for name, qid in SHOTS.items():
            await shoot(port, f"{app_url}/?q={qid}&snippets=0", out / f"{name}.png")
    finally:
        proc.terminate()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--browser", default=next((b for b in DEFAULT_BROWSERS if Path(b).exists()), None))
    ap.add_argument("--url", default="http://localhost:8599")
    a = ap.parse_args()
    if not a.browser:
        raise SystemExit("no Chromium-based browser found; pass --browser PATH")
    asyncio.run(main_async(a.browser, a.url))


if __name__ == "__main__":
    main()
