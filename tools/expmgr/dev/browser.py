"""
Drive headless Chrome over the DevTools protocol (standard library only) to screenshot and exercise the expmgr web UI,
including phone emulation (headless windows cannot be narrower than 500 px) and touch input.

    python tools/expmgr/dev/browser.py SCRIPT.json

The script is a JSON list of steps:
    {"device": "phone" | "desktop"}
    {"goto": "http://127.0.0.1:8770/login?code=...&next=/%23/"}  (code: expmgr pair)
    {"wait": 2.5}
    {"until": "js expression"}                     -> waits until it holds, also over a redirect (an error after 30 s)
    {"eval": "js expression"}                      -> prints the result
    {"frame_eval": "js expression"}                -> the same in the page's sandboxed frame, once there is one (null
                                                      after 30 s without; the phone's device scale does not reach it: a
                                                      shot shows a third of it)
    {"shot": "/path/out.png"}                       -> full page (viewport) screenshot
    {"touch_drag": [x0, y0, x1, y1]}               -> a touch drag (pointer events) in CSS pixels
    {"mouse_drag": [x0, y0, x1, y1]}
    {"click": [x, y]}
Uncaught exceptions and console errors of the page are printed at the end (and make the exit code 1).
"""

import base64
import contextlib
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request

MAC_CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def windows_browsers() -> list[str]:
    """Where Windows installs Chrome (per machine or per user), then Edge (Chromium: the same headless and DevTools
    flags)."""
    roots = [os.environ.get(v) for v in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")]
    chrome = [os.path.join(r, "Google", "Chrome", "Application", "chrome.exe") for r in roots if r]
    edge = [os.path.join(r, "Microsoft", "Edge", "Application", "msedge.exe") for r in roots if r]
    return chrome + edge


def find_chrome() -> str:
    """$EXPMGR_CHROME, else the macOS app, else Chrome or Chromium on the PATH (Linux, CI), else Chrome or Edge where
    Windows installs them."""
    if os.environ.get("EXPMGR_CHROME"):
        return os.environ["EXPMGR_CHROME"]
    if os.path.exists(MAC_CHROME):
        return MAC_CHROME
    for name in ("google-chrome", "chromium", "chromium-browser"):
        if shutil.which(name):
            return shutil.which(name)
    if sys.platform == "win32":
        for path in windows_browsers():
            if os.path.exists(path):
                return path
    return MAC_CHROME


CHROME = find_chrome()
START_SECS = 90
DEVICES = {
    "phone": {"width": 390, "height": 844, "deviceScaleFactor": 3, "mobile": True},
    "desktop": {"width": 1400, "height": 1000, "deviceScaleFactor": 1, "mobile": False},
}


class WebSocket:
    def __init__(self, url: str):
        assert url.startswith("ws://")
        host_port, path = url[5:].split("/", 1)
        host, port = host_port.split(":")
        self.sock = socket.create_connection((host, int(port)))
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall(
            (f"GET /{path} HTTP/1.1\r\nHost: {host_port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
             f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode()
        )  # fmt: skip
        response = b""
        while b"\r\n\r\n" not in response:
            response += self.sock.recv(4096)
        assert b" 101 " in response.split(b"\r\n")[0], response
        self.buffer = response.split(b"\r\n\r\n", 1)[1]

    def send(self, text: str):
        payload = text.encode()
        header = bytearray([0x81])
        n = len(payload)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header += bytes([0x80 | 126]) + struct.pack(">H", n)
        else:
            header += bytes([0x80 | 127]) + struct.pack(">Q", n)
        mask = os.urandom(4)
        self.sock.sendall(bytes(header) + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))

    def _read(self, n: int) -> bytes:
        while len(self.buffer) < n:
            chunk = self.sock.recv(1 << 20)
            if not chunk:
                raise ConnectionError("closed")
            self.buffer += chunk
        out, self.buffer = self.buffer[:n], self.buffer[n:]
        return out

    def recv(self) -> str:
        message = b""
        while True:
            b0, b1 = self._read(2)
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._read(8))[0]
            message += self._read(n)
            if b0 & 0x80:
                return message.decode("utf-8", "replace")


class Page:
    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.next_id = 0
        self.errors: list[str] = []

    def call(self, method: str, **params):
        self.next_id += 1
        my_id = self.next_id
        self.ws.send(json.dumps({"id": my_id, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == my_id:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})
            self._event(msg)

    def _event(self, msg: dict):
        method = msg.get("method")
        if method == "Runtime.exceptionThrown":
            details = msg["params"]["exceptionDetails"]
            self.errors.append(
                "exception: " + json.dumps(details.get("exception", {}).get("description") or details.get("text"))
            )
        elif method == "Runtime.consoleAPICalled" and msg["params"]["type"] == "error":
            self.errors.append(
                "console.error: " + " ".join(str(a.get("value", a.get("description"))) for a in msg["params"]["args"])
            )
        elif method == "Log.entryAdded" and msg["params"]["entry"]["level"] == "error":
            entry = msg["params"]["entry"]
            if "favicon" not in entry.get("url", ""):
                self.errors.append(f"log: {entry['text']} {entry.get('url', '')}")

    def pump(self, seconds: float):
        end = time.time() + seconds
        self.ws.sock.settimeout(0.1)
        try:
            while time.time() < end:
                try:
                    self._event(json.loads(self.ws.recv()))
                except (socket.timeout, TimeoutError):
                    continue
        finally:
            self.ws.sock.settimeout(None)

    def drag(self, x0, y0, x1, y1, touch: bool):
        steps = 12
        if touch:
            point = lambda x, y: [{"x": x, "y": y, "id": 1}]  # noqa: E731
            self.call("Input.dispatchTouchEvent", type="touchStart", touchPoints=point(x0, y0))
            for i in range(1, steps + 1):
                self.call("Input.dispatchTouchEvent", type="touchMove",
                          touchPoints=point(x0 + (x1 - x0) * i / steps, y0 + (y1 - y0) * i / steps))  # fmt: skip
                time.sleep(0.02)
            self.call("Input.dispatchTouchEvent", type="touchEnd", touchPoints=[])
        else:
            self.call("Input.dispatchMouseEvent", type="mousePressed", x=x0, y=y0, button="left", clickCount=1)
            for i in range(1, steps + 1):
                self.call("Input.dispatchMouseEvent", type="mouseMoved", x=x0 + (x1 - x0) * i / steps,
                          y=y0 + (y1 - y0) * i / steps, button="left")  # fmt: skip
                time.sleep(0.02)
            self.call("Input.dispatchMouseEvent", type="mouseReleased", x=x1, y=y1, button="left", clickCount=1)


def until(poll, timeout: float = 30):
    """The first result of `poll` that is not None. A page or frame that navigates or closes meanwhile is asked again"""
    end = time.monotonic() + timeout
    while True:
        with contextlib.suppress(OSError, RuntimeError):
            if (result := poll()) is not None:
                return result
        if time.monotonic() > end:
            return None
        time.sleep(0.1)


def in_frame(port: int, expression: str) -> dict | None:
    """What an expression gives in the page's frame; None without a frame in a process of its own"""
    targets = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json"))
    frame = next((t for t in targets if t["type"] == "iframe"), None)
    if frame is None:
        return None
    ws = WebSocket(frame["webSocketDebuggerUrl"])
    try:
        return Page(ws).call("Runtime.evaluate", expression=expression, awaitPromise=True, returnByValue=True)
    finally:
        ws.sock.close()


def close(chrome: subprocess.Popen, profile: str):
    """End Chrome and delete its profile (about 170 MB)"""
    chrome.terminate()
    try:
        chrome.wait(10)
    except subprocess.TimeoutExpired:
        chrome.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            chrome.wait(10)
    # Its helper processes end a moment later: until then they still write into the profile, or hold it open on Windows
    deadline = time.monotonic() + 10
    while os.path.exists(profile):
        shutil.rmtree(profile, ignore_errors=True)
        if time.monotonic() > deadline:
            print(f"the Chrome profile {profile} could not be deleted", file=sys.stderr)
            return
        time.sleep(0.1)


def main(steps: list) -> int:
    profile = tempfile.mkdtemp(prefix="expmgr-chrome-")
    # Port 0: Chrome picks a free one and names it in DevToolsActivePort. A fixed port let two checks at once (e.g.
    # web_pages beside a manual ui_check) drive one Chrome, and the first to end closed it under the other
    chrome = subprocess.Popen(
        [CHROME, "--headless=new", "--remote-debugging-port=0", f"--user-data-dir={profile}",
         "--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--hide-scrollbars",
         # Linux runners restrict the user namespaces Chrome's sandbox needs; the pages are our own
         *(["--no-sandbox"] if sys.platform.startswith("linux") else []),
         # TEMPORARY: see map/temporary.md. On Windows Chrome asks for a random local port per connection, and Windows
         # refuses one now and then: the request fails with ERR_NO_BUFFER_SPACE though nothing is used up
         "--disable-features=TcpPortRandomizationWin", "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        # Chrome's first start on a CI runner takes a few seconds as a rule, but 25 s and more happen
        page_target, deadline = None, time.monotonic() + START_SECS
        while page_target is None:
            try:
                with open(os.path.join(profile, "DevToolsActivePort"), encoding="utf-8") as fp:
                    port = int(fp.readline())
                targets = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json"))
                page_target = next(t for t in targets if t["type"] == "page")
            except (OSError, ValueError, StopIteration):
                if chrome.poll() is not None:
                    raise RuntimeError(
                        f"Chrome ({CHROME}) exited with code {chrome.returncode} before it served a page"
                    )
                if time.monotonic() > deadline:
                    raise RuntimeError(f"Chrome ({CHROME}) served no page within {START_SECS} s")
                time.sleep(0.1)
        page = Page(WebSocket(page_target["webSocketDebuggerUrl"]))
        for domain in ("Page", "Runtime", "Log"):
            page.call(f"{domain}.enable")
        for step in steps:
            if "device" in step:
                device = DEVICES[step["device"]]
                page.call("Emulation.setDeviceMetricsOverride", **device)
                page.call("Emulation.setTouchEmulationEnabled", enabled=device["mobile"], maxTouchPoints=5)
            elif "goto" in step:
                page.call("Page.navigate", url=step["goto"])
                page.pump(step.get("settle", 2.5))
            elif "wait" in step:
                page.pump(step["wait"])
            elif "until" in step:
                holds = lambda: page.call("Runtime.evaluate", expression=f"!!({step['until']})", returnByValue=True)["result"].get("value") or None  # noqa: E731, B023  # fmt: skip
                if until(holds) is None:
                    page.errors.append(f"until: not within 30 s: {step['until']}")
            elif "eval" in step:
                result = page.call("Runtime.evaluate", expression=step["eval"], awaitPromise=True, returnByValue=True)
                print("eval:", json.dumps(result.get("result", {}).get("value"))[:2000])
                if "exceptionDetails" in result:
                    page.errors.append(
                        "eval: " + json.dumps(result["exceptionDetails"].get("exception", {}).get("description"))
                    )
                page.pump(step.get("settle", 0.5))
            elif "frame_eval" in step:
                result = until(lambda: in_frame(port, step["frame_eval"])) or {}  # noqa: B023
                print("eval:", json.dumps(result.get("result", {}).get("value")))
            elif "shot" in step:
                data = page.call("Page.captureScreenshot", format="png")["data"]
                with open(step["shot"], "wb") as fp:
                    fp.write(base64.b64decode(data))
                print("shot:", step["shot"])
            elif "touch_drag" in step or "mouse_drag" in step:
                touch = "touch_drag" in step
                page.drag(*step["touch_drag" if touch else "mouse_drag"], touch=touch)
                page.pump(step.get("settle", 1.0))
            elif "click" in step:
                x, y = step["click"]
                for kind in ("mousePressed", "mouseReleased"):
                    page.call("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left", clickCount=1)
                page.pump(step.get("settle", 1.0))
        for error in page.errors:
            print("ERROR", error)
        return 1 if page.errors else 0
    finally:
        close(chrome, profile)


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as f:
        sys.exit(main(json.load(f)))
