"""
Локальный веб-сервер для интерактивного моделирования задачи М3 («Полёт на Марс»).

Запуск:
    python main.py
Открывает http://127.0.0.1:8000 в браузере.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import json
import threading
import webbrowser

import numpy as np
import physics as ph

HOST = "127.0.0.1"
PORT = 8000
INDEX_PATH = Path(__file__).with_name("index.html")


def _sample_indices(n_total, n_keep=180):
    if n_total <= n_keep:
        return np.arange(n_total)
    return np.unique(np.linspace(0, n_total - 1, n_keep).astype(int))


def _pack_stage1(s1):
    # Отдельно семплируем участок разгона и участок полёта по инерции,
    # чтобы анимация взлёта была плавной даже при коротком разгоне (~400 с vs 2.5 сут).
    burn_mask = s1["thrust"] > 0
    ib = np.where(burn_mask)[0]
    ic = np.where(~burn_mask)[0]
    ib = ib[_sample_indices(len(ib), 120)]
    ic = ic[_sample_indices(len(ic), 80)]
    idx = np.concatenate([ib, ic])
    return dict(
        t=s1["t"][idx].tolist(),
        h=((s1["r"][idx] - ph.R_EARTH) / 1e3).tolist(),
        v=(s1["v"][idx] / 1e3).tolist(),
        m=s1["m"][idx].tolist(),
        n=(s1["thrust"][idx] / ph.G0).tolist(),
        burning=(s1["thrust"][idx] > 0).tolist(),
        t_burn=s1["t_burn"],
        t_end=s1["t_end"],
        h_burn=(s1["r_burn"] - ph.R_EARTH) / 1e3,
        h_burn_theory=(s1["r_burn_theory"] - ph.R_EARTH) / 1e3,
        v_burn=s1["v_burn"] / 1e3,
        v_end=s1["v_end"] / 1e3,
        m_burn=s1["m_burn"],
        n_max=s1["n_max"],
        dv_engine=s1["dv_engine"] / 1e3,
        dv_ideal=s1["dv_ideal"] / 1e3,
        grav_loss=s1["grav_loss"] / 1e3,
    )


def _pack_stage2(s2, ref):
    idx = _sample_indices(len(s2["t"]), 200)
    idx_ref = _sample_indices(len(ref["t"]), 160)
    return dict(
        t_days=(s2["t"][idx] / ph.DAY).tolist(),
        x=(s2["x"][idx] / ph.AU).tolist(),
        y=(s2["y"][idx] / ph.AU).tolist(),
        v=(np.hypot(s2["vx"][idx], s2["vy"][idx]) / 1e3).tolist(),
        ref_x=(ref["x"][idx_ref] / ph.AU).tolist(),
        ref_y=(ref["y"][idx_ref] / ph.AU).tolist(),
        T_days=s2["T"] / ph.DAY,
        ref_T_days=ref["T"] / ph.DAY,
        phi_arr_deg=float(np.degrees(s2["phi_arr"])),
        phi_mars0=s2["phi_mars0"],
        phi_mars0_deg=float((np.degrees(s2["phi_mars0"]) + 180) % 360 - 180),
        omega_earth_day=float(np.sqrt(ph.GM_SUN / ph.A_EARTH**3) * ph.DAY),
        omega_mars_day=float(np.sqrt(ph.GM_SUN / ph.A_MARS**3) * ph.DAY),
        v_start=s2["v_start"] / 1e3,
        v_arr=s2["v_arr"] / 1e3,
        v_rel=s2["v_rel"] / 1e3,
        miss_m=s2["miss"],
        stopped_by=s2["stopped_by"],
        r_earth_au=ph.A_EARTH / ph.AU,
        r_mars_au=ph.A_MARS / ph.AU,
    )


def _pack_stage3(s3):
    burn_mask = s3["thrust"] > 0
    ic = np.where(~burn_mask)[0]
    ib = np.where(burn_mask)[0]
    ic = ic[_sample_indices(len(ic), 80)]
    ib = ib[_sample_indices(len(ib), 120)]
    idx = np.concatenate([ic, ib])
    return dict(
        t=s3["t"][idx].tolist(),
        h=((s3["r"][idx] - ph.R_MARS) / 1e3).tolist(),
        v=(-s3["v"][idx] / 1e3).tolist(),
        m=s3["m"][idx].tolist(),
        n=(s3["thrust"][idx] / ph.G0).tolist(),
        burning=(s3["thrust"][idx] > 0).tolist(),
        t_ign=s3["t_ign"],
        t_brake=s3["t_brake"],
        t_end=s3["t_end"],
        h_ign=(s3["r_ign"] - ph.R_MARS) / 1e3,
        v_ign=abs(s3["v_ign"]) / 1e3,
        v_touch=s3["v_touch"],
        h_end=s3["h_end"],
        m_end=s3["m_end"],
        n_max=s3["n_max"],
        dv_engine=s3["dv_engine"] / 1e3,
        v_crash=s3["v_crash"] / 1e3,
        grav_loss=s3["grav_loss"] / 1e3,
        stopped_by=s3["stopped_by"],
    )


def run_simulation_payload(params):
    res = ph.simulate_mission(**params)
    hoh = res["hohmann"]
    return dict(
        params=res["params"],
        n_human_max=ph.N_HUMAN_MAX,
        v_inf=res["v_inf"] / 1e3,
        v_inf_hohmann=hoh["dv1"] / 1e3,
        hohmann_T_days=hoh["T"] / ph.DAY,
        hohmann_dv2=hoh["dv2"] / 1e3,
        stage1=_pack_stage1(res["s1"]),
        stage2=_pack_stage2(res["s2"], res["ref"]),
        stage3=_pack_stage3(res["s3"]),
        mass=dict(
            m_dry_t=res["mass"]["m_dry"] / 1e3,
            m_land_t=res["mass"]["m_land"] / 1e3,
            m_start_t=res["mass"]["m_start"] / 1e3,
        ),
        errors=res["errors"],
    )


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _send(self, status, body, content_type):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send(200, INDEX_PATH.read_text(encoding="utf-8"), "text/html; charset=utf-8")
            return

        if parsed.path == "/api/simulate":
            q = parse_qs(parsed.query)
            try:
                params = dict(
                    n_up=float(q.get("n_up", ["4.0"])[0]),
                    n_down=float(q.get("n_down", ["3.0"])[0]),
                    u=float(q.get("u", ["4.4"])[0]) * 1e3,
                    theta=float(q.get("theta", ["0.0"])[0]),
                    m_dry=float(q.get("m_dry", ["20.0"])[0]) * 1e3,
                    mode=q.get("mode", ["const_n"])[0],
                    v_boost=float(q.get("v_boost", ["0.0"])[0]) * 1e3,
                )
                payload = run_simulation_payload(params)
                self._send(200, json.dumps(payload, ensure_ascii=False), "application/json; charset=utf-8")
            except Exception as exc:
                self._send(400, json.dumps({"error": str(exc)}, ensure_ascii=False), "application/json; charset=utf-8")
            return

        self._send(404, "Not found", "text/plain; charset=utf-8")


def main():
    url = f"http://{HOST}:{PORT}"
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Сервер моделирования М3 запущен: {url}")
    print("Нажмите Ctrl+C для остановки.")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановлено.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
