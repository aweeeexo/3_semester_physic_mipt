"""
Физическая модель задачи М3 («Полёт на Марс») по материалам лекции №3
(«Реактивное движение. Энергия», П. В. Попов, МФТИ) и небесной механики.

Основные законы:
1. Уравнение Мещерского (тело переменной массы):
       m * dv/dt = F_внеш + u_отн * dm/dt
   В проекции на вертикальную ось (этапы 1 и 3):
       dr/dt = v
       dv/dt = -GM / r^2 + F_реакт / m
       dm/dt = -F_реакт / u

   Поддерживаются два режима работы двигателя:
   - "const_n": дросселирование с постоянной перегрузкой n = const
                (F_реакт = m * n * g0, расход топлива уменьшается вместе с массой).
   - "const_thrust": постоянный расход топлива mu = -dm/dt = const
                (классический случай из лекции: F_реакт = const,
                 по мере выгорания топлива перегрузка n(t) = F_реакт / (m(t) * g0) растёт!).

2. Теорема об изменении механической энергии и ЗСЭ:
       d(v^2 / 2 - GM / r) = (F_реакт / m) dr = a_реакт dr
   При выключенном двигателе (F_реакт = 0) действует только консервативная сила
   тяготения, поэтому полная удельная энергия сохраняется:
       E = v^2 / 2 - GM / r = const.

3. Перелёт в поле тяготения Солнца (этап 2):
       d^2 r / dt^2 = -GM_sun * r / |r|^3
   Сохраняются энергия E и момент импульса L = x*vy - y*vx.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

G0 = 9.80665
AU = 1.495978707e11
DAY = 86400.0

GM_SUN = 1.32712440018e20
GM_EARTH = 3.986004418e14
GM_MARS = 4.282837e13
R_EARTH = 6.371e6
R_MARS = 3.3895e6
A_EARTH = 1.0 * AU
A_MARS = 1.523679 * AU

N_HUMAN_MAX = 6.0
RTOL = 1e-10


def sphere_of_influence(a, gm):
    """Радиус сферы действия планеты (формула Лапласа)."""
    return a * (gm / GM_SUN) ** 0.4


R_SOI_EARTH = sphere_of_influence(A_EARTH, GM_EARTH)
R_SOI_MARS = sphere_of_influence(A_MARS, GM_MARS)


def surface_gravity(gm, R):
    return gm / R**2


def specific_energy(r, v, gm):
    """Удельная механическая энергия E = K/m + U/m = v^2/2 - GM/r."""
    return 0.5 * v**2 - gm / r


def event(fun, direction, terminal=True):
    fun.direction = direction
    fun.terminal = terminal
    return fun


def time_grid(t0, t1, n):
    dt = t1 - t0
    if dt <= 0:
        return np.array([t0])
    g = np.geomspace(1e-9, 1, n) * dt
    return np.unique(np.concatenate([np.linspace(t0, t1, n), t0 + g, t1 - g]))


def integrate(rhs, t0, state, args, events, t_guess, scale, n_points=300):
    atol = RTOL * np.asarray(scale, dtype=float)
    t_start, span = t0, t_guess
    ts, ys = [], []
    for _ in range(60):
        sol = solve_ivp(
            rhs, (t_start, t_start + span), state, args=args, method="DOP853",
            events=events, dense_output=True, rtol=RTOL, atol=atol
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        grid = time_grid(sol.t[0], sol.t[-1], n_points)
        ts.append(grid)
        ys.append(sol.sol(grid))
        if sol.status == 1:
            hit = next(i for i, te in enumerate(sol.t_events) if len(te) > 0)
            Y = np.concatenate(ys, axis=1)
            Y[:, -1] = sol.y[:, -1]
            return np.concatenate(ts), Y, hit
        t_start, state = sol.t[-1], sol.y[:, -1]
        span *= 2
    raise RuntimeError("событие так и не наступило")


def meshchersky_rhs(t, s, gm, f_param, u, mode):
    """
    Уравнение Мещерского в вертикальном поле тяготения планеты:
        dr/dt = v
        dv/dt = -GM/r^2 + a_реакт
        dm/dt = -m * a_реакт / u
    где:
      mode == "const_n":      a_реакт = f_param (постоянная перегрузка)
      mode == "const_thrust": a_реакт = f_param / m (постоянная тяга F_реакт = f_param * m0)
      mode == "coast":        a_реакт = 0 (двигатель выключен, действует ЗСЭ)
    """
    r, v, m = s
    if mode == "coast" or f_param == 0.0:
        a_react = 0.0
    elif mode == "const_n":
        a_react = f_param
    elif mode == "const_thrust":
        a_react = f_param / max(m, 1e-12)
    else:
        raise ValueError(f"неизвестный режим двигателя: {mode}")
    return [v, -gm / r**2 + a_react, -m * a_react / u]


def burnout_radius_theory(v_inf, a_t, gm=GM_EARTH, R=R_EARTH, r_soi=R_SOI_EARTH):
    """Аналитический радиус выключения двигателя из теоремы об энергии (при const_n)."""
    return R + (0.5 * v_inf**2 - gm / r_soi + gm / R) / a_t


def ignition_radius_theory(v_inf, a_t, gm=GM_MARS, R=R_MARS, r_soi=R_SOI_MARS):
    """Аналитический радиус включения двигателя из теоремы об энергии (при const_n)."""
    return R + (0.5 * v_inf**2 - gm / r_soi + gm / R) / a_t


def takeoff(n_up, v_inf, u, mode="const_n", coast=True, n_points=250):
    """
    Этап 1: вертикальный взлёт с Земли (уравнение Мещерского) до набора целевой
    энергии E_target, затем полёт по инерции до границы сферы действия Земли (ЗСЭ).
    """
    gm, R, r_soi = GM_EARTH, R_EARTH, R_SOI_EARTH
    a0 = n_up * G0
    g_surf = surface_gravity(gm, R)
    if a0 <= g_surf:
        raise ValueError("тяга не превышает вес: корабль не оторвётся от Земли")

    e_target = specific_energy(r_soi, v_inf, gm)
    v_ideal = np.sqrt(2 * (e_target + gm / R))
    r_b_theory = burnout_radius_theory(v_inf, a0)
    if mode == "const_n" and r_b_theory >= r_soi:
        raise ValueError("разгон не успевает закончиться внутри сферы действия Земли")
    scale = [R, v_ideal, 1.0]

    burnout = event(lambda t, s, *a: specific_energy(s[0], s[1], gm) - e_target, +1)
    fuel_out = event(lambda t, s, *a: s[2] - 1e-6, -1)
    t1, y1, hit = integrate(
        meshchersky_rhs, 0.0, [R, 0.0, 1.0], (gm, a0, u, mode),
        [burnout, fuel_out], 2 * v_ideal / (a0 - g_surf), scale, n_points
    )
    if hit == 1:
        raise ValueError("топливо закончилось раньше набора нужной скорости (увеличьте u или n_up)")

    if mode == "const_n":
        a_burn = np.full(t1.size, a0)
    else:
        a_burn = a0 / y1[2]

    m_burn = float(y1[2, -1])
    dv_engine = float(-u * np.log(m_burn))  # точная формула Циолковского для любого режима

    res = dict(
        mode=mode, t=t1, r=y1[0], v=y1[1], m=y1[2],
        thrust=a_burn, a_t=a0, n_max=float(a_burn.max() / G0),
        t_burn=float(t1[-1]), r_burn=float(y1[0, -1]),
        v_burn=float(y1[1, -1]), m_burn=m_burn,
        r_burn_theory=float(r_b_theory),
        dv_engine=dv_engine, dv_ideal=float(v_ideal),
        grav_loss=float(dv_engine - v_ideal),
        e_target=float(e_target), v_target=float(v_inf),
    )
    if not coast:
        return res

    leave = event(lambda t, s, *a: s[0] - r_soi, +1)
    t2, y2, _ = integrate(
        meshchersky_rhs, t1[-1], y1[:, -1], (gm, 0.0, u, "coast"),
        [leave], r_soi / max(v_inf, 1.0), scale, n_points
    )
    res.update(
        t=np.concatenate([t1, t2]),
        r=np.concatenate([y1[0], y2[0]]),
        v=np.concatenate([y1[1], y2[1]]),
        m=np.concatenate([y1[2], y2[2]]),
        thrust=np.concatenate([a_burn, np.zeros(t2.size)]),
        t_end=float(t2[-1]),
        v_end=float(y2[1, -1]),
    )
    return res


def _find_ignition_const_thrust(v_inf, a0, u, gm, R, r_soi):
    """Подбор высоты включения тормозного двигателя при постоянной тяге (F = const)."""
    e0 = specific_energy(r_soi, v_inf, gm)
    v_crash = np.sqrt(2 * (e0 + gm / R))
    g_surf = surface_gravity(gm, R)
    scale = [R, v_crash, 1.0]
    r_hi = ignition_radius_theory(v_inf, a0, gm, R, r_soi)
    if r_hi >= r_soi:
        raise ValueError("тормозить нужно начинать раньше входа в сферу действия Марса")

    stop = event(lambda t, s, *a: s[1], +1)
    crash = event(lambda t, s, *a: s[0] - 0.5 * R, -1)
    fuel_out = event(lambda t, s, *a: s[2] - 1e-6, -1)

    def height_at_stop(r_ign):
        v_ign = -np.sqrt(2 * (e0 + gm / r_ign))
        _, y, hit = integrate(
            meshchersky_rhs, 0.0, [r_ign, v_ign, 1.0], (gm, a0, u, "const_thrust"),
            [stop, crash, fuel_out], 2 * abs(v_ign) / (a0 - g_surf), scale, n_points=20
        )
        if hit == 2:
            raise ValueError("не хватает топлива для торможения на Марсе (увеличьте u)")
        return float(y[0, -1] - R)

    return brentq(height_at_stop, R + 1.0, r_hi, xtol=1e-2, rtol=1e-10)


def landing(v_inf, n_down, u, mode="const_n", n_points=250):
    """
    Этап 3: мягкая посадка на Марс.
    Свободное падение от границы сферы действия (ЗСЭ) до расчётной высоты r_ign,
    затем торможение двигателем (уравнение Мещерского) до v = 0 у поверхности.
    """
    gm, R, r_soi = GM_MARS, R_MARS, R_SOI_MARS
    a0 = n_down * G0
    g_surf = surface_gravity(gm, R)
    if a0 <= g_surf:
        raise ValueError("тяга не превышает вес на Марсе: мягкая посадка невозможна")

    e0 = specific_energy(r_soi, v_inf, gm)
    v_crash = np.sqrt(2 * (e0 + gm / R))
    scale = [R, v_crash, 1.0]

    if mode == "const_n":
        r_ign = ignition_radius_theory(v_inf, a0, gm, R, r_soi)
        if r_ign >= r_soi:
            raise ValueError("тормозить нужно начинать раньше входа в сферу действия Марса")
    else:
        r_ign = _find_ignition_const_thrust(v_inf, a0, u, gm, R, r_soi)

    ignite = event(lambda t, s, *a: s[0] - r_ign, -1)
    t1, y1, _ = integrate(
        meshchersky_rhs, 0.0, [r_soi, -v_inf, 1.0], (gm, 0.0, u, "coast"),
        [ignite], r_soi / max(v_inf, 1.0), scale, n_points
    )

    stop = event(lambda t, s, *a: s[1], +1)
    touch = event(lambda t, s, *a: s[0] - R, -1)
    t2, y2, hit = integrate(
        meshchersky_rhs, t1[-1], y1[:, -1], (gm, a0, u, mode),
        [stop, touch], 2 * v_crash / (a0 - g_surf), scale, n_points
    )

    if mode == "const_n":
        a_brake = np.full(t2.size, a0)
    else:
        a_brake = a0 / y2[2]

    m_end = float(y2[2, -1])
    dv_engine = float(-u * np.log(m_end))

    return dict(
        mode=mode,
        t=np.concatenate([t1, t2]),
        r=np.concatenate([y1[0], y2[0]]),
        v=np.concatenate([y1[1], y2[1]]),
        m=np.concatenate([y1[2], y2[2]]),
        thrust=np.concatenate([np.zeros(t1.size), a_brake]),
        a_t=a0, n_max=float(a_brake.max() / G0),
        e0=float(e0), r_ign=float(r_ign), t_ign=float(t1[-1]),
        v_ign=float(y1[1, -1]), t_end=float(t2[-1]),
        t_brake=float(t2[-1] - t1[-1]),
        h_end=float(y2[0, -1] - R), v_touch=float(abs(y2[1, -1])),
        m_end=m_end, dv_engine=dv_engine, v_crash=float(v_crash),
        grav_loss=float(dv_engine - v_crash),
        stopped_by=["скорость обнулилась", "касание поверхности"][hit],
    )


def hohmann(r1, r2, mu=GM_SUN):
    """Аналитический расчёт гомановской переходной орбиты (из ЗСЭ и законов Кеплера)."""
    a = 0.5 * (r1 + r2)
    v_p = np.sqrt(mu * (2 / r1 - 1 / a))
    v_a = np.sqrt(mu * (2 / r2 - 1 / a))
    return dict(
        a=a, v_p=v_p, v_a=v_a, T=np.pi * np.sqrt(a**3 / mu),
        dv1=v_p - np.sqrt(mu / r1), dv2=np.sqrt(mu / r2) - v_a,
    )


def departure_velocity(v_inf, theta, r1=A_EARTH, mu=GM_SUN):
    th = np.radians(theta)
    return v_inf * np.sin(th), np.sqrt(mu / r1) + v_inf * np.cos(th)


def apoapsis(r, vr, vt, mu=GM_SUN):
    energy = 0.5 * (vr**2 + vt**2) - mu / r
    if energy >= 0:
        return np.inf
    a = -mu / (2 * energy)
    e = np.sqrt(max(0.0, 1 + 2 * energy * (r * vt)**2 / mu**2))
    return a * (1 + e)


def required_v_inf(theta, r1=A_EARTH, r2=A_MARS, mu=GM_SUN):
    def miss(v):
        return min(apoapsis(r1, *departure_velocity(v, theta, r1, mu), mu), 10 * r2) - r2

    grid = np.linspace(0, 3 * np.sqrt(mu / r1), 1501)
    vals = np.array([miss(v) for v in grid])
    i = int(np.argmax(vals >= 0))
    if vals[i] < 0:
        raise ValueError("не удалось подобрать скорость для полёта к Марсу")
    if i == 0:
        return 0.0
    return brentq(miss, grid[i - 1], grid[i], xtol=1e-10, rtol=1e-15)


def sun_rhs(t, s, mu):
    """Уравнение движения в центральном поле тяготения Солнца."""
    x, y, vx, vy = s
    r3 = np.hypot(x, y) ** 3
    return [vx, vy, -mu * x / r3, -mu * y / r3]


def transfer(v_inf, theta, n_points=300):
    """Этап 2: полёт по инерции от орбиты Земли до орбиты Марса в поле тяготения Солнца."""
    mu, r1, r2 = GM_SUN, A_EARTH, A_MARS
    vr, vt = departure_velocity(v_inf, theta)
    v_scale = np.sqrt(mu / r1)

    reach = event(lambda t, s, *a: np.hypot(s[0], s[1]) - r2, +1)
    apo = event(lambda t, s, *a: s[0] * s[2] + s[1] * s[3], -1)
    t, Y, hit = integrate(
        sun_rhs, 0.0, [r1, 0.0, vr, vt], (mu,), [reach, apo],
        2 * hohmann(r1, r2, mu)["T"], [r1, r1, v_scale, v_scale], n_points
    )
    x, y, vx, vy = Y

    phi = np.unwrap(np.arctan2(y, x))
    T = float(t[-1])
    v_mars = np.sqrt(mu / r2) * np.array([-np.sin(phi[-1]), np.cos(phi[-1])])
    v_rel = np.array([vx[-1], vy[-1]]) - v_mars
    return dict(
        t=t, x=x, y=y, vx=vx, vy=vy, T=T, phi_arr=float(phi[-1]),
        miss=float(r2 - np.hypot(x[-1], y[-1])),
        v_rel=float(np.hypot(*v_rel)),
        phi_mars0=float(phi[-1] - T * np.sqrt(mu / r2**3)),
        phi_earth1=float(T * np.sqrt(mu / r1**3)),
        v_start=float(np.hypot(vr, vt)),
        v_arr=float(np.hypot(vx[-1], vy[-1])),
        stopped_by=["пересечение орбиты Марса", "афелий на орбите Марса"][hit],
    )


def transfer_invariant_errors(res, mu=GM_SUN):
    """Проверка ЗСЭ и закона сохранения момента импульса на этапе 2."""
    E = 0.5 * (res["vx"]**2 + res["vy"]**2) - mu / np.hypot(res["x"], res["y"])
    L = res["x"] * res["vy"] - res["y"] * res["vx"]
    return np.abs(E - E[0]) / abs(E[0]), np.abs(L - L[0]) / abs(L[0])


def coast_energy_error(res, gm, R):
    """Проверка ЗСЭ на пассивном участке (когда двигатель выключен)."""
    coast_mask = res["thrust"] == 0.0
    if not np.any(coast_mask):
        return 0.0
    E = specific_energy(res["r"][coast_mask], res["v"][coast_mask], gm)
    return float(np.max(np.abs(E - E[0])) / (gm / R))


def simulate_mission(n_up=4.0, n_down=3.0, u=4400.0, theta=0.0, m_dry=20000.0, mode="const_n", v_boost=0.0):
    """Полный расчёт всех трёх этапов миссии и сводных сравнений."""
    if u <= 0 or m_dry <= 0:
        raise ValueError("u и m_dry должны быть больше нуля")
    if not 0 <= theta <= 180:
        raise ValueError("угол theta должен быть от 0 до 180 градусов")
    if v_boost < 0:
        raise ValueError("дополнительный разгон v_boost не может быть отрицательным")

    hoh = hohmann(A_EARTH, A_MARS)
    v_inf0 = required_v_inf(0.0)
    v_inf = required_v_inf(theta) + v_boost

    s1 = takeoff(n_up, v_inf, u, mode=mode, n_points=180)
    s2 = transfer(v_inf, theta, n_points=240)
    ref = s2 if (theta == 0 and v_boost == 0) else transfer(v_inf0, 0.0, n_points=160)
    s3 = landing(s2["v_rel"], n_down, u, mode=mode, n_points=180)

    err_E2, err_L2 = transfer_invariant_errors(s2)
    m_land = m_dry / s3["m_end"]
    m_start = m_land / s1["m_burn"]

    return dict(
        params=dict(n_up=n_up, n_down=n_down, u=u, theta=theta, m_dry=m_dry, mode=mode, v_boost=v_boost),
        hohmann=hoh,
        v_inf0=float(v_inf0),
        v_inf=float(v_inf),
        s1=s1,
        s2=s2,
        ref=ref,
        s3=s3,
        mass=dict(m_dry=m_dry, m_land=float(m_land), m_start=float(m_start)),
        errors=dict(
            stage1_coast_E=coast_energy_error(s1, GM_EARTH, R_EARTH),
            stage2_E=float(np.max(err_E2)),
            stage2_L=float(np.max(err_L2)),
            stage3_coast_E=coast_energy_error(s3, GM_MARS, R_MARS),
        ),
    )
