"""Animate projected vortex flow, passive tracers and a lid-driven cavity."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap

from navier_stokes_2d import Flow2D, advect_tracers, vortex_initial_condition

BG = "#202b3e"
PANEL = "#29384f"
TEXT = "#edf1ff"
MINT = "#a7e6d2"
PEACH = "#ffc3a9"
BLUE = "#a9d8f5"
LILAC = "#c7b9f4"
PINK = "#f9b2d1"
DIVERGING = LinearSegmentedColormap.from_list(
    "pastel_vorticity", [LILAC, "#4c6090", PANEL, "#a05c83", PINK]
)
SPEED = LinearSegmentedColormap.from_list(
    "pastel_speed", [PANEL, "#5b8296", BLUE, MINT, LILAC, PEACH]
)


def simulate():
    nx, ny = 116, 96
    length = (2.0, 1.66)
    velocity = vortex_initial_condition(nx, ny, length, count=18, seed=19)
    flow = Flow2D(
        nx, ny, length=length, viscosity=0.00035, u=velocity[0], v=velocity[1]
    )
    cavity = Flow2D(74, 74, viscosity=0.004, boundary="cavity")
    rng = np.random.default_rng(23)
    points = rng.uniform(0, 1, (750, 2)) * length
    colors = np.asarray([MINT, BLUE, PINK, PEACH, LILAC])[
        (points[:, 0] * 5 / length[0]).astype(int).clip(0, 4)
    ]
    frames = []
    for frame in range(71):
        if frame:
            for _ in range(12):
                dt = flow.step(0.003)
                u, v = flow.centered_velocity()
                points = advect_tracers(points, u, v, length, dt)
                cavity.step(0.003)
        u, v = flow.centered_velocity()
        cu, cv = cavity.centered_velocity()
        frames.append(
            (
                flow.time,
                u.copy(),
                v.copy(),
                flow.vorticity(),
                flow.pressure.copy(),
                points.copy(),
                cu.copy(),
                cv.copy(),
                np.max(np.abs(flow.divergence())),
                np.max(np.abs(cavity.divergence())),
            )
        )
    return length, colors, tuple(np.asarray(values) for values in zip(*frames))


def generate(output):
    (
        length,
        colors,
        (time, u, v, curl, pressure, tracers, cu, cv, divergence, cavity_divergence),
    ) = simulate()
    speed = np.hypot(u, v)
    cavity_speed = np.hypot(cu, cv)
    energy = 0.5 * np.mean(speed**2, axis=(1, 2))
    enstrophy = 0.5 * np.mean(curl**2, axis=(1, 2))
    cavity_energy = 0.5 * np.mean(cavity_speed**2, axis=(1, 2))
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": TEXT,
            "axes.titlecolor": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": "#b8c9dc",
            "ytick.color": "#b8c9dc",
        }
    )
    figure = plt.figure(figsize=(12.4, 8.1), facecolor=BG)
    grid = figure.add_gridspec(
        2,
        3,
        height_ratios=[1.35, 1],
        left=0.075,
        right=0.96,
        top=0.83,
        bottom=0.12,
        hspace=0.45,
        wspace=0.37,
    )
    vort_ax, speed_ax, cav_ax, press_ax, energy_ax, residual_ax = [
        figure.add_subplot(grid[i, j]) for i in range(2) for j in range(3)
    ]
    for axis in figure.axes:
        axis.set_facecolor(PANEL)
        for spine in axis.spines.values():
            spine.set_color("#455972")
    figure.text(
        0.075,
        0.955,
        "COMPUTATIONAL FLUID DYNAMICS",
        color=MINT,
        weight="bold",
        fontsize=10,
    )
    figure.text(
        0.075,
        0.907,
        "Vortices, advection & incompressibility",
        weight="bold",
        fontsize=22,
    )
    status = figure.text(0.96, 0.925, "", ha="right", color=PEACH, fontsize=10)
    extent = (0, length[0], 0, length[1])
    curl_limit = np.percentile(np.abs(curl), 98)
    pressure_limit = max(np.percentile(np.abs(pressure[1:]), 98), 1e-8)
    vort = vort_ax.imshow(
        curl[0],
        origin="lower",
        extent=extent,
        cmap=DIVERGING,
        vmin=-curl_limit,
        vmax=curl_limit,
        interpolation="bilinear",
    )
    particles = vort_ax.scatter(*tracers[0].T, c=colors, s=4, alpha=0.8, linewidth=0)
    vort_ax.set(title="Vorticity + 750 tracers", xlabel="x", ylabel="y")
    speed_image = speed_ax.imshow(
        speed[0],
        origin="lower",
        extent=extent,
        cmap=SPEED,
        vmin=0,
        vmax=np.percentile(speed, 99),
    )
    x = (np.arange(u.shape[2]) + 0.5) * length[0] / u.shape[2]
    y = (np.arange(u.shape[1]) + 0.5) * length[1] / u.shape[1]
    skip = 7
    vectors = speed_ax.quiver(
        x[::skip],
        y[::skip],
        u[0, ::skip, ::skip],
        v[0, ::skip, ::skip],
        color="#f3f2ff",
        alpha=0.75,
        scale=11,
        width=0.004,
    )
    speed_ax.set(title="Speed and velocity vectors", xlabel="x", ylabel="y")
    cav = cav_ax.imshow(
        cavity_speed[0], origin="lower", extent=(0, 1, 0, 1), cmap=SPEED, vmin=0, vmax=1
    )
    cxy = (np.arange(cu.shape[-1]) + 0.5) / cu.shape[-1]
    cavity_vectors = cav_ax.quiver(
        cxy[::5],
        cxy[::5],
        cu[0, ::5, ::5],
        cv[0, ::5, ::5],
        color="#f2f3ff",
        alpha=0.85,
        scale=9,
        width=0.004,
    )
    cav_ax.set(title="Lid-driven recirculation", xlabel="x", ylabel="y")
    cav_ax.annotate("moving lid →", (0.5, 0.97), color=PEACH, fontsize=9, ha="center")
    press = press_ax.imshow(
        pressure[0],
        origin="lower",
        extent=extent,
        cmap=DIVERGING,
        vmin=-pressure_limit,
        vmax=pressure_limit,
        interpolation="bilinear",
    )
    press_ax.set(title="Projected pressure field", xlabel="x", ylabel="y")
    for axes, field, label in [
        (vort_ax, vort, "ω"),
        (speed_ax, speed_image, "|u|"),
        (cav_ax, cav, "|u|"),
        (press_ax, press, "p"),
    ]:
        colorbar = figure.colorbar(field, ax=axes, fraction=0.045, pad=0.025)
        colorbar.set_label(label, color=TEXT, fontsize=9)
        colorbar.ax.tick_params(labelsize=8, colors="#b8c9dc")
        colorbar.outline.set_edgecolor("#455972")

    for name, data, color in [
        ("Vortex kinetic energy", energy / energy[0], MINT),
        ("Vortex enstrophy", enstrophy / enstrophy[0], LILAC),
        (
            "Cavity kinetic energy",
            cavity_energy / max(cavity_energy.max(), 1e-10),
            PEACH,
        ),
    ]:
        energy_ax.plot(time, data, lw=2, color=color, label=name)
    energy_marker = energy_ax.axvline(0, color=PINK, ls="--")
    energy_ax.set(
        title="Energy and enstrophy", xlabel="Time", ylabel="Normalized diagnostic"
    )
    energy_ax.legend(facecolor=PANEL, edgecolor="#455972", labelcolor=TEXT, fontsize=8)
    residual_ax.semilogy(
        time, np.maximum(divergence, 1e-18), color=MINT, lw=1.8, label="Periodic"
    )
    residual_ax.semilogy(
        time, np.maximum(cavity_divergence, 1e-18), color=PEACH, lw=1.8, label="Cavity"
    )
    residual_marker = residual_ax.axvline(0, color=PINK, ls="--")
    residual_ax.set(title="Divergence residual", xlabel="Time", ylabel="max |∇ · u|")
    residual_ax.legend(
        facecolor=PANEL, edgecolor="#455972", labelcolor=TEXT, fontsize=8
    )
    for axis in [energy_ax, residual_ax]:
        axis.grid(alpha=0.15, color=TEXT)
    figure.text(
        0.075,
        0.035,
        "Staggered grid  •  Upwind momentum prediction  •  FFT/DCT pressure projection  •  Passive tracers follow the resolved flow",
        color="#b8c9dc",
        fontsize=9,
    )

    def update(frame):
        vort.set_data(curl[frame])
        particles.set_offsets(tracers[frame])
        speed_image.set_data(speed[frame])
        vectors.set_UVC(u[frame, ::skip, ::skip], v[frame, ::skip, ::skip])
        cav.set_data(cavity_speed[frame])
        cavity_vectors.set_UVC(cu[frame, ::5, ::5], cv[frame, ::5, ::5])
        press.set_data(pressure[frame])
        for marker in [energy_marker, residual_marker]:
            marker.set_xdata([time[frame]] * 2)
        status.set_text(f"t = {time[frame]:.2f}  ·  frame {frame + 1:02d}")
        return (
            vort,
            particles,
            speed_image,
            vectors,
            cav,
            cavity_vectors,
            press,
            energy_marker,
            residual_marker,
            status,
        )

    output.mkdir(parents=True, exist_ok=True)
    update(70)
    figure.savefig(output / "flow_dashboard.png", dpi=125, facecolor=BG)
    animation = FuncAnimation(figure, update, frames=len(time), interval=90)
    animation.save(output / "vortex_flow.gif", writer=PillowWriter(fps=12), dpi=92)
    plt.close(figure)
    print(
        f"Periodic max divergence {divergence.max():.3e}; cavity {cavity_divergence.max():.3e}"
    )


if __name__ == "__main__":
    generate(Path(__file__).resolve().parent / "results")
