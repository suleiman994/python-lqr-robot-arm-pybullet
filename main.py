import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_continuous_are

import pybullet as p
import pybullet_data


PROJECT_DIR = Path(__file__).resolve().parent
URDF_PATH = PROJECT_DIR / "urdf" / "single_link_arm.urdf"
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def wrap_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def design_lqr():
    """
    LQR for a single-link robot arm around a reference angle.

    State:
        x = [q_error, q_dot]

    Approximate linearized dynamics after gravity compensation:
        q_ddot = tau_lqr / I

    State-space:
        x_dot = A x + B tau_lqr
    """

    # Approximate inertia of 1 kg, 1 m link about one end:
    # I = (1/3) * m * L^2
    I = 1.0 / 3.0

    damping = 0.05

    A = np.array([
        [0.0, 1.0],
        [0.0, -damping / I]
    ])

    B = np.array([
        [0.0],
        [1.0 / I]
    ])

    # Q penalizes angle error and angular velocity
    Q = np.diag([120.0, 8.0])

    # R penalizes torque effort
    R = np.array([[0.5]])

    P = solve_continuous_are(A, B, Q, R)

    K = np.linalg.inv(R) @ B.T @ P

    return K, A, B, Q, R


def setup_simulation(gui=True):
    if gui:
        client = p.connect(p.GUI)
    else:
        client = p.connect(p.DIRECT)

    p.resetSimulation()
    p.setAdditionalSearchPath(pybullet_data.getDataPath())

    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1.0 / 240.0)

    p.loadURDF("plane.urdf")

    # IMPORTANT:
    # Raise the arm above the ground to avoid collision with the floor.
    robot_id = p.loadURDF(
        str(URDF_PATH),
        basePosition=[0, 0, 1.0],
        useFixedBase=True
    )

    # Disable default motor
    p.setJointMotorControl2(
        bodyUniqueId=robot_id,
        jointIndex=0,
        controlMode=p.VELOCITY_CONTROL,
        force=0.0
    )

    p.resetDebugVisualizerCamera(
        cameraDistance=2.5,
        cameraYaw=50,
        cameraPitch=-25,
        cameraTargetPosition=[0.4, 0, 1.2]
    )

    return client, robot_id


def get_state(robot_id):
    joint_state = p.getJointState(robot_id, 0)

    q = joint_state[0]
    q_dot = joint_state[1]

    return q, q_dot


def gravity_compensation(robot_id, q):
    """
    Calculate torque needed to hold the arm at angle q
    with zero velocity and zero acceleration.
    """

    tau_g = p.calculateInverseDynamics(
        robot_id,
        [q],
        [0.0],
        [0.0]
    )[0]

    return tau_g


def run_trial(mode, K=None, gui=False):
    """
    mode:
        passive -> no control
        lqr     -> LQR + gravity compensation
    """

    client, robot_id = setup_simulation(gui=gui)

    dt = 1.0 / 240.0
    sim_time = 6.0
    n_steps = int(sim_time / dt)

    # Desired joint angle
    q_ref = np.deg2rad(50.0)

    # Initial condition
    q0 = np.deg2rad(-20.0)
    qdot0 = 0.0

    p.resetJointState(robot_id, 0, q0, qdot0)

    t_log = []
    q_log = []
    qdot_log = []
    tau_log = []

    print(f"\n========== Running mode: {mode} ==========")

    for k in range(n_steps):
        t = k * dt

        q, q_dot = get_state(robot_id)

        if mode == "passive":
            tau = 0.0

        elif mode == "lqr":
            error = np.array([
                wrap_angle(q - q_ref),
                q_dot
            ])

            # Gravity compensation
            tau_g = gravity_compensation(robot_id, q)

            # LQR feedback torque
            tau_lqr = -float(np.dot(K.flatten(), error))

            # Total torque
            tau = tau_g + tau_lqr

            # Safety saturation
            tau = float(np.clip(tau, -80.0, 80.0))

        else:
            raise ValueError("Unknown mode. Use 'passive' or 'lqr'.")

        p.setJointMotorControl2(
            bodyUniqueId=robot_id,
            jointIndex=0,
            controlMode=p.TORQUE_CONTROL,
            force=tau
        )

        p.stepSimulation()

        t_log.append(t)
        q_log.append(q)
        qdot_log.append(q_dot)
        tau_log.append(tau)

        if k % 240 == 0:
            print(
                f"t = {t:.2f} s | "
                f"q = {np.rad2deg(q): .2f} deg | "
                f"q_dot = {q_dot: .3f} rad/s | "
                f"tau = {tau: .3f} Nm"
            )

        if gui:
            time.sleep(dt)

    if gui:
        print("\nSimulation finished. Press Enter to close PyBullet.")
        input()

    p.disconnect()

    data = {
        "mode": mode,
        "t": np.array(t_log),
        "q": np.array(q_log),
        "q_dot": np.array(qdot_log),
        "tau": np.array(tau_log),
        "q_ref": q_ref
    }

    return data


def compute_metrics(data):
    q_ref = data["q_ref"]

    q_error = np.array([
        wrap_angle(q - q_ref) for q in data["q"]
    ])

    final_error_deg = np.rad2deg(abs(q_error[-1]))
    max_error_deg = np.rad2deg(np.max(np.abs(q_error)))
    control_energy = np.trapz(data["tau"] ** 2, data["t"])

    settling_time = np.nan

    angle_band = np.deg2rad(2.0)
    velocity_band = 0.05

    for i in range(len(data["t"])):
        if (
            np.all(np.abs(q_error[i:]) < angle_band)
            and np.all(np.abs(data["q_dot"][i:]) < velocity_band)
        ):
            settling_time = data["t"][i]
            break

    return {
        "mode": data["mode"],
        "final_error_deg": final_error_deg,
        "max_error_deg": max_error_deg,
        "settling_time": settling_time,
        "control_energy": control_energy
    }


def plot_results(passive_data, lqr_data):
    q_ref_deg = np.rad2deg(lqr_data["q_ref"])

    # ============================================================
    # Joint angle
    # ============================================================
    plt.figure(figsize=(10, 6))
    plt.plot(
        passive_data["t"],
        np.rad2deg(passive_data["q"]),
        label="Passive arm"
    )
    plt.plot(
        lqr_data["t"],
        np.rad2deg(lqr_data["q"]),
        label="LQR controlled arm"
    )
    plt.axhline(
        q_ref_deg,
        linestyle="--",
        label="Reference angle"
    )
    plt.xlabel("Time [s]")
    plt.ylabel("Joint angle q [deg]")
    plt.title("Single-Link Robot Arm: Joint Angle")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "joint_angle_response.png", dpi=300)

    # ============================================================
    # Joint velocity
    # ============================================================
    plt.figure(figsize=(10, 6))
    plt.plot(
        passive_data["t"],
        passive_data["q_dot"],
        label="Passive arm"
    )
    plt.plot(
        lqr_data["t"],
        lqr_data["q_dot"],
        label="LQR controlled arm"
    )
    plt.axhline(
        0,
        linestyle="--",
        label="Zero velocity"
    )
    plt.xlabel("Time [s]")
    plt.ylabel("Joint velocity q_dot [rad/s]")
    plt.title("Single-Link Robot Arm: Joint Velocity")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "joint_velocity_response.png", dpi=300)

    # ============================================================
    # Torque
    # ============================================================
    plt.figure(figsize=(10, 6))
    plt.plot(
        passive_data["t"],
        passive_data["tau"],
        label="Passive torque"
    )
    plt.plot(
        lqr_data["t"],
        lqr_data["tau"],
        label="LQR torque"
    )
    plt.axhline(
        0,
        linestyle="--",
        label="Zero torque"
    )
    plt.xlabel("Time [s]")
    plt.ylabel("Torque [Nm]")
    plt.title("Control Torque")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "control_torque.png", dpi=300)

    print("\nSaved plots:")
    print("results/joint_angle_response.png")
    print("results/joint_velocity_response.png")
    print("results/control_torque.png")


def main():
    K, A, B, Q, R = design_lqr()

    print("\n========== LQR Single-Link Robot Arm ==========")
    print("State: x = [q_error, q_dot]")
    print("Control law: tau = tau_gravity - K*x")

    print("\nA =")
    print(A)

    print("\nB =")
    print(B)

    print("\nQ =")
    print(Q)

    print("\nR =")
    print(R)

    print("\nLQR gain K =")
    print(K)

    # Passive simulation without GUI
    passive_data = run_trial("passive", K=None, gui=False)

    # LQR simulation with GUI
    lqr_data = run_trial("lqr", K=K, gui=True)

    passive_metrics = compute_metrics(passive_data)
    lqr_metrics = compute_metrics(lqr_data)

    print("\n========== Metrics ==========")

    for m in [passive_metrics, lqr_metrics]:
        print(f"\nMode: {m['mode']}")
        print(f"Final angle error: {m['final_error_deg']:.3f} deg")
        print(f"Max angle error: {m['max_error_deg']:.3f} deg")
        print(f"Settling time: {m['settling_time']}")
        print(f"Control energy: {m['control_energy']:.3f}")

    plot_results(passive_data, lqr_data)


if __name__ == "__main__":
    main()
