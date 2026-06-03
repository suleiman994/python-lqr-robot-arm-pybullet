import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_continuous_are

import pybullet as p
import pybullet_data


PROJECT_DIR = Path(__file__).resolve().parent
URDF_PATH = PROJECT_DIR / "urdf" / "two_link_arm.urdf"
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)


JOINTS = [0, 1]


def wrap_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def wrap_angle_vector(q):
    return np.array([wrap_angle(a) for a in q], dtype=float)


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

    robot_id = p.loadURDF(
        str(URDF_PATH),
        basePosition=[0, 0, 1.5],
        useFixedBase=True
    )

    # Disable default motors
    for j in JOINTS:
        p.setJointMotorControl2(
            bodyUniqueId=robot_id,
            jointIndex=j,
            controlMode=p.VELOCITY_CONTROL,
            force=0.0
        )

    p.resetDebugVisualizerCamera(
        cameraDistance=3.0,
        cameraYaw=45,
        cameraPitch=-25,
        cameraTargetPosition=[0.8, 0, 1.4]
    )

    return client, robot_id


def get_state(robot_id):
    q = []
    q_dot = []

    for j in JOINTS:
        js = p.getJointState(robot_id, j)
        q.append(js[0])
        q_dot.append(js[1])

    return np.array(q, dtype=float), np.array(q_dot, dtype=float)


def inverse_dynamics_compensation(robot_id, q, q_dot):
    """
    Inverse dynamics torque for zero desired acceleration.

    This compensates gravity and velocity-dependent dynamics approximately.
    """
    tau = p.calculateInverseDynamics(
        robot_id,
        q.tolist(),
        q_dot.tolist(),
        [0.0, 0.0]
    )

    return np.array(tau, dtype=float)


def design_lqr(robot_id, q_ref):
    """
    Local LQR design for two-link arm.

    State:
        x = [q1_error, q2_error, q1_dot, q2_dot]

    After inverse dynamics compensation:
        q_ddot ≈ M(q_ref)^(-1) * tau_lqr

    Linearized model:
        x_dot = A*x + B*tau_lqr
    """

    q_ref_list = q_ref.tolist()

    M = np.array(
        p.calculateMassMatrix(robot_id, q_ref_list),
        dtype=float
    )

    Minv = np.linalg.inv(M)

    Z = np.zeros((2, 2))
    I = np.eye(2)

    A = np.block([
        [Z, I],
        [Z, Z]
    ])

    B = np.vstack([
        Z,
        Minv
    ])

    # Penalize joint-angle errors strongly and velocities moderately
    Q = np.diag([250.0, 250.0, 15.0, 15.0])

    # Penalize torques
    R = np.diag([0.8, 0.8])

    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P

    return K, A, B, Q, R, M


def run_trial(mode, K=None, q_ref=None, gui=False):
    """
    mode:
        passive -> no torque
        lqr     -> inverse dynamics compensation + LQR
    """

    client, robot_id = setup_simulation(gui=gui)

    dt = 1.0 / 240.0
    sim_time = 7.0
    n_steps = int(sim_time / dt)

    q0 = np.deg2rad([-40.0, 35.0])
    qdot0 = np.array([0.0, 0.0])

    for i, j in enumerate(JOINTS):
        p.resetJointState(robot_id, j, q0[i], qdot0[i])

    t_log = []
    q_log = []
    qdot_log = []
    tau_log = []

    print(f"\n========== Running mode: {mode} ==========")

    for k in range(n_steps):
        t = k * dt

        q, q_dot = get_state(robot_id)

        if mode == "passive":
            tau = np.array([0.0, 0.0])

        elif mode == "lqr":
            q_error = wrap_angle_vector(q - q_ref)

            x = np.hstack([q_error, q_dot])

            tau_ff = inverse_dynamics_compensation(robot_id, q, q_dot)

            tau_lqr = -K @ x

            tau = tau_ff + tau_lqr

            tau = np.clip(tau, -100.0, 100.0)

        else:
            raise ValueError("Unknown mode")

        p.setJointMotorControlArray(
            bodyUniqueId=robot_id,
            jointIndices=JOINTS,
            controlMode=p.TORQUE_CONTROL,
            forces=tau.tolist()
        )

        p.stepSimulation()

        t_log.append(t)
        q_log.append(q)
        qdot_log.append(q_dot)
        tau_log.append(tau)

        if k % 240 == 0:
            print(
                f"t = {t:.2f} s | "
                f"q1 = {np.rad2deg(q[0]): .2f} deg | "
                f"q2 = {np.rad2deg(q[1]): .2f} deg | "
                f"tau1 = {tau[0]: .2f} Nm | "
                f"tau2 = {tau[1]: .2f} Nm"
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
        wrap_angle_vector(q - q_ref) for q in data["q"]
    ])

    q_error_deg = np.rad2deg(np.abs(q_error))

    final_error_deg = q_error_deg[-1, :]
    max_error_deg = np.max(q_error_deg, axis=0)

    error_norm = np.linalg.norm(q_error, axis=1)
    velocity_norm = np.linalg.norm(data["q_dot"], axis=1)

    control_energy = np.trapezoid(
        np.sum(data["tau"] ** 2, axis=1),
        data["t"]
    )

    settling_time = np.nan

    angle_band = np.deg2rad(2.0)
    velocity_band = 0.05

    for i in range(len(data["t"])):
        if (
            np.all(np.abs(q_error[i:, :]) < angle_band)
            and np.all(np.abs(data["q_dot"][i:, :]) < velocity_band)
        ):
            settling_time = data["t"][i]
            break

    return {
        "mode": data["mode"],
        "final_error_deg": final_error_deg,
        "max_error_deg": max_error_deg,
        "settling_time": settling_time,
        "control_energy": control_energy,
        "final_error_norm_deg": np.rad2deg(error_norm[-1]),
        "final_velocity_norm": velocity_norm[-1]
    }


def plot_results(passive_data, lqr_data):
    q_ref_deg = np.rad2deg(lqr_data["q_ref"])

    # ============================================================
    # Joint angles
    # ============================================================
    plt.figure(figsize=(10, 6))
    plt.plot(passive_data["t"], np.rad2deg(passive_data["q"][:, 0]), label="Passive q1")
    plt.plot(passive_data["t"], np.rad2deg(passive_data["q"][:, 1]), label="Passive q2")
    plt.plot(lqr_data["t"], np.rad2deg(lqr_data["q"][:, 0]), label="LQR q1")
    plt.plot(lqr_data["t"], np.rad2deg(lqr_data["q"][:, 1]), label="LQR q2")
    plt.axhline(q_ref_deg[0], linestyle="--", label="q1 reference")
    plt.axhline(q_ref_deg[1], linestyle="--", label="q2 reference")
    plt.xlabel("Time [s]")
    plt.ylabel("Joint angle [deg]")
    plt.title("Two-Link Arm Joint Angles")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "two_link_joint_angles.png", dpi=300)

    # ============================================================
    # Joint velocities
    # ============================================================
    plt.figure(figsize=(10, 6))
    plt.plot(passive_data["t"], passive_data["q_dot"][:, 0], label="Passive q1_dot")
    plt.plot(passive_data["t"], passive_data["q_dot"][:, 1], label="Passive q2_dot")
    plt.plot(lqr_data["t"], lqr_data["q_dot"][:, 0], label="LQR q1_dot")
    plt.plot(lqr_data["t"], lqr_data["q_dot"][:, 1], label="LQR q2_dot")
    plt.axhline(0, linestyle="--", label="Zero velocity")
    plt.xlabel("Time [s]")
    plt.ylabel("Joint velocity [rad/s]")
    plt.title("Two-Link Arm Joint Velocities")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "two_link_joint_velocities.png", dpi=300)

    # ============================================================
    # Torques
    # ============================================================
    plt.figure(figsize=(10, 6))
    plt.plot(passive_data["t"], passive_data["tau"][:, 0], label="Passive tau1")
    plt.plot(passive_data["t"], passive_data["tau"][:, 1], label="Passive tau2")
    plt.plot(lqr_data["t"], lqr_data["tau"][:, 0], label="LQR tau1")
    plt.plot(lqr_data["t"], lqr_data["tau"][:, 1], label="LQR tau2")
    plt.axhline(0, linestyle="--", label="Zero torque")
    plt.xlabel("Time [s]")
    plt.ylabel("Torque [Nm]")
    plt.title("Two-Link Arm Control Torques")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "two_link_control_torques.png", dpi=300)

    print("\nSaved plots:")
    print("results/two_link_joint_angles.png")
    print("results/two_link_joint_velocities.png")
    print("results/two_link_control_torques.png")


def main():
    # Reference joint angles
    q_ref = np.deg2rad([45.0, -35.0])

    # Temporary simulation only to obtain mass matrix and design LQR
    client, robot_id = setup_simulation(gui=False)
    K, A, B, Q, R, M = design_lqr(robot_id, q_ref)
    p.disconnect()

    print("\n========== LQR Two-Link Robot Arm ==========")
    print("State: x = [q1_error, q2_error, q1_dot, q2_dot]")
    print("Control law: tau = inverse_dynamics_compensation - K*x")

    print("\nReference angles [deg]:")
    print(np.rad2deg(q_ref))

    print("\nMass matrix at reference:")
    print(M)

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

    passive_data = run_trial("passive", K=None, q_ref=q_ref, gui=False)

    lqr_data = run_trial("lqr", K=K, q_ref=q_ref, gui=True)

    passive_metrics = compute_metrics(passive_data)
    lqr_metrics = compute_metrics(lqr_data)

    print("\n========== Metrics ==========")

    for m in [passive_metrics, lqr_metrics]:
        print(f"\nMode: {m['mode']}")
        print(f"Final error q1/q2 [deg]: {m['final_error_deg']}")
        print(f"Max error q1/q2 [deg]: {m['max_error_deg']}")
        print(f"Final error norm [deg]: {m['final_error_norm_deg']:.3f}")
        print(f"Final velocity norm: {m['final_velocity_norm']:.4f}")
        print(f"Settling time: {m['settling_time']}")
        print(f"Control energy: {m['control_energy']:.3f}")

    plot_results(passive_data, lqr_data)


if __name__ == "__main__":
    main()
