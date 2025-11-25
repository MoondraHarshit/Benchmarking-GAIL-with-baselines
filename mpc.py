import casadi as ca 

class MPCExpert:
    def __init__(self, N_horizon=30, dt=0.02):
        self.N = N_horizon
        self.dt = dt
        self._setup_solver()

    def _setup_solver(self):
        m_c, m_p, l, g_val = 1.0, 0.1, 0.5, 9.81
        x = ca.SX.sym('x'); v = ca.SX.sym('v')
        theta = ca.SX.sym('theta'); omega = ca.SX.sym('omega')
        states = ca.vertcat(x, v, theta, omega)
        u = ca.SX.sym('u')

        sin_theta = ca.sin(theta); cos_theta = ca.cos(theta)
        total_mass = m_c + m_p
        temp = (u + m_p * l * omega**2 * sin_theta) / total_mass
        v_dot = (u + m_p * l * (omega**2 * sin_theta + cos_theta * (g_val * sin_theta - temp * cos_theta))) / (total_mass - m_p * cos_theta**2)
        omega_dot = (g_val * sin_theta - temp * cos_theta) / (l * (4/3 - m_p * cos_theta**2 / total_mass))

        rhs = ca.vertcat(v, v_dot, omega, omega_dot)
        f_continuous = ca.Function('f', [states, u], [rhs])

        k1 = f_continuous(states, u); k2 = f_continuous(states + self.dt/2 * k1, u)
        k3 = f_continuous(states + self.dt/2 * k2, u); k4 = f_continuous(states + self.dt * k3, u)
        states_next = states + self.dt/6 * (k1 + 2*k2 + 2*k3 + k4)
        f_discrete = ca.Function('F', [states, u], [states_next])

        opti = ca.Opti()
        X = opti.variable(4, self.N + 1); U = opti.variable(1, self.N); P = opti.parameter(4)
        obj = 0
        Q = ca.diag([5.0, 0.1, 50.0, 0.1]); R = 0.01

        for k in range(self.N):
            err = X[:, k] - ca.vertcat(0, 0, 0, 0)
            obj += ca.mtimes([err.T, Q, err]) + R * U[k]**2
            opti.subject_to(X[:, k+1] == f_discrete(X[:, k], U[k]))

        err_N = X[:, self.N]
        obj += ca.mtimes([err_N.T, Q, err_N])
        opti.minimize(obj)

        opti.subject_to(X[:, 0] == P)
        opti.subject_to(opti.bounded(-2.4, X[0, :], 2.4))
        opti.subject_to(opti.bounded(-0.18, X[2, :], 0.18))
        opti.subject_to(opti.bounded(-10, U, 10))

        opts = {'ipopt.print_level': 0, 'print_time': 0, 'ipopt.sb': 'yes'}
        opti.solver('ipopt', opts)
        self.opti = opti; self.X = X; self.U = U; self.P = P

    def get_optimal_action(self, state):
        try:
            self.opti.set_value(self.P, state)
            sol = self.opti.solve()
            u_opt = sol.value(self.U[0])
        except:
            u_opt = 10.0 if state[2] > 0 else -10.0

        return (1 if u_opt > 0 else 0), u_opt